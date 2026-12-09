"""Fuse frozen EEG predictions with GPT-2 continuation scores in the same candidate menu."""

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..language.fusion_context import REGIMES, build_context, read_window_rows
from ..language.fusion_metrics import calibrate, evaluate, mismatch_mapping
from ..language.fusion_scoring import FrozenScorer
from ..language.window_tables import window_table_path


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        if path.suffix == ".npz":
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **data)
        else:
            temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _read(path):
    return json.loads(Path(path).read_text())


def _settings(config):
    settings = _read(config)
    # Earlier configurations recorded the inputs but omitted the scoring protocol.
    path = (
        Path(__file__).resolve().parents[2]
        / "settings/configs/cross_dataset/language_context.json"
    )
    defaults = _read(path)
    settings.setdefault("neural_scoring", defaults["neural_scoring"])
    settings.setdefault("scoring_limitations", defaults["scoring_limitations"])
    tasks = settings["tasks"]
    if not tasks:
        raise ValueError("Choose at least one task")
    for task, source in tasks.items():
        if "contexts" not in source:
            source["contexts"] = defaults["tasks"][task]["contexts"]
        contexts = source["contexts"]
        if (
            not isinstance(contexts, dict)
            or not contexts
            or not REGIMES.issuperset(contexts)
        ):
            raise ValueError(
                f"Expected a mapping of supported contexts to labels for {task}"
            )
    return settings


def _configured_window_table(source, split):
    directory_key = "window_tables_dir" if "window_tables_dir" in source else "manifests"
    filename_key = (
        f"{split}_windows" if f"{split}_windows" in source else f"{split}_manifest"
    )
    return window_table_path(Path(source[directory_key]) / source[filename_key], split)


def _prepare(task, split, source, out):
    window_table = _configured_window_table(source, split)
    rows = read_window_rows(window_table)
    if not rows or {row["split"] for row in rows} != {split}:
        raise ValueError(f"Expected a nonempty {split} window table for {task}")
    menu = sorted({row["text"] for row in rows})
    for regime in source["contexts"]:
        build_context(task, window_table, out / regime, regime, rows=rows)
    _save(out / "menu.json", {"candidate_texts": menu, "split": split})
    return rows, menu


def _neural_scores(
    task, source, rows, menu, out, scoring, *, trusted_legacy_predictions=False
):
    import torch

    from neuraltrain.losses.losses import ClipLoss
    from neuraltrain.metrics.utils import agg_per_group

    # Older native prediction archives use Python object strings. Load only trusted exports.
    with np.load(source, allow_pickle=trusted_legacy_predictions) as pred:
        ids = pred["event_id"].astype(str).tolist()
        positions = {event: idx for idx, event in enumerate(ids)}
        wanted = [row["event_id"] for row in rows]
        if (
            len(positions) != len(ids)
            or len(set(wanted)) != len(rows)
            or set(wanted) != set(ids)
        ):
            raise ValueError(
                "Native predictions and the window table must cover the same unique events"
            )
        order = [positions[event] for event in wanted]
        subjects = pred["subject"].astype(str)[order]
        texts = pred["text"].astype(str)[order]
        if texts.tolist() != [r["text"] for r in rows] or subjects.tolist() != [
            r["subject"] for r in rows
        ]:
            raise ValueError(
                "Native predictions and the window table disagree on text or participant"
            )
        target = torch.from_numpy(np.asarray(pred["y_true"][order], dtype=np.float32))
        predictions = torch.from_numpy(
            np.asarray(pred["y_pred"][order], dtype=np.float32)
        )
    cols = {s: i for i, s in enumerate(menu)}
    truth = np.asarray([cols[s] for s in texts])
    if task == "sentence":
        gallery = target[[int(np.flatnonzero(texts == s)[0]) for s in menu]]
        if not np.allclose(target.numpy(), gallery[truth].numpy(), rtol=1e-6, atol=1e-6):
            raise ValueError("Expected a static target vector per sentence")
    else:
        gallery, labels = agg_per_group(target, texts.tolist(), agg_func="mean")
        by_label = {str(label): i for i, label in enumerate(labels)}
        gallery = gallery[[by_label[s] for s in menu]]
    criterion = ClipLoss(
        norm_kind=scoring["normalization"], temperature=False, symmetric=False
    )
    with torch.inference_mode():
        scores = np.concatenate(
            [
                criterion.get_scores(batch, gallery).numpy()
                for batch in predictions.split(scoring["batch_size"])
            ]
        )
    data = dict(
        event_id=np.asarray(wanted),
        subject=subjects,
        scores=scores,
        truth=truth,
        candidate_texts=np.asarray(menu),
    )
    _save(out / "neural_scores.npz", data)
    return data


def _score_context(scorer, menu, rows, directory):
    features = [
        json.loads(line)
        for line in (directory / "features.jsonl").read_text().splitlines()
    ]
    audit = [
        json.loads(line) for line in (directory / "audit.jsonl").read_text().splitlines()
    ]
    if [r["event_id"] for r in audit] != [r["event_id"] for r in rows] or (
        [r["query_id"] for r in features] != [r["query_id"] for r in audit]
    ):
        raise ValueError("Prepared context rows and the window table do not align")
    contexts = list(dict.fromkeys(r["context_text"] for r in features))
    prior = scorer.score("", menu)
    scores = np.stack(
        [scorer.score(prefix, menu) if prefix else prior for prefix in contexts]
    )
    indices = {prefix: i for i, prefix in enumerate(contexts)}
    row_to_context = np.asarray(
        [indices[r["context_text"]] for r in features], dtype=np.int64
    )
    _save(
        directory / "lm" / "lm_scores.npz",
        dict(
            scores=scores,
            prior=prior,
            contexts=np.asarray(contexts),
            query_id=np.asarray([r["query_id"] for r in features]),
            row_to_context=row_to_context,
            candidate_texts=np.asarray(menu),
        ),
    )
    return scores[row_to_context], prior


def prepare_validation(config, tasks=None):
    """Build split-specific galleries and context histories using validation annotations.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON settings with task-specific predictions, EEG window tables, model weights and
        result paths.
    tasks : sequence of str, optional
        Task names in execution order. Defaults to the tasks in the configuration.
    """
    settings = _settings(config)
    if tasks is None:
        tasks = settings["tasks"]
    for task in tasks:
        _prepare(
            task, "val", settings["tasks"][task], Path(settings["results"]) / task / "val"
        )


def _run_split(config, tasks, device, split):
    settings = _settings(config)
    if tasks is None:
        tasks = settings["tasks"]
    root = Path(settings["results"])
    calibration = {}
    if split == "test":
        # All selected VAL calibrations must exist before any TEST data are opened.
        for task in tasks:
            for regime in settings["tasks"][task]["contexts"]:
                saved = _read(root / task / "val" / regime / "calibration.json")
                if (
                    saved["split"] != "val"
                    or saved["regime"] != regime
                    or saved["task"] != task
                ):
                    raise ValueError("Unexpected calibration task, regime, or split")
                calibration[task, regime] = saved
    scorer = FrozenScorer(settings["lm_snapshot"], device=device)
    for task in tasks:
        source = settings["tasks"][task]
        out = root / task / split
        if split == "test":
            rows, menu = _prepare(task, split, source, out)
        else:
            rows = read_window_rows(_configured_window_table(source, "val"))
            if not rows or {r["split"] for r in rows} != {"val"}:
                raise ValueError("Expected validation rows")
            menu = _read(out / "menu.json")["candidate_texts"]
            if menu != sorted({r["text"] for r in rows}):
                raise ValueError("Prepared validation menu and window table disagree")
        n = _neural_scores(
            task,
            source[f"{split}_predictions"],
            rows,
            menu,
            out,
            settings["neural_scoring"],
            trusted_legacy_predictions=source.get("trusted_legacy_predictions", False),
        )
        fitted = {}
        if split == "test":
            donors, excluded = mismatch_mapping(
                n["event_id"],
                n["subject"],
                [r["timeline"] for r in rows],
                [r["text"] for r in rows],
                [r["window_start"] for r in rows],
                [r["window_duration"] for r in rows],
                saved=source.get("mismatch_donors"),
            )
        for regime in source["contexts"]:
            path = out / regime
            context, prior = _score_context(scorer, menu, rows, path)
            if split == "val":
                fit = calibrate(context, n["scores"], n["truth"], n["subject"])
                fit.update(task=task, regime=regime)
                _save(path / "calibration.json", fit)
                fitted[regime] = fit
            else:
                fit = calibration[task, regime]
                summary, metrics = evaluate(
                    prior, context, n["scores"], n["truth"], n["subject"], fit, donors
                )
                summary.update(
                    status="complete",
                    task=task,
                    regime=regime,
                    calibration=fit,
                    mismatch_excluded=excluded,
                    context_coverage=_read(path / "context_summary.json"),
                )
                _save(
                    path / "query_metrics.npz",
                    {
                        "event_id": n["event_id"],
                        "subject": n["subject"],
                        "donor_rows": donors,
                        **{
                            f"{arm}_{metric}": values
                            for arm, stats in metrics.items()
                            for metric, values in stats.items()
                        },
                    },
                )
                _save(path / "summary.json", summary)
        if split == "val":
            _save(root / task / "calibrate_stage.json", {"result": fitted})


def calibrate_on_validation(config, tasks=None, device="cpu"):
    """Fit temperature and neural weight on participant-balanced validation log loss.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON settings with task-specific predictions, EEG window tables, model weights and
        result paths.
    tasks : sequence of str, optional
        Task names in execution order. Defaults to the tasks in the configuration.
    device : str
        PyTorch device for the frozen GPT-2 forward pass, typically cpu or cuda.
    """
    _run_split(config, tasks, device, "val")


def evaluate_on_test(config, tasks=None, device="cpu"):
    """Apply each validation fit to paired held-out trials and matched controls.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON settings with task-specific predictions, EEG window tables, model weights and
        result paths.
    tasks : sequence of str, optional
        Task names in execution order. Defaults to the tasks in the configuration.
    device : str
        PyTorch device for the frozen GPT-2 forward pass, typically cpu or cuda.
    """
    _run_split(config, tasks, device, "test")


def build_report(config):
    """Summarize the configured held-out tasks and contexts.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON settings with task-specific predictions, EEG window tables, model weights and
        result paths.

    Returns
    -------
    dict
        Equal-person summaries, participant contrasts and descriptive evidence limits.
        CSV, JSON, PNG and PDF reports are written alongside the task folders.
    """
    settings = _settings(config)
    root = Path(settings["results"])
    cases = []
    people = []
    report_cases = (
        (task, regime, label)
        for task, source in settings["tasks"].items()
        for regime, label in source["contexts"].items()
    )
    for task, regime, label in report_cases:
        path = root / task / "test" / regime / "summary.json"
        s = _read(path)
        if s["status"] != "complete":
            raise ValueError(f"Incomplete case: {task}/{regime}")
        row = dict(
            task=task,
            regime=regime,
            label=label,
            source=str(path),
            rows=s["rows"],
            participants=s["participants"],
            gallery=s["gallery"],
            context_nonempty_rows=s["context_coverage"]["queries_with_nonempty_context"],
            unique_contexts=s["context_coverage"]["unique_contexts"],
            temperature=s["calibration"]["temperature"],
            weight=s["calibration"]["lambda"],
            primary_CN_minus_C_percentage_points=100 * s["primary_CN_minus_C_top1"],
            log_loss_gain_nats=s["conditional_log_loss_gain"],
            repairs=s["repairs"],
            damages=s["damages"],
            mismatch_rows=s["mismatch"]["rows"] if s["mismatch"] else 0,
            mismatch_gain_percentage_points=100 * s["mismatch"]["paired_top1_gain"]
            if s["mismatch"]
            else None,
            **{
                arm + "_top1_percent": 100 * s["arms"][arm]["top1"]
                for arm in ["P", "C", "N", "CN"]
            },
        )
        cases.append(row)
        for p in s["per_person"]:
            people.append(
                dict(
                    task=task,
                    regime=regime,
                    subject=p["subject"],
                    rows=p["rows"],
                    delta_percentage_points=100 * p["CN_minus_C_top1"],
                    C_top1_percent=100 * p["arms"]["C"]["top1"],
                    CN_top1_percent=100 * p["arms"]["CN"]["top1"],
                )
            )
    for name, rows in [("comparison.csv", cases), ("participant_effects.csv", people)]:
        with (root / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(
        status="complete",
        cases=cases,
        config=str(config),
        primary="Equal-person paired full-gallery Top1(C+N) minus Top1(C), percentage points",
        independent_unit="Participant within each dataset; shared stimuli limit cross-stimulus inference",
        uncertainty="Descriptive participant effects; no CI, new seeds, or significance test",
        evidence_status="Exploratory extension using existing benchmarks",
        limitations=settings["limitations"],
        scoring_limitations=settings["scoring_limitations"],
    )
    _save(root / "comparison.json", summary)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.4, 5.5), gridspec_kw={"width_ratios": [1, 1.2]}
    )
    c = np.array([row["C_top1_percent"] for row in cases])
    cn = np.array([row["CN_top1_percent"] for row in cases])
    for i, row in enumerate(cases):
        left.plot([c[i], cn[i]], [i, i], color="#777777", lw=2, zorder=1)
        left.annotate(
            f"{c[i]:.2f} \u2192 {cn[i]:.2f}%",
            ((c[i] + cn[i]) / 2, i),
            xytext=(2, -23),
            textcoords="offset points",
            ha="left" if c[i] < 3 else "center",
            fontsize=9,
        )
        subset = [
            p["delta_percentage_points"]
            for p in people
            if p["task"] == row["task"] and p["regime"] == row["regime"]
        ]
        # Fixed visual offsets, no stochastic analysis or resampling.
        jitter = (np.arange(len(subset)) % 13 - 6) / 45
        right.scatter(
            subset, i + jitter, s=12, alpha=0.35, color="#326891", edgecolors="none"
        )
        right.scatter(
            [row["primary_CN_minus_C_percentage_points"]],
            [i],
            marker="D",
            s=48,
            color="#121212",
            zorder=3,
        )
        right.annotate(
            f"{row['primary_CN_minus_C_percentage_points']:+.3f} pp",
            (row["primary_CN_minus_C_percentage_points"], i),
            xytext=(0, -23),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    left.scatter(
        c,
        np.arange(len(cases)),
        s=65,
        facecolors="white",
        edgecolors="#326891",
        linewidths=2,
        label="Context only",
        zorder=3,
    )
    left.scatter(
        cn, np.arange(len(cases)), s=45, color="#c66b36", label="Context + EEG", zorder=4
    )
    left.set_yticks(
        np.arange(len(cases)),
        [f"{row['label']}\nn={row['participants']}; K={row['gallery']}" for row in cases],
        fontsize=9,
    )
    left.set_xlim(left=0)
    left.set_xlabel("Equal-person Top1 (%)")
    left.set_title("Matched context and candidate menu")
    left.legend(loc="best", frameon=False, fontsize=9)
    right.axvline(0, color="#888888", lw=1, ls="--", zorder=0)
    right.set_yticks(np.arange(len(cases)), [""] * len(cases))
    right.set_xlabel("Participant Top1 difference (percentage points)")
    right.set_title("EEG increment above the same context")
    for ax in [left, right]:
        ax.set_ylim(len(cases) - 0.35, -0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
    fig.suptitle("Frozen decoders with validation-selected fusion", fontsize=14)
    fig.text(
        0.5,
        0.025,
        "Dots: participants; diamonds: equal-person means. Descriptive, no confidence intervals.\nOracle history uses gold past annotations; candidate menus are evaluation-provided.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.105, 1, 0.96])
    fig.savefig(root / "paired_context_gain.png", dpi=180)
    fig.savefig(root / "paired_context_gain.pdf")
    plt.close(fig)
    return summary
