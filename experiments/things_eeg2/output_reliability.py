"""Reconstruct CBraMod operating points and calibration-based risk–coverage curves."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from . import archived_checkpoints_match, current_config_paths

ARMS = ("random", "pretrained")
DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "settings/configs/things_eeg2/output_reliability.json"
)
COUNTS = (
    "present_accepted_n",
    "present_correct_accepted_n",
    "present_wrong_accepted_n",
    "absent_accepted_n",
)
RATES = (
    "present_coverage",
    "present_correct_yield",
    "present_wrong_yield",
    "absent_false_acceptance",
)
CLOSED = ("closed_top1", "closed_top5", "present_forced_accuracy")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def matched_config(left, right, left_file, right_file):
    """Resolve document-relative storage references when comparing paired designs."""
    paths = {
        "dataset",
        "clip",
        "scratch",
        "results",
        "base_config",
        "cached_epochs_root",
        "checkpoint_directory",
    }
    if not archived_checkpoints_match(left, right):
        return False
    left = current_config_paths(left)
    right = current_config_paths(right)
    if left.keys() != right.keys():
        return False
    for key, value in left.items():
        if value == right[key]:
            continue
        if (
            key not in paths
            or not isinstance(value, str)
            or not isinstance(right[key], str)
        ):
            return False
        if (left_file.parent / value).resolve() != (
            right_file.parent / right[key]
        ).resolve():
            return False
    return True


def count_row(n, accepted, correct, wrong, absent):
    check(
        0 <= correct <= accepted <= n
        and correct + wrong == accepted
        and 0 <= absent <= n,
        "Inconsistent present/absent counts",
    )
    return dict(
        n_present=n,
        n_absent=n,
        present_accepted_n=accepted,
        present_correct_accepted_n=correct,
        present_wrong_accepted_n=wrong,
        absent_accepted_n=absent,
        present_rejected_n=n - accepted,
        absent_rejected_n=n - absent,
        present_coverage=accepted / n,
        present_correct_yield=correct / n,
        present_wrong_yield=wrong / n,
        absent_false_acceptance=absent / n,
        present_accepted_precision=correct / accepted if accepted else None,
    )


def summarize(rows):
    n = sum(r["n_present"] for r in rows)
    accepted, correct, wrong, absent = (sum(r[k] for r in rows) for k in COUNTS)
    precision = [
        r["present_accepted_precision"]
        for r in rows
        if r["present_accepted_precision"] is not None
    ]
    keys = RATES + (CLOSED if "closed_top1" in rows[0] else ())
    means = {k: mean(r[k] for r in rows) for k in keys}
    means["present_accepted_precision_defined_person_mean"] = (
        mean(precision) if precision else None
    )
    return dict(
        participants=len(rows),
        n_present=n,
        n_absent=n,
        **dict(zip(COUNTS, (accepted, correct, wrong, absent))),
        present_rejected_n=n - accepted,
        absent_rejected_n=n - absent,
        pooled_present_precision=correct / accepted if accepted else None,
        pooled_present_error_given_acceptance=wrong / accepted if accepted else None,
        precision_defined_participants=len(precision),
        equal_participant_mean=means,
    )


def risk_curve(calibration, present, absent, correct, quantiles=None):
    """Apply each fixed higher quantile of calibration absent maxima to held-out menus."""
    if quantiles is None:
        quantiles = read_json(DEFAULT_CONFIG)["calibration_quantiles"]
    n = len(present)
    check(
        n and present.shape == absent.shape == correct.shape == (n,),
        "Misaligned test scores",
    )
    check(
        calibration.shape == (n,)
        and all(np.isfinite(x).all() for x in (calibration, present, absent)),
        "Missing or nonfinite calibration/test scores",
    )
    check(np.isin(correct, (False, True)).all(), "Invalid correctness flags")
    correct = correct.astype(bool)
    for q, threshold in zip(
        quantiles, np.quantile(calibration, quantiles, method="higher")
    ):
        take = present > threshold
        counts = count_row(
            n,
            int(take.sum()),
            int((take & correct).sum()),
            int((take & ~correct).sum()),
            int((absent > threshold).sum()),
        )
        yield dict(calibration_quantile=q, threshold=float(threshold), **counts)


def paired_training(subject, results, seed, epochs):
    files = {a: results / a / "training_complete.json" for a in ARMS}
    r, p = (read_json(files[a]) for a in ARMS)
    check(
        all(
            r[k] == p[k]
            for k in (
                "epochs_completed",
                "optimizer_steps",
                "fit_trials",
                "steps_per_epoch",
            )
        ),
        f"Training budgets differ for participant {subject}",
    )
    for key in ("config", "base_config"):
        check(
            matched_config(r[key], p[key], files["random"], files["pretrained"]),
            f"Unmatched {key} for participant {subject}",
        )
    check(
        p["config"]["seed"] == seed
        and p["epochs_completed"] == epochs
        and p["optimizer_steps"] == p["steps_per_epoch"] * epochs,
        "Unexpected training protocol",
    )
    for arm, completion in zip(ARMS, (r, p)):
        proof = completion["update_proof"]
        check(
            completion["arm"] == arm
            and completion["calibration_or_test_scored"] is False
            and proof["finite_backbone_gradients"]
            and proof["first_conv_weight_max_change"] > 0,
            f"Invalid training evidence for {subject}/{arm}",
        )
    match = dict(
        subject=subject,
        seed=seed,
        epochs=epochs,
        fit_trials=p["fit_trials"],
        updates=p["optimizer_steps"],
        random_best_epoch=r["best_epoch"],
        pretrained_best_epoch=p["best_epoch"],
        paired_config_and_update_check=True,
    )
    return match, p["config"], files["pretrained"]


def subject_data(subject, settings, cohort):
    seed = settings["seed"]
    suffix = Path(f"seed-{seed}") / f"sub-{subject:02d}"
    root = Path(settings["reports"]) / suffix
    scores = Path(settings["scores"]) / suffix
    match, protocol, training_file = paired_training(
        subject, root, seed, settings["epochs"]
    )
    rows, curves = [], []
    for repeats, expected in settings["query_counts"].items():
        for split in ("calibration", "test"):
            random, pretrained = (
                read_json(scores / a / f"{split}_R{repeats}_queries.json") for a in ARMS
            )
            check(
                random == pretrained and len(random) == expected,
                "Paired query identities differ",
            )
        for arm in ARMS:
            path = root / f"{arm}_results.json"
            report = read_json(path)
            check(
                report["subject"] == subject
                and matched_config(
                    report["config"]["cbramod_finetune_protocol"],
                    protocol,
                    path,
                    training_file,
                ),
                f"Report protocol differs for {subject}/{arm}",
            )
            group = dict(subject=subject, arm=arm, repeats=int(repeats))
            for variant in settings["variants"]:
                condition = report["conditions"][repeats][variant]
                test = condition["test"]
                check(test["n"] == expected, "Unexpected test row count")
                counts = count_row(expected, *(test[k] for k in COUNTS))
                row = dict(
                    **group,
                    variant=variant,
                    threshold=test["threshold"],
                    **counts,
                    present_missing_n=0,
                    absent_missing_n=0,
                    closed_top1=condition["test_closed"]["top1"],
                    closed_top5=condition["test_closed"]["top5"],
                    present_forced_accuracy=test["present_forced_accuracy"],
                )
                check(
                    row["present_accepted_precision"]
                    == test["present_accuracy_if_accepted"],
                    "Accepted precision disagrees with score report",
                )
                previous = cohort["conditions"][repeats][arm][variant]["by_subject"][
                    str(subject)
                ]
                keys = (
                    "present_acceptance",
                    "present_correct_accepted_rate",
                    "present_wrong_accepted_rate",
                    "absent_false_acceptance",
                    "closed_top1",
                    "closed_top5",
                )
                check(
                    all(
                        abs(row[k] - previous[v]) < 1e-12
                        for k, v in zip(RATES + CLOSED[:2], keys)
                    ),
                    "Cohort operating point differs",
                )
                rows.append(row)
            with (
                np.load(scores / arm / f"calibration_R{repeats}_aligned.npz") as cal,
                np.load(scores / arm / f"test_R{repeats}_aligned.npz") as test_scores,
            ):
                check(
                    len(test_scores["present_max"]) == expected,
                    "Unexpected score-file size",
                )
                points = list(
                    risk_curve(
                        cal["absent_max"],
                        test_scores["present_max"],
                        test_scores["absent_max"],
                        test_scores["present_correct"],
                        settings["calibration_quantiles"],
                    )
                )
            nominal = next(
                r
                for r in points
                if r["calibration_quantile"] == settings["operating_quantile"]
            )
            operating = report["conditions"][repeats]["aligned"]["test"]
            check(
                all(nominal[k] == operating[k] for k in ("threshold", *COUNTS)),
                "Calibration sweep does not reproduce the original operating point",
            )
            curves.extend(dict(**group, **r) for r in points)
    return match, rows, curves


def aggregate(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    return [dict(zip(keys, key), **summarize(group)) for key, group in groups.items()]


def paired_effects(rows, repeats):
    contrasts, people = [], []
    for rep in repeats:
        aligned = {
            (r["arm"], r["subject"]): r
            for r in rows
            if r["repeats"] == rep and r["variant"] == "aligned"
        }
        subjects = sorted({s for _, s in aligned})
        for key in (*CLOSED[:2], *RATES, "present_accepted_precision"):
            pairs = []
            for s in subjects:
                pair = dict(subject=s, **{arm: aligned[arm, s][key] for arm in ARMS})
                pair["difference"] = (
                    pair["pretrained"] - pair["random"]
                    if all(pair[a] is not None for a in ARMS)
                    else None
                )
                pairs.append(pair)
                people.append(dict(repeats=rep, metric=key, **pair))
            diffs = [p["difference"] for p in pairs if p["difference"] is not None]
            contrasts.append(
                dict(
                    repeats=rep,
                    metric=key,
                    paired_participants=len(diffs),
                    equal_participant_difference=mean(diffs) if diffs else None,
                    positive_person_differences=sum(d > 0 for d in diffs),
                    pairs=pairs,
                )
            )
    return contrasts, people


def run(config):
    """Reconcile matched training, retrieval operating points and public benchmark coverage.

    Parameters
    ----------
    config : path-like
        JSON specifying paired reports, per-query scores and identities, the completed
        cohort, public benchmark cell/summary files and output directory.

    Returns
    -------
    dict
        Equal-participant contrasts, calibration-threshold sweeps and benchmark counts.
        The counts.csv export retains all 120 participant-by-arm/repetition/control rows.
    """
    settings = read_json(config)
    sweep_fields = ("variants", "calibration_quantiles", "operating_quantile")
    if not all(field in settings for field in sweep_fields):
        defaults = read_json(DEFAULT_CONFIG)
        for field in sweep_fields:
            settings.setdefault(field, defaults[field])
    out = Path(settings["output"])
    cohort = read_json(settings["cohort"])
    subjects = settings["subjects"]
    check(
        len(subjects) == len(set(subjects)) == cohort["participants"],
        "Incomplete paired cohort",
    )
    check(
        settings["seed"] == cohort["seed"]
        and {f"R{repeat}": n for repeat, n in settings["query_counts"].items()}
        == cohort["query_counts_per_participant"],
        "The configured seed or query counts differ from the saved cohort",
    )
    quantiles = settings["calibration_quantiles"]
    check(
        settings["operating_quantile"] in quantiles
        and len(set(quantiles)) == len(quantiles)
        and all(0 <= q <= 1 for q in quantiles),
        "Calibration quantiles must be unique, within [0, 1] and include the operating quantile",
    )
    rows, curves, matches = [], [], []
    for subject in subjects:
        match, subject_rows, subject_curves = subject_data(subject, settings, cohort)
        matches.append(match)
        rows.extend(subject_rows)
        curves.extend(subject_curves)
    paired, people = paired_effects(rows, map(int, settings["query_counts"]))

    with Path(settings["benchmark_cells"]).open(newline="") as f:
        cells = list(csv.DictReader(f))
    categories = Counter(row["category"] for row in cells)
    check(
        len({(r["task_id"], r["model"]) for r in cells}) == len(cells),
        "Repeated model/task cells",
    )
    coverage = read_json(settings["benchmark_summary"])["coverage"]
    tasks = len({r["task_id"] for r in cells})
    model_counts = Counter(r["model"] for r in cells)
    models = {**coverage["model_categories"], "baseline": coverage["baseline_entries"]}
    expected_categories = {
        model: group for group, names in models.items() for model in names
    }
    check(
        len(cells) == coverage["released_cells"]
        and tasks == coverage["tasks"]
        and all(expected_categories.get(r["model"]) == r["category"] for r in cells)
        and all(
            model_counts[m] == tasks - len(coverage["missing_cells"][m])
            for m in expected_categories
        ),
        "Benchmark cells disagree with the coverage and model categories in the benchmark summary",
    )
    benchmark = dict(
        released_cells=len(cells),
        modeled_cells=categories["foundation"] + categories["classic"],
        baseline_cells=categories["baseline"],
        tasks=tasks,
        category_counts=categories,
        model_counts=model_counts,
        coverage=coverage,
    )
    summary = dict(
        participants=len(subjects),
        seed=settings["seed"],
        conditions=len(rows),
        training_match=matches,
        operating_points=aggregate(rows, ("repeats", "arm", "variant")),
        paired_initialization_contrasts=paired,
        risk_coverage=dict(
            calibration_quantiles=quantiles,
            curve_points=aggregate(curves, ("repeats", "arm", "calibration_quantile")),
        ),
        public_benchmark=benchmark,
    )
    out.mkdir(parents=True, exist_ok=True)
    for filename, records in (
        ("counts", rows),
        ("risk_coverage_by_person", curves),
        ("training_match", matches),
        ("paired_person_differences", people),
        ("public_benchmark_cells", cells),
    ):
        write_csv(out / f"{filename}.csv", records)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary
