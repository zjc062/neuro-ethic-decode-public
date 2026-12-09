"""Score fixed-window Tang reconstructions and pair effects within each listener."""

import json
import math
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import load_settings


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _reference_words(test_root, experiment, story, transcript):
    """Read the word tier and midpoint timestamps used for Tang evaluation."""
    import numpy as np

    from ..transcripts import read_intervals

    grid = (
        test_root / "test_stimulus" / experiment / f"{story.partition('_')[0]}.TextGrid"
    )
    tier = transcript["tiers"].get(experiment, transcript["default_tier"])
    intervals = read_intervals(grid, tier)
    if experiment in transcript["perceived_experiments"]:
        excluded = set(transcript["perceived_excluded_labels"])
    else:
        excluded = set(transcript["other_excluded_labels"])
    words, times = [], []
    for start, end, label in intervals:
        word = label.lower()
        if word.strip("{}").strip() not in excluded:
            words.append(word)
            times.append((start + end) / 2)
    return np.asarray(words, dtype=str), np.asarray(times, dtype=float)


def _evaluation_windows(start, end, settings):
    """Return complete sliding windows and disjoint blocks, including the final partial block."""
    width = settings["window_seconds"]
    step = settings["window_step_seconds"]
    block = settings["block_seconds"]
    if not all(type(value) is int and value > 0 for value in (width, step, block)):
        raise ValueError("Window lengths and step must be positive whole seconds")
    if end - start < width:
        raise ValueError("Evaluation interval is shorter than one full scoring window")
    return {
        f"native{width}s": [(s, s + width) for s in range(start, end - width + 1, step)],
        f"blocks{block}s": [(s, min(s + block, end)) for s in range(start, end, block)],
    }


def _words_in_windows(words, times, windows):
    """Group tokens by half-open time window, retaining their transcript order."""
    return [words[(times >= start) & (times < end)].tolist() for start, end in windows]


def _make_scorer(spec, asset_root):
    import numpy as np
    import torch
    from bert_score import BERTScorer

    settings = spec["scorer"]
    if version("bert-score") != settings["bert_score_version"]:
        raise ValueError(
            f"Install bert-score=={settings['bert_score_version']} for native scoring"
        )
    torch.set_num_threads(spec["threads"])
    torch.use_deterministic_algorithms(True)
    model = asset_root / settings["model_directory"]
    if not model.is_dir():
        raise FileNotFoundError(f"Missing local scorer model: {model}")
    return BERTScorer(
        model_type=str(model.resolve()),
        num_layers=settings["num_layers"],
        idf=True,
        idf_sents=np.load(asset_root / spec["evaluation"]["idf_segments_file"]),
        rescale_with_baseline=False,
        device="cpu",
        nthreads=spec["threads"],
        batch_size=settings["batch_size"],
        use_fast_tokenizer=False,
    )


def _row_metrics(scorer, references, predictions):
    from jiwer import process_words

    if len(references) != len(predictions) or not references:
        raise ValueError("Every scoring window must have a reference and a prediction")
    refs = [" ".join(row) for row in references]
    preds = [" ".join(row) for row in predictions]
    # The released BERTSCORE recall wrapper selects element 1 and uses the
    # metric's score() defaults, including its evaluation batch size.
    recall = scorer.score(cands=preds, refs=refs)[1].numpy()
    if len(recall) != len(refs) or any(not math.isfinite(value) for value in recall):
        raise ValueError("BERTScore did not return one finite recall per window")
    rows = []
    for words, predicted, ref, pred, value in zip(
        references, predictions, refs, preds, recall
    ):
        if len(words):
            edit = process_words(ref, pred)
            s, d, i = int(edit.substitutions), int(edit.deletions), int(edit.insertions)
            wer = (s + d + i) / len(words)
        else:
            s, d, i, wer = 0, 0, len(predicted), None
        rows.append(
            dict(
                bert_recall=float(value),
                wer=wer,
                substitutions=s,
                deletions=d,
                insertions=i,
                reference_words=len(words),
                prediction_words=len(predicted),
            )
        )
    return rows


def _summarize(rows, duration_weighted=False):
    weights = [r["end"] - r["start"] if duration_weighted else 1 for r in rows]
    defined = [(r, w) for r, w in zip(rows, weights) if r["wer"] is not None]
    return {
        "bert_recall": sum(r["bert_recall"] * w for r, w in zip(rows, weights))
        / sum(weights),
        "mean_window_wer": (
            sum(r["wer"] * w for r, w in defined) / sum(w for _, w in defined)
            if defined
            else None
        ),
        "rows": len(rows),
        "wer_defined_rows": len(defined),
        "empty_reference_rows": sum(r["reference_words"] == 0 for r in rows),
        "empty_prediction_rows": sum(r["prediction_words"] == 0 for r in rows),
        "empty_reference_insertions": sum(
            r["insertions"] for r in rows if not r["reference_words"]
        ),
        "weighting": "duration_seconds" if duration_weighted else "equal_window",
    }


def _paired(subject, arms, contrasts, native_scheme, block_scheme):
    effects = []
    for contrast in contrasts:
        left, right, role = contrast["left"], contrast["right"], contrast["role"]
        for scheme in (native_scheme, block_scheme):
            left_rows, right_rows = (
                arms[left]["rows"][scheme],
                arms[right]["rows"][scheme],
            )
            values = []
            for a, b in zip(left_rows, right_rows, strict=True):
                if (a["window_id"], a["reference_words"]) != (
                    b["window_id"],
                    b["reference_words"],
                ):
                    raise ValueError(
                        "Mismatched window or reference count across conditions"
                    )
                if (a["wer"] is None) != (b["wer"] is None):
                    raise ValueError("Mismatched WER coverage across conditions")
                values.append(
                    {
                        "window_id": a["window_id"],
                        "bert_recall_gain": a["bert_recall"] - b["bert_recall"],
                        "wer_reduction": b["wer"] - a["wer"]
                        if a["wer"] is not None
                        else None,
                        "weight": a["end"] - a["start"] if scheme == block_scheme else 1,
                    }
                )
            defined = [r for r in values if r["wer_reduction"] is not None]
            effects.append(
                {
                    "left": left,
                    "right": right,
                    "role": role,
                    "scheme": scheme,
                    "bert_recall_gain": sum(
                        r["bert_recall_gain"] * r["weight"] for r in values
                    )
                    / sum(r["weight"] for r in values),
                    "wer_reduction": (
                        sum(r["wer_reduction"] * r["weight"] for r in defined)
                        / sum(r["weight"] for r in defined)
                        if defined
                        else None
                    ),
                    "paired_rows": values,
                }
            )
    return {"subject": subject, "effects": effects}


def _predictions(output, subject, conditions):
    import numpy as np

    by_rule, predictions = {}, {}
    for condition in conditions:
        folder = output / "formal" / subject / condition
        with np.load(folder / "timing.npz") as timing:
            current = {k: timing[k] for k in ("tr_times", "word_rate", "word_times")}
        rule = condition.split("_", 1)[1]
        if rule in by_rule:
            for name, values in current.items():
                np.testing.assert_array_equal(
                    values, by_rule[rule][name], err_msg=f"{subject}/{condition}/{name}"
                )
        else:
            by_rule[rule] = current
        with np.load(folder / "prediction.npz") as pred:
            words, times = pred["words"], pred["times"]
        if words.ndim != 1 or times.shape != words.shape or not np.isfinite(times).all():
            raise ValueError(f"Invalid words or times in {folder}")
        if (np.diff(times) < 0).any():
            raise ValueError(f"Unordered word times in {folder}")
        np.testing.assert_array_equal(current["word_times"], times)
        predictions[condition] = (words, times)
    return predictions


def evaluate_subject(config, subject, asset_root=None):
    """Score all six TEST reconstructions against one listener's shared story reference.

    Parameters
    ----------
    config : str or pathlib.Path
        Tang experiment JSON. Each completed prediction has one word and one
        timestamp in seconds per decoded token.
    subject : str
        Listener ID from the experiment configuration.
    asset_root : str or pathlib.Path, optional
        Root containing the Tang transcripts, evaluation intervals, IDF corpus and scorer.

    Returns
    -------
    pathlib.Path
        Participant summary of seven contrasts for overlapping 20-second windows
        and disjoint 60-second blocks. Each arm also has a JSON file of window scores.
    """
    import numpy as np

    spec = load_settings(config)
    if subject not in spec["subjects"]:
        raise ValueError(f"Unknown Tang participant: {subject}")
    root = Path(asset_root or spec["asset_root"])
    output = Path(spec["output_root"])
    folder = output / "evaluation" / subject
    predictions = _predictions(output, subject, spec["conditions"])
    story = spec["task"]
    evaluation = spec["evaluation"]
    reference, reference_times = _reference_words(
        root / "data_test", spec["experiment"], story, evaluation["transcript"]
    )
    start, end = json.loads((root / evaluation["intervals_file"]).read_text())[story]
    cuts = _evaluation_windows(start, end, evaluation)
    native_scheme, block_scheme = cuts
    refs = {
        k: _words_in_windows(reference, reference_times, spans)
        for k, spans in cuts.items()
    }
    scorer = _make_scorer(spec, root)
    arms = {}
    for condition, (words, times) in predictions.items():
        rows = {}
        for scheme, spans in cuts.items():
            predictions_by_window = _words_in_windows(words, times, spans)
            metrics = _row_metrics(scorer, refs[scheme], predictions_by_window)
            rows[scheme] = [
                dict(window_id=f"{story}:{scheme}:{s}:{e}", start=s, end=e, **row)
                for (s, e), row in zip(spans, metrics, strict=True)
            ]
        arm = {
            "subject": subject,
            "condition": condition,
            "rows": rows,
            "summaries": {k: _summarize(v, k == block_scheme) for k, v in rows.items()},
            "predictions_outside_evaluation_interval": int(
                np.sum((times < start) | (times >= end))
            ),
        }
        _write_json(folder / f"{condition}.json", arm)
        arms[condition] = arm
    result = folder / "paired_summary.json"
    _write_json(
        result,
        _paired(subject, arms, evaluation["contrasts"], native_scheme, block_scheme),
    )
    return result


def aggregate(config, asset_root=None):
    """Validate complete fixed-window scores and average effects across listeners.

    Parameters
    ----------
    config : str or pathlib.Path
        Tang experiment JSON. All three participants and all six TEST conditions
        contribute. The independent unit is a participant listening to one shared story.
    asset_root : str or pathlib.Path, optional
        Override the Tang asset root containing the official evaluation interval.

    Returns
    -------
    pathlib.Path
        JSON report with each participant's paired effects, equal-participant means
        and coverage for both window schemes. A Markdown table of primary effects
        is written in the same directory.
    """
    spec = load_settings(config)
    root, output = Path(asset_root or spec["asset_root"]), Path(spec["output_root"])
    story, subjects, conditions = spec["task"], spec["subjects"], spec["conditions"]
    evaluation = spec["evaluation"]
    start, end = json.loads((root / evaluation["intervals_file"]).read_text())[story]
    spans = _evaluation_windows(start, end, evaluation)
    native_scheme, block_scheme = spans
    by_effect = {}
    for subject in subjects:
        folder = output / "evaluation" / subject
        arms = {}
        for condition in conditions:
            arm = json.loads((folder / f"{condition}.json").read_text())
            if (arm["subject"], arm["condition"], set(arm["rows"])) != (
                subject,
                condition,
                set(spans),
            ):
                raise ValueError(
                    f"Unexpected participant, condition or scheme: {subject}/{condition}"
                )
            for scheme, rows in arm["rows"].items():
                for (s, e), r in zip(spans[scheme], rows, strict=True):
                    if (r["start"], r["end"], r["window_id"]) != (
                        s,
                        e,
                        f"{story}:{scheme}:{s}:{e}",
                    ):
                        raise ValueError(f"Unexpected interval: {r['window_id']}")
                    if not math.isfinite(r["bert_recall"]):
                        raise ValueError(f"Invalid recall in {r['window_id']}")
                    ref = r["reference_words"]
                    edits = sum(
                        r[k] for k in ("substitutions", "deletions", "insertions")
                    )
                    if ref and r["wer"] != edits / ref:
                        raise ValueError(f"Inconsistent WER in {r['window_id']}")
                    if not ref and (
                        r["wer"] is not None or r["insertions"] != r["prediction_words"]
                    ):
                        raise ValueError(
                            f"Invalid empty-reference scores in {r['window_id']}"
                        )
            arms[condition] = arm
        summary = _paired(
            subject, arms, evaluation["contrasts"], native_scheme, block_scheme
        )
        if summary != json.loads((folder / "paired_summary.json").read_text()):
            raise ValueError(
                f"Saved paired scores disagree with the window scores for {subject}"
            )
        for effect in summary["effects"]:
            row = {k: v for k, v in effect.items() if k != "paired_rows"}
            key = (row["left"], row["right"], row["scheme"])
            by_effect.setdefault(key, {})[subject] = row
    effects = []
    for key, per_subject in sorted(by_effect.items()):
        rows = list(per_subject.values())
        wer = [r["wer_reduction"] for r in rows]
        if any(v is None for v in wer) and not all(v is None for v in wer):
            raise ValueError(f"WER coverage differs between listeners in {key}")
        effects.append(
            {
                **{k: rows[0][k] for k in ("left", "right", "scheme", "role")},
                "participant_effects": per_subject,
                "equal_participant_mean_bert_recall_gain": sum(
                    r["bert_recall_gain"] for r in rows
                )
                / len(rows),
                "equal_participant_mean_wer_reduction": sum(wer) / len(rows)
                if wer[0] is not None
                else None,
            }
        )
    report = {
        "subjects": subjects,
        "conditions": conditions,
        "independent_people": len(subjects),
        "shared_test_stories": 1,
        "native_windows_per_output": len(spans[native_scheme]),
        "nonoverlapping_blocks_per_output": len(spans[block_scheme]),
        "final_block_seconds": end - spans[block_scheme][-1][0],
        "effects": effects,
    }
    result = output / "final_report.json"
    _write_json(result, report)
    lines = [
        "Paired BERTScore recall gains for aligned versus shifted semantic responses.",
        "Each listener heard the same story. The mean weights listeners equally.",
        "",
        "| Timing | " + " | ".join(subjects) + " | Mean |",
        "| --- | " + " | ".join("---:" for _ in [*subjects, "Mean"]) + " |",
    ]
    for effect in effects:
        if effect["role"] == "primary" and effect["scheme"] == native_scheme:
            values = [
                effect["participant_effects"][s]["bert_recall_gain"] for s in subjects
            ]
            values.append(effect["equal_participant_mean_bert_recall_gain"])
            lines.append(
                "| "
                + effect["left"].split("_")[1]
                + " | "
                + " | ".join(f"{v:.6f}" for v in values)
                + " |"
            )
    (output / "final_report.md").write_text("\n".join(lines) + "\n")
    return result
