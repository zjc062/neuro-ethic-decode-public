"""Compare Stieger EEGNet predictions on whole recordings admitting a different-class donor.

The held-out participant is the independent unit. The mismatch diagnostic uses target
classes to assign donors. The constant predictor uses frequencies from training only.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ALIGNED = "aligned_neural"
MISMATCH = "within_record_different_class_derangement"
PRIOR = "train_class_frequency_prior"
ARMS = (ALIGNED, MISMATCH, PRIOR)
METRICS = ("balanced_accuracy", "accuracy", "macro_f1")


def select_and_pair(queries):
    """Assign one different-class donor to each trial within eligible recordings.

    Parameters
    ----------
    queries : sequence of dict
        Trial metadata in prediction order. Each trial has a unique ``event_id``,
        a participant (``subject``), a recording (``timeline``), an event ``code``
        from 1 through 4, and its zero-based ``target_class``.

    Returns
    -------
    selected, donors : lists of int
        Recipient indices in input order and their corresponding donor indices.
        A recording is eligible when its largest class contains at most half
        the trials. Sorting eligible trials by class and event ID and rotating
        by the largest class count gives a one-to-one assignment.
    included, excluded : lists of dict
        Per-record trial and class counts for the retained and excluded records.
    """
    if len({row["event_id"] for row in queries}) != len(queries):
        raise ValueError("Event IDs must be unique across recordings")
    groups = defaultdict(list)
    for index, row in enumerate(queries):
        if row["target_class"] not in range(4) or row["code"] != row["target_class"] + 1:
            raise ValueError("Expected Stieger event codes 1–4 mapped to classes 0–3")
        groups[row["subject"], row["timeline"]].append(index)
    donors = {}
    included, excluded = [], []
    for (person, timeline), indices in sorted(groups.items()):
        counts = Counter(queries[i]["code"] for i in indices)
        largest = max(counts.values())
        feasible = 2 * largest <= len(indices)
        record = {
            "subject": person,
            "timeline": timeline,
            "queries": len(indices),
            "class_counts": {str(k): v for k, v in sorted(counts.items())},
            "largest_class_count": largest,
            "strict_different_class_bijection_feasible": feasible,
            "minimum_unavoidable_same_class_assignments": max(
                0, 2 * largest - len(indices)
            ),
        }
        if feasible:
            ordered = sorted(
                indices,
                key=lambda i: (queries[i]["target_class"], queries[i]["event_id"]),
            )
            donors.update(
                zip(ordered, ordered[largest:] + ordered[:largest], strict=True)
            )
            included.append(record)
        else:
            excluded.append(record)
    selected = sorted(donors)
    return selected, [donors[i] for i in selected], included, excluded


def classification(truth, prediction):
    """Compute accuracy, balanced accuracy, macro F1, and class counts.

    Parameters
    ----------
    truth, prediction : array-like of int, shape (n_trials,)
        True and predicted class indices in the range 0–3, in matching trial
        order. The four-class balanced accuracy requires all four true classes.

    Returns
    -------
    dict
        Counts and scores for this trial set. The 4-by-4 confusion matrix has
        true classes as rows and predicted classes as columns.
    """
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if (
        truth.ndim != 1
        or truth.size == 0
        or prediction.shape != truth.shape
        or truth.dtype.kind not in "iu"
        or prediction.dtype.kind not in "iu"
        or not np.isin(truth, range(4)).all()
        or not np.isin(prediction, range(4)).all()
    ):
        raise ValueError("Expected equally sized vectors with integer class labels 0–3")
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (truth, prediction), 1)
    support = cm.sum(axis=1)
    if not support.all():
        raise ValueError(
            "Four-class balanced accuracy requires all classes in every participant"
        )
    recalls = (cm.diagonal() / support).tolist()
    f1 = (2 * cm.diagonal() / (support + cm.sum(axis=0))).tolist()
    correct = int(cm.trace())
    return {
        "queries": len(truth),
        "correct": correct,
        "accuracy": correct / len(truth),
        "balanced_accuracy": sum(recalls) / 4,
        "macro_f1": sum(f1) / 4,
        "recall_per_class": recalls,
        "class_support": support.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def summarize(rows, truth, predictions):
    """Summarize paired control effects with equal participant weighting.

    Parameters
    ----------
    rows : sequence of dict
        Trial metadata, including a ``subject`` value for each row.
    truth : array-like of int, shape (n_trials,)
        Observed motor class for each trial, encoded from 0 through 3.
    predictions : dict of str to array-like of int
        One predicted class per trial for aligned EEG and each control arm.

    Returns
    -------
    dict
        Pooled and participant-specific metrics by arm, and the mean and observed
        range of the paired, within-participant balanced accuracy differences.
    """
    truth = np.asarray(truth)
    if truth.shape != (len(rows),) or not rows:
        raise ValueError("Expected one true label per trial in nonempty recording data")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["subject"]].append(index)
    participants = sorted(groups)
    arms = {}
    for arm, prediction in predictions.items():
        prediction = np.asarray(prediction)
        pooled = classification(truth, prediction)
        by_person = {
            p: classification(truth[groups[p]], prediction[groups[p]])
            for p in participants
        }
        arms[arm] = {
            "pooled": pooled,
            "participants": by_person,
            "equal_participant_balanced_accuracy": sum(
                x["balanced_accuracy"] for x in by_person.values()
            )
            / len(participants),
        }
    effects = {}
    for arm in predictions:
        if arm == ALIGNED:
            continue
        gains = {
            p: arms[ALIGNED]["participants"][p]["balanced_accuracy"]
            - arms[arm]["participants"][p]["balanced_accuracy"]
            for p in participants
        }
        effects[arm] = {
            "participant_balanced_accuracy_gains": gains,
            "equal_participant_gain": sum(gains.values()) / len(gains),
            "range": [min(gains.values()), max(gains.values())],
        }
    return {
        "participants": participants,
        "independent_people": len(participants),
        "queries": len(rows),
        "arms": arms,
        "effects": effects,
        "uncertainty": "Descriptive participant mean/range only; no new seeds, confidence intervals or equivalence claim.",
    }


def _write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def analyze(source_dir: str | Path, output_dir: str | Path):
    """Replay the Stieger motor-imagery comparison using held-out predictions.

    Parameters
    ----------
    source_dir : str or Path
        Directory containing ``support.json`` with trial metadata and four
        training class counts, and ``predictions.npz`` with trial IDs, true
        labels and logits of shape (n_trials, 4). Both files use the same
        trial order.
    output_dir : str or Path
        Destination for the eligible records and donor mapping, trial-level
        predictions, participant-level metrics and coverage, and summary JSON.

    Returns
    -------
    dict
        The written summary, including the full-support aligned and prior arms
        and all three arms on eligible recordings.
    """
    source, output = Path(source_dir), Path(output_dir)
    if source.resolve() == output.resolve():
        raise ValueError(
            "Use a separate results directory to preserve the full-support predictions"
        )
    support = json.loads((source / "support.json").read_text())
    queries, counts = support["queries"], support["train_class_counts"]
    if (
        len(counts) != 4
        or any(not isinstance(n, int) or n < 0 for n in counts)
        or sum(counts) == 0
    ):
        raise ValueError("Expected four nonnegative training class counts")
    frequencies = [n / sum(counts) for n in counts]
    if "train_queries" in support and support["train_queries"] != sum(counts):
        raise ValueError("Training query count disagrees with the class counts")
    if "train_class_frequency" in support and not np.allclose(
        support["train_class_frequency"], frequencies
    ):
        raise ValueError("Training class frequencies disagree with the class counts")
    if "mapping" in support and support["mapping"] != {str(i + 1): i for i in range(4)}:
        raise ValueError("Expected the Stieger code-to-class mapping 1–4 to 0–3")
    prior_class = int(np.argmax(counts))
    selected, donors, included, excluded = select_and_pair(queries)
    kept = [queries[i] for i in selected]
    if {r["subject"] for r in kept} != {r["subject"] for r in queries} or not selected:
        raise ValueError(
            "The feasible-record subset must retain every held-out participant"
        )
    selected_set = set(selected)
    removed = [i for i in range(len(queries)) if i not in selected_set]
    # Selection and reassignment use recording metadata, before reading any model prediction.
    subset = {
        "selection_rule": "retain every query in a timeline iff N>=2 and max_class_count*2<=N",
        "selected_records": included,
        "excluded_records": excluded,
        "selected_source_indices": selected,
        "donor_source_indices": donors,
        "excluded_source_indices": removed,
        "selected_event_ids": [r["event_id"] for r in kept],
        "donor_event_ids": [queries[i]["event_id"] for i in donors],
        "excluded_event_ids": [queries[i]["event_id"] for i in removed],
        "participants": sorted({r["subject"] for r in kept}),
        "source_queries": len(queries),
        "selected_queries": len(selected),
    }
    with np.load(source / "predictions.npz", allow_pickle=False) as saved:
        truth, logits = saved["truth"], saved["logits"]
        if saved["event_ids"].tolist() != [r["event_id"] for r in queries]:
            raise ValueError(
                "Prediction event IDs must match support.json in trial order"
            )
    if logits.shape != (len(queries), 4) or not np.isfinite(logits).all():
        raise ValueError("Expected one finite four-class logit vector per query")
    if not np.array_equal(truth, [r["target_class"] for r in queries]):
        raise ValueError("Prediction labels must match the recording metadata")
    aligned = logits.argmax(axis=1)
    prior = np.full(len(queries), prior_class)
    full = summarize(queries, truth, {ALIGNED: aligned, PRIOR: prior})
    pred = {ALIGNED: aligned[selected], MISMATCH: aligned[donors], PRIOR: prior[selected]}
    results = summarize(kept, truth[selected], pred)
    inverse = {q: i for i, q in enumerate(selected)}
    row_predictions = [
        dict(
            subset_index=i,
            source_index=q,
            **queries[q],
            donor_source_index=d,
            donor_subset_index=inverse[d],
            donor_event_id=queries[d]["event_id"],
            donor_target_class=queries[d]["target_class"],
            **{arm: int(pred[arm][i]) for arm in ARMS},
        )
        for i, (q, d) in enumerate(zip(selected, donors, strict=True))
    ]
    participant_metrics = []
    for person in results["participants"]:
        for arm in ARMS:
            metric = results["arms"][arm]["participants"][person]
            rec = {
                "subject": person,
                "arm": arm,
                "queries": metric["queries"],
                **{name: metric[name] for name in METRICS},
            }
            for i in range(4):
                rec[f"class_{i}_support"] = metric["class_support"][i]
                rec[f"class_{i}_recall"] = metric["recall_per_class"][i]
                for j in range(4):
                    rec[f"confusion_{i}_{j}"] = metric["confusion_matrix"][i][j]
            participant_metrics.append(rec)
    people = results["participants"]
    by_person, by_kept = (
        Counter(r["subject"] for r in queries),
        Counter(r["subject"] for r in kept),
    )
    coverage = [
        {
            "subject": p,
            "full_queries": by_person[p],
            "selected_queries": by_kept[p],
            "excluded_queries": by_person[p] - by_kept[p],
        }
        for p in people
    ]
    summary = {
        "results": results,
        "equal_participant_secondary": {
            arm: {
                m: sum(results["arms"][arm]["participants"][p][m] for p in people)
                / len(people)
                for m in ("accuracy", "macro_f1")
            }
            for arm in ARMS
        },
        "full_support_qc": {"results": full},
        "coverage": {
            "full_queries": len(queries),
            "selected_queries": len(kept),
            "excluded_queries": len(removed),
            "full_timelines": len(included) + len(excluded),
            "selected_timelines": len(included),
            "excluded_timelines": len(excluded),
            "independent_people": len(people),
        },
        "prior": {
            "train_queries": sum(counts),
            "counts": counts,
            "frequencies": frequencies,
            "predicted_class": prior_class,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "trial_selection_and_pairing.json", subset)
    _write_csv(output / "participant_metrics.csv", participant_metrics)
    _write_csv(output / "row_predictions.csv", row_predictions)
    _write_csv(output / "coverage_by_participant.csv", coverage)
    _write_json(output / "summary.json", summary)
    return summary
