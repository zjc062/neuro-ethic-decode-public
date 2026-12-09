"""Independently replay and report the published Stieger feasible-record comparison."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ...artifact_paths import existing_path
from . import DEFAULT_CONFIG, read_settings
from .analysis import ARMS


def _require(value, message):
    if not value:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text())


def _check(saved, actual, label):
    if isinstance(actual, dict):
        for key, value in actual.items():
            _require(key in saved, f"{label}: missing {key}")
            _check(saved[key], value, f"{label}/{key}")
    elif isinstance(actual, list):
        _require(
            isinstance(saved, list) and len(saved) == len(actual), f"{label}: list length"
        )
        for i, value in enumerate(actual):
            _check(saved[i], value, f"{label}/{i}")
    elif isinstance(actual, float):
        _require(
            isinstance(saved, (int, float))
            and math.isfinite(saved)
            and math.isclose(saved, actual, rel_tol=0, abs_tol=1e-12),
            f"{label}: numerical mismatch {saved} != {actual}",
        )
    else:
        _require(saved == actual, f"{label}: mismatch")


def _classification(truth, prediction):
    _require(len(truth) == len(prediction) > 0, "Empty or unmatched prediction support")
    _require(
        np.all((truth >= 0) & (truth < 4))
        and np.all((prediction >= 0) & (prediction < 4)),
        "Invalid class",
    )
    cm = np.bincount(4 * truth + prediction, minlength=16).reshape(4, 4)
    support = cm.sum(axis=1)
    _require(np.all(support > 0), "Four-class participant metric lost a class")
    diagonal = np.diag(cm)
    recall = diagonal / support
    f1 = 2 * diagonal / (support + cm.sum(axis=0))
    return {
        "queries": int(cm.sum()),
        "correct": int(diagonal.sum()),
        "accuracy": float(diagonal.sum() / cm.sum()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "recall_per_class": recall.tolist(),
        "class_support": support.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def _summarize(rows, truth, predictions):
    people = sorted({r["subject"] for r in rows})
    people_indices = {
        p: np.array([i for i, r in enumerate(rows) if r["subject"] == p]) for p in people
    }
    arms = {}
    for arm, pred in predictions.items():
        per = {
            p: _classification(truth[ix], pred[ix]) for p, ix in people_indices.items()
        }
        arms[arm] = {
            "pooled": _classification(truth, pred),
            "participants": per,
            "equal_participant_balanced_accuracy": sum(
                x["balanced_accuracy"] for x in per.values()
            )
            / len(people),
        }
    effects = {}
    for control in (a for a in predictions if a != "aligned_neural"):
        values = {
            p: arms["aligned_neural"]["participants"][p]["balanced_accuracy"]
            - arms[control]["participants"][p]["balanced_accuracy"]
            for p in people
        }
        effects[control] = {
            "participant_balanced_accuracy_gains": values,
            "equal_participant_gain": sum(values.values()) / len(values),
            "range": [min(values.values()), max(values.values())],
        }
    return {
        "queries": len(rows),
        "participants": people,
        "independent_people": len(people),
        "arms": arms,
        "effects": effects,
    }


def validate_report(
    source_dir: str | Path, output_dir: str | Path, config: str | Path = DEFAULT_CONFIG
) -> dict:
    """Reconstruct the published donor assignment and report participant-paired performance.

    Parameters
    ----------
    source_dir : str or Path
        Held-out Stieger support and predictions from the original 62-participant
        cohort. When provided, the full-support summary also enters the replay.
    output_dir : str or Path
        Directory containing the saved subset analysis and its participant and
        trial CSVs. The replay writes validation.json, final_report.md and
        paired_summary.png here after checking the three arms.
    config : str or Path
        Workflow JSON file with the expected reference cohort counts.

    Returns
    -------
    dict
        Counts and export checks for the frozen common-support comparison.
    """
    source_dir, out = Path(source_dir), Path(output_dir)
    support = _read(source_dir / "support.json")
    cohort = read_settings(config)["reference_cohort"]
    rows = support["queries"]
    _require(
        len(rows) == cohort["test_trials"]
        and len({r["event_id"] for r in rows}) == len(rows),
        "Original identity coverage",
    )
    _require(
        support["mapping"] == {"1": 0, "2": 1, "3": 2, "4": 3},
        "Original class mapping changed",
    )
    for r in rows:
        _require(r["target_class"] == r["code"] - 1, "Target encoding mismatch")
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["subject"], r["timeline"]].append(i)
    selected_set = set()
    excluded = []
    donor_for = {}
    excluded_records = []
    for (person, timeline), indices in sorted(groups.items()):
        counts = Counter(rows[i]["target_class"] for i in indices)
        largest = max(counts.values())
        if len(indices) < 2 or 2 * largest > len(indices):
            excluded.extend(indices)
            excluded_records.append(
                {
                    "subject": person,
                    "timeline": timeline,
                    "queries": len(indices),
                    "class_counts": dict(counts),
                }
            )
        else:
            ordered = sorted(
                indices, key=lambda i: (rows[i]["target_class"], rows[i]["event_id"])
            )
            # Independently reconstruct mapping by modular lookup rather than list rotation.
            for position, i in enumerate(ordered):
                donor_for[i] = ordered[(position + largest) % len(ordered)]
            selected_set.update(indices)
    selected = sorted(selected_set)
    excluded = sorted(excluded)
    expected_donors = [donor_for[i] for i in selected]
    _require(
        len(groups) == cohort["test_recordings"]
        and len(selected) == len(rows) - cohort["excluded_trials"]
        and len(excluded) == cohort["excluded_trials"]
        and len(excluded_records) == cohort["excluded_recordings"],
        "Fixed metadata support changed",
    )
    _require(
        set(expected_donors) == selected_set
        and len(expected_donors) == len(set(expected_donors)),
        "Donor bijection failed",
    )
    for i, d in zip(selected, expected_donors):
        _require(
            i != d
            and rows[i]["subject"] == rows[d]["subject"]
            and rows[i]["timeline"] == rows[d]["timeline"]
            and rows[i]["target_class"] != rows[d]["target_class"],
            "Donor constraint failed",
        )
    pairing = _read(
        existing_path(out / "trial_selection_and_pairing.json", "subset_manifest.json")
    )
    _check(
        pairing,
        {
            "selected_source_indices": selected,
            "selected_event_ids": [rows[i]["event_id"] for i in selected],
            "donor_source_indices": expected_donors,
            "donor_event_ids": [rows[d]["event_id"] for d in expected_donors],
            "excluded_source_indices": excluded,
            "excluded_event_ids": [rows[i]["event_id"] for i in excluded],
        },
        "trial_selection_and_pairing",
    )
    # Do not read saved prediction values until metadata eligibility and pairing pass.
    with np.load(source_dir / "predictions.npz", allow_pickle=False) as stored:
        logits = stored["logits"]
        truth = stored["truth"]
        ids = stored["event_ids"].tolist()
    _require(
        logits.shape == (len(rows), 4)
        and np.isfinite(logits).all()
        and truth.shape == (len(rows),),
        "Invalid saved prediction shapes",
    )
    _require(
        ids == [r["event_id"] for r in rows]
        and truth.tolist() == [r["target_class"] for r in rows],
        "Saved predictions are not ID-aligned",
    )
    truth = np.asarray(truth, dtype=np.int64)
    _require(
        support["train_queries"] == sum(cohort["train_trials_by_class"])
        and support["train_class_counts"] == cohort["train_trials_by_class"],
        "Original TRAIN prior changed",
    )
    _require(
        support["train_class_frequency"]
        == [n / support["train_queries"] for n in support["train_class_counts"]],
        "Original prior arithmetic changed",
    )
    prior_class = int(np.argmax(support["train_class_frequency"]))
    all_predictions = {
        "aligned_neural": logits.argmax(axis=1),
        "train_class_frequency_prior": np.full(len(rows), prior_class, dtype=int),
    }
    full = _summarize(rows, truth, all_predictions)
    if (source_dir / "summary.json").is_file():
        _check(
            _read(source_dir / "summary.json")["results"],
            full,
            "original_full_support_replay",
        )
    kept_rows = [rows[i] for i in selected]
    predictions = {
        "aligned_neural": all_predictions["aligned_neural"][selected],
        "within_record_different_class_derangement": logits[expected_donors].argmax(
            axis=1
        ),
        "train_class_frequency_prior": all_predictions["train_class_frequency_prior"][
            selected
        ],
    }
    actual = _summarize(kept_rows, truth[selected], predictions)
    _require(
        actual["independent_people"] == cohort["test_participants"]
        and actual["participants"] == full["participants"],
        "Participant support changed",
    )
    summary = _read(out / "summary.json")
    _check(summary["full_support_qc"]["results"], full, "full_support_summary")
    _check(summary["results"], actual, "new_three_arm_summary")
    with (out / "row_predictions.csv").open(newline="") as handle:
        saved_rows = list(csv.DictReader(handle))
    _require(len(saved_rows) == len(selected), "Row export incomplete")
    for subset_index, (saved, source_index, donor) in enumerate(
        zip(saved_rows, selected, expected_donors)
    ):
        expected = {
            "subset_index": subset_index,
            "source_index": source_index,
            "event_id": rows[source_index]["event_id"],
            "subject": rows[source_index]["subject"],
            "timeline": rows[source_index]["timeline"],
            "target_class": rows[source_index]["target_class"],
            "donor_source_index": donor,
            "donor_event_id": rows[donor]["event_id"],
            **{a: int(v[subset_index]) for a, v in predictions.items()},
        }
        _require(
            all(saved[k] == str(v) for k, v in expected.items()),
            f"Prediction export mismatch row {subset_index}",
        )
    with (out / "participant_metrics.csv").open(newline="") as handle:
        person_rows = list(csv.DictReader(handle))
    _require(
        len(person_rows) == cohort["test_participants"] * len(ARMS),
        "Participant export incomplete",
    )
    seen = set()
    for saved in person_rows:
        key = (saved["subject"], saved["arm"])
        _require(
            key not in seen and key[0] in actual["participants"] and key[1] in ARMS,
            "Participant export identity mismatch",
        )
        seen.add(key)
        expected = actual["arms"][key[1]]["participants"][key[0]]
        _require(
            int(saved["queries"]) == expected["queries"],
            "Participant denominator mismatch",
        )
        for metric in ("balanced_accuracy", "accuracy", "macro_f1"):
            _check(
                float(saved[metric]),
                expected[metric],
                f"participant_export/{key}/{metric}",
            )
        for i in range(4):
            _require(
                int(saved[f"class_{i}_support"]) == expected["class_support"][i],
                "Participant class support mismatch",
            )
            _check(
                float(saved[f"class_{i}_recall"]),
                expected["recall_per_class"][i],
                "Participant recall mismatch",
            )
            for j in range(4):
                _require(
                    int(saved[f"confusion_{i}_{j}"])
                    == expected["confusion_matrix"][i][j],
                    "Participant confusion mismatch",
                )
    counts_full = Counter(r["subject"] for r in rows)
    counts_kept = Counter(r["subject"] for r in kept_rows)
    coverage = [
        {
            "subject": p,
            "full_queries": counts_full[p],
            "selected_queries": counts_kept[p],
            "excluded_queries": counts_full[p] - counts_kept[p],
        }
        for p in actual["participants"]
    ]
    with (out / "coverage_by_participant.csv").open(newline="") as stream:
        expected_coverage = [{key: str(v) for key, v in row.items()} for row in coverage]
        _require(
            list(csv.DictReader(stream)) == expected_coverage,
            "Participant coverage differs from replay",
        )
    validation = {
        "queries": len(selected),
        "excluded_queries": len(excluded),
        "independent_people": len(actual["participants"]),
        "selected_timelines": len(groups) - len(excluded_records),
        "all_three_arms_same_support": True,
        "checks": [
            "record eligibility and donor identities",
            "full and subset confusion matrices",
            "participant metrics",
            "row identities and predictions",
            "coverage by participant",
        ],
    }
    _draw(out, actual, validation)
    labels = (
        "Aligned EEG",
        "Within-record different-class mismatch",
        "Training class prior",
    )
    lines = [
        "# Motor imagery on recordings with feasible different-class pairing",
        "",
        f"The analysis retained {len(selected):,} queries from {validation['selected_timelines']} "
        f"recordings across {len(coverage)} held-out participants. The same queries contribute to "
        "each arm. Each participant contributes equally to mean balanced accuracy.",
        "",
        "| Arm | Mean participant balanced accuracy (%) | Pooled accuracy (%) | Pooled macro F1 (%) |",
        "|---|---:|---:|---:|",
    ]
    for arm, label in zip(ARMS, labels, strict=True):
        metrics = actual["arms"][arm]
        pooled = metrics["pooled"]
        lines.append(
            f"| {label} | {100 * metrics['equal_participant_balanced_accuracy']:.3f} | "
            f"{100 * pooled['accuracy']:.3f} | {100 * pooled['macro_f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "| Aligned minus control | Mean gain (percentage points) | Participant range |",
            "|---|---:|---:|",
        ]
    )
    for arm, label in zip(ARMS[1:], labels[1:], strict=True):
        effect = actual["effects"][arm]
        low, high = effect["range"]
        lines.append(
            f"| {label} | {100 * effect['equal_participant_gain']:.3f} | "
            f"{100 * low:.3f} to {100 * high:.3f} |"
        )
    lines += [
        "",
        "The mismatch uses target labels to find a different-class donor within each "
        "participant and recording. The paired gains describe sensitivity to that reassignment. "
        "The prior uses class counts from training. Ranges describe variation across the "
        "observed participants.",
        "",
        "![Paired participant results](paired_summary.png)",
    ]
    (out / "final_report.md").write_text("\n".join(lines) + "\n")
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    return validation


def _draw(out, results, coverage):
    import matplotlib.pyplot as plt

    colors = {
        "aligned_neural": "#257C81",
        "within_record_different_class_derangement": "#8565A5",
        "train_class_frequency_prior": "#C68138",
    }
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(
            1, 2, figsize=(11.6, 5.4), gridspec_kw={"width_ratios": [1, 1.12]}
        )
        ax = axes[0]
        for p in results["participants"]:
            values = [
                100 * results["arms"][a]["participants"][p]["balanced_accuracy"]
                for a in ARMS
            ]
            ax.plot(range(3), values, color="#A9B1B6", lw=0.8, alpha=0.65, zorder=1)
            for i, (a, v) in enumerate(zip(ARMS, values)):
                ax.scatter(i, v, s=25, color=colors[a], zorder=2)
        means = [
            100 * results["arms"][a]["equal_participant_balanced_accuracy"] for a in ARMS
        ]
        ax.scatter(
            range(3),
            means,
            s=105,
            marker="D",
            color="white",
            edgecolor="#172B35",
            lw=1.4,
            zorder=3,
            label="Equal participant mean",
        )
        ax.set_xticks(
            range(3), ["Aligned EEG", "Different-class\nmismatch", "TRAIN prior"]
        )
        ax.set_ylabel("Balanced accuracy (%) \u2014 higher is better")
        ax.set_ylim(0, 100)
        ax.set_title("A  Paired participant performance", loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.18)
        ax = axes[1]
        for y, control in enumerate(ARMS[1:]):
            e = results["effects"][control]
            values = [
                100 * e["participant_balanced_accuracy_gains"][p]
                for p in results["participants"]
            ]
            offsets = [(i - (len(values) - 1) / 2) * 0.025 for i in range(len(values))]
            ax.scatter(
                values,
                [y + v for v in offsets],
                s=28,
                color=colors[control],
                alpha=0.8,
                label="Participant" if y == 0 else None,
            )
            ax.scatter(
                100 * e["equal_participant_gain"],
                y,
                s=90,
                marker="D",
                color="white",
                edgecolor="#172B35",
                lw=1.3,
                zorder=4,
            )
        ax.axvline(0, color="#59646B", ls="--", lw=0.9)
        ax.set_yticks([0, 1], ["Aligned \u2212 mismatch", "Aligned \u2212 TRAIN prior"])
        ax.set_ylim(1.45, -0.45)
        ax.set_xlabel("Participant gain (percentage points)")
        ax.grid(axis="x", alpha=0.18)
        ax.set_title("B  Descriptive paired gains", loc="left", fontweight="bold")
        fig.suptitle(
            "Motor imagery on recordings with feasible different-class pairing",
            fontsize=14,
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.018,
            f"{coverage['queries']:,} queries from {coverage['selected_timelines']} recordings and "
            f"{coverage['independent_people']} held-out participants.\n"
            f"The selection excludes {coverage['excluded_queries']:,} queries. Points show individual participants.",
            ha="center",
            fontsize=9,
            color="#46535C",
        )
        fig.tight_layout(rect=(0, 0.10, 1, 0.94), w_pad=2)
        fig.savefig(out / "paired_summary.png", dpi=180, facecolor="white")
        plt.close(fig)
