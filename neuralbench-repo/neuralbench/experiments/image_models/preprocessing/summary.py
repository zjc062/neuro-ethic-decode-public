"""Summarize ten THINGS-EEG2 participants from saved preprocessing scores."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

VARIANTS = ("aligned", "pairing_control", "no_eeg_prior")
REPEATS = {"1": 800, "4": 200}
METRICS = (
    "top1",
    "top5",
    "correct_accepted",
    "wrong_accepted",
    "absent_false_acceptance",
)
CONTRASTS = {
    "baseline_retained_minus_full": ("native", "baseline_off"),
    "baseline_removed_minus_full": ("baseline_offset", "baseline_off"),
    "reference_retained_minus_full": ("car", "native"),
    "reference_removed_minus_full": ("reference_common", "native"),
    "time_retained_minus_full": ("coarse10", "native"),
    "time_removed_minus_full": ("time_residual", "native"),
    "antialias_minus_native_box": ("antialias", "native"),
}


def _values(row):
    return {
        "top1": row["test_closed"]["top1"],
        "top5": row["test_closed"]["top5"],
        "correct_accepted": row["test"]["present_correct_accepted_rate"],
        "wrong_accepted": row["test"]["present_wrong_accepted_rate"],
        "absent_false_acceptance": row["test"]["absent_false_acceptance"],
    }


def summarize(reports):
    """Compute paired within-person effects and average equally across people.

    Parameters
    ----------
    reports : list of dict
        Held-out reports for ten participants in subject order, containing all
        eight fitted representations, three controls and both repeat counts.

    Returns
    -------
    dict
        Per-participant and cohort retrieval metrics, aligned contrasts and
        changes in aligned-minus-paired performance for each waveform factor.
    """
    if [r["subject"] for r in reports] != list(range(1, 11)):
        raise ValueError("Expected one report for each participant 1 through 10")
    arms = list(reports[0]["arms"])
    expected_arms = {arm for pair in CONTRASTS.values() for arm in pair}
    limits = reports[0]["limits"]
    participants = []
    effects = []
    for report in reports:
        subject = report["subject"]
        scores = report["arms"]
        if (
            report["status"] != "complete"
            or report["paired_exclusions"] != 0
            or set(scores) != expected_arms
            or report["queries_per_repeat"] != REPEATS
            or report["limits"] != limits
        ):
            raise ValueError(
                f"Incomplete or incompatible preprocessing scores for participant {subject}"
            )
        by_condition = {}
        for arm in arms:
            for repeat, count in REPEATS.items():
                variants = scores[arm][repeat]
                if any(variants[v]["test_closed"]["n"] != count for v in VARIANTS):
                    raise ValueError(
                        f"Unexpected test query count for participant {subject}, {arm}, R{repeat}"
                    )
                metrics = {v: _values(variants[v]) for v in VARIANTS}
                by_condition[arm, repeat] = metrics
                participants.append(
                    dict(
                        subject=subject,
                        arm=arm,
                        repeat=repeat,
                        queries=count,
                        metrics=metrics,
                    )
                )
        for name, (first_arm, second_arm) in CONTRASTS.items():
            for repeat in REPEATS:
                first = by_condition[first_arm, repeat]
                second = by_condition[second_arm, repeat]
                effects.append(
                    {
                        "subject": subject,
                        "contrast": name,
                        "repeat": repeat,
                        "aligned_effect": {
                            m: first["aligned"][m] - second["aligned"][m] for m in METRICS
                        },
                        "alignment_gain_difference": {
                            m: (first["aligned"][m] - first["pairing_control"][m])
                            - (second["aligned"][m] - second["pairing_control"][m])
                            for m in METRICS
                        },
                    }
                )
    cohort = []
    for repeat in REPEATS:
        for arm in arms:
            group = [x for x in participants if x["repeat"] == repeat and x["arm"] == arm]
            assert len(group) == 10
            cohort.append(
                {
                    "repeat": repeat,
                    "arm": arm,
                    "n_people": 10,
                    "metrics": {
                        v: {
                            m: float(np.mean([x["metrics"][v][m] for x in group]))
                            for m in METRICS
                        }
                        for v in VARIANTS
                    },
                }
            )
    effect_means = []
    for name in CONTRASTS:
        for repeat in REPEATS:
            group = [
                x for x in effects if x["contrast"] == name and x["repeat"] == repeat
            ]
            assert len(group) == 10
            effect_means.append(
                {
                    "contrast": name,
                    "repeat": repeat,
                    "n_people": 10,
                    **{
                        field: {
                            m: float(np.mean([x[field][m] for x in group]))
                            for m in METRICS
                        }
                        for field in ["aligned_effect", "alignment_gain_difference"]
                    },
                }
            )
    return {
        "status": "complete",
        "participants": participants,
        "participant_effects": effects,
        "cohort": cohort,
        "cohort_effects": effect_means,
        "unit": "Equal mean across ten participants for each of R1 and R4, with four fixed trials per image.",
        "primary": "R4 top1 and present_correct_accepted_rate; R1 and other metrics retained as secondary conditions",
        "joint_aliases": {
            "baseline_joint": "baseline_off",
            "reference_joint": "native",
            "time_joint": "native",
        },
        "limits": limits,
    }


def summarize_cohort(output):
    """Write the ten-person paired contrasts to ``cohort.json``.

    Parameters
    ----------
    output : str or pathlib.Path
        Directory containing the ``sub-01`` through ``sub-10`` participant reports.
    """
    folder = Path(output)
    reports = [
        json.loads((folder / f"sub-{subject:02d}" / "complete.json").read_text())
        for subject in range(1, 11)
    ]
    summary = summarize(reports)
    with NamedTemporaryFile("w", dir=folder, delete=False) as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        temporary = Path(stream.name)
    temporary.replace(folder / "cohort.json")
