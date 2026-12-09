"""Paired comparison of fixed-window within-cohort and held-person retrieval."""

import csv
import json
from pathlib import Path

import numpy as np

from .fixed_window_settings import read_window_settings


def compare_modes(config):
    """Compare fixed-window within-cohort and held-person retrieval ranks.

    Parameters
    ----------
    config : str, Path or dict
        Experiment configuration or JSON path. `results` contains one
        metrics report and prediction CSV for each mode and a coverage report.
        Both modes must score the same participant/run/trial/sentence keys
        against the original 60-candidate test gallery.

    Returns
    -------
    dict
        Mean retrieval percentiles across all queries and common content, the
        EEG and pairing contrasts, and the paired held-person minus within-cohort
        effect with a sentence-level bootstrap interval. Writes `summary.json`.
    """
    config = read_window_settings(config)
    root = Path(config["results"])
    modes = ["within_cohort", "leave_person_out"]
    reports = {
        mode: json.loads((root / mode / "metrics.json").read_text()) for mode in modes
    }
    assert all(report["complete"] for report in reports.values())
    gallery = reports["within_cohort"]["data"]["test_gallery"]
    if gallery < 2 or reports["leave_person_out"]["data"]["test_gallery"] != gallery:
        raise ValueError(
            "Both prediction modes must use the same gallery size of at least two sentences"
        )
    predictions = {}
    for mode in modes:
        with (root / mode / "test_predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        predictions[mode] = {
            (row["subject"], row["run"], row["trial"], row["sentence_key"]): row
            for row in rows
        }
    identity = sorted(predictions[modes[0]])
    assert set(identity) == set(predictions[modes[1]])
    subjects = sorted({key[0] for key in identity})
    common = set.intersection(
        *[{key[3] for key in identity if key[0] == subject} for subject in subjects]
    )
    common_rows = [key for key in identity if key[3] in common]
    arms = ["context", "context_eyes", "context_eeg", "context_eyes_eeg"]
    common_metrics = {
        mode: {
            arm: float(
                np.mean(
                    [
                        1
                        - (float(predictions[mode][key][arm + "_rank"]) - 1)
                        / (gallery - 1)
                        for key in common_rows
                    ]
                )
            )
            for arm in arms
        }
        for mode in modes
    }
    delta = np.asarray(
        [
            (
                float(predictions["within_cohort"][key]["context_eyes_eeg_rank"])
                - float(predictions["leave_person_out"][key]["context_eyes_eeg_rank"])
            )
            / (gallery - 1)
            for key in identity
        ]
    )
    sentence = np.asarray([key[3] for key in identity])
    grouped = np.asarray([delta[sentence == key].mean() for key in np.unique(sentence)])
    boot = (
        np.random.default_rng(config["seed"])
        .choice(grouped, (config["bootstrap_replicates"], len(grouped)), replace=True)
        .mean(1)
    )
    result = {
        "complete": True,
        f"same_test_queries_and_fixed_{gallery}_sentence_gallery": True,
        "coverage": json.loads((root / "coverage.json").read_text()),
        "mean_percentile_rank": {
            mode: {arm: reports[mode]["metrics"][arm]["percentile_rank"] for arm in arms}
            for mode in modes
        },
        "fusion_primary_and_shuffle_effects": {
            mode: {
                "eeg_increment": reports[mode]["primary"],
                "aligned_minus_shuffle": reports[mode]["alignment_control"],
            }
            for mode in modes
        },
        "fully_shared_test_content": {
            "sentences": len(common),
            "queries": len(common_rows),
            "sentence_keys": sorted(common),
            "mean_percentile_rank": common_metrics,
            "caveat": f"Sentences retained in all {len(subjects)} participants, scored against all {gallery} original test candidates.",
        },
        "fusion_leave_person_out_minus_within_cohort": {
            "trial_weighted_delta": float(delta.mean()),
            "sentence_weighted_delta": float(grouped.mean()),
            "sentence_bootstrap_95ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        },
        "limitations": [
            "Exploratory analyses: original N01 test results were inspected before these follow-ups.",
            f"Eligibility requires the display to last at least {config['window_seconds']:g} seconds. All predictors use that fixed window.",
            "Earlier full-window results also differ in EEG features and final-fit policy; comparison to them is not a pure duration-only ablation.",
            "Leave-person-out excludes all held-person training/calibration and test content from other people; it also has fewer training people/trials than the within-cohort fit.",
            "Bootstrap intervals condition on the observed participant/fold set; no population-level claims or independent-replication claim.",
            "These are fixed-feature ridge retrieval baselines, not EEGNet, an EEG foundation model, open-ended reconstruction, or neural-origin identification.",
        ],
    }
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if not config.get("write_plots", True):
        return result
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, values, title in [
        (
            axes[0],
            result["mean_percentile_rank"],
            f"All {len(identity)} matched held-out queries",
        ),
        (
            axes[1],
            common_metrics,
            f"{len(common_rows)} queries / {len(common)} sentences shared by all {len(subjects)} people",
        ),
    ]:
        x = np.arange(len(arms))
        for mode, offset, color, label in zip(
            modes,
            [-0.18, 0.18],
            ["#30679c", "#d49242"],
            ["Within cohort", "Held person + held content"],
        ):
            axis.bar(
                x + offset,
                [values[mode][arm] for arm in arms],
                width=0.36,
                color=color,
                label=label,
            )
        axis.set_xticks(x, ["Context", "+ eyes", "+ EEG", "+ eyes + EEG"])
        axis.axhline(0.5, color="black", ls="--", lw=1)
        axis.set(ylim=(0, 1), title=title, ylabel="Mean retrieval percentile rank")
        axis.legend(fontsize=8)
    fig.suptitle(
        f"ZuCo fixed {config['window_seconds']:g}-second EEG/eye windows, {gallery}-candidate gallery"
    )
    fig.tight_layout()
    fig.savefig(root / "within_vs_held_person.png", dpi=180)
    plt.close(fig)
    return result
