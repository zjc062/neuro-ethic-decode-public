"""Compare the two eye–EEG retrieval fits on matched held-out sentences."""

import csv
import json
from pathlib import Path

import numpy as np

from .eye_retrieval import write_json


def compare(config):
    """Compare the two duration conditions on paired held-out sentences.

    Parameters
    ----------
    config : path-like
        Experiment JSON containing both results directories and sentence bootstrap
        settings.

    Returns
    -------
    dict
        Retrieval scores for both conditions, effects of EEG and explicit duration, and
        95% paired sentence-bootstrap intervals. Also writes the summary to the configured
        destination.
    """
    config = json.loads(Path(config).read_text())
    root = Path(config["summary"])
    root.mkdir(parents=True, exist_ok=True)
    folders = [
        Path(config["conditions"][name]["results"])
        for name in ("with_duration", "without_duration")
    ]
    reports = [json.loads((folder / "metrics.json").read_text()) for folder in folders]
    assert all(report["complete"] for report in reports)
    splits = [(folder / "sentence_split.json").read_bytes() for folder in folders]
    assert splits[0] == splits[1], "Comparisons must use identical content splits"
    rows = []
    for folder in folders:
        with (folder / "test_predictions.csv").open(newline="") as stream:
            rows.append(list(csv.DictReader(stream)))
    identities = [
        [(row["subject"], row["run"], row["trial"], row["sentence_key"]) for row in group]
        for group in rows
    ]
    assert identities[0] == identities[1], (
        "Comparisons must use identical held-out trials"
    )
    gallery = reports[0]["data"]["candidate_gallery_size"]
    assert gallery == reports[1]["data"]["candidate_gallery_size"]
    delta = np.array(
        [
            (float(right["context_rank"]) - float(left["context_rank"])) / (gallery - 1)
            for left, right in zip(*rows)
        ]
    )
    sentence = np.array([row["sentence_key"] for row in rows[0]])
    grouped = np.array([delta[sentence == key].mean() for key in np.unique(sentence)])
    bootstrap = (
        np.random.default_rng(config["seed"])
        .choice(grouped, (config["bootstrap_replicates"], len(grouped)), replace=True)
        .mean(1)
    )
    names = ["context", "context_eyes", "context_eeg", "context_eyes_eeg"]
    result = {
        "complete": True,
        "source_metrics": [str(folder / "metrics.json") for folder in folders],
        "same_split_and_test_rows_verified": True,
        "data": reports[0]["data"],
        "percentile_rank_by_context": {
            label: {name: report["metrics"][name]["percentile_rank"] for name in names}
            for label, report in zip(
                ["participant_plus_duration", "participant_only"], reports
            )
        },
        "context_only_duration_increment": {
            "trial_weighted_delta": float(delta.mean()),
            "sentence_weighted_delta": float(grouped.mean()),
            "sentence_cluster_bootstrap_95ci": np.quantile(
                bootstrap, [0.025, 0.975]
            ).tolist(),
            "uncertainty_scope": "Paired sentence resampling conditional on the same ten participants, not population inference",
        },
        "eeg_increment_beyond_eyes": [report["primary"] for report in reports],
        "aligned_vs_shuffled_eeg": [report["alignment_control"] for report in reports],
        "interpretation_limits": [
            "Duration ablation was requested after seeing the initial comparison; it is explicitly exploratory.",
            "Removing explicit duration from context does not remove known onset/offset access, variable EEG windows, or duration information in eye summaries.",
            "This is frozen GPT-2-target retrieval with ridge on fixed features, not text generation, EEGNet, or neural-origin identification.",
            "Candidate gallery has 60 known sentences; same participants contribute training and testing but exact normalized test sentences never occur in training.",
        ],
    }
    write_json(root / "duration_ablation.json", result)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    positions = np.arange(len(names))
    for shift, color, label, report in zip(
        [-0.18, 0.18],
        ["#30679c", "#d49242"],
        ["Participant + observed duration", "Participant only"],
        reports,
    ):
        axes[0].bar(
            positions + shift,
            [report["metrics"][name]["percentile_rank"] for name in names],
            width=0.36,
            color=color,
            label=label,
        )
    axes[0].set_xticks(positions, ["Context", "+ eyes", "+ EEG", "+ eyes + EEG"])
    axes[0].axhline(0.5, color="black", ls="--", lw=1)
    axes[0].set(
        ylim=(0, 1),
        ylabel="Mean retrieval percentile rank",
        title=f"Same {len(rows[0])} held-out trials / {gallery} candidate sentences",
    )
    axes[0].legend(fontsize=8)
    for i, report in enumerate(reports):
        estimate = report["alignment_control"]["sentence_weighted_delta"]
        lo, hi = report["alignment_control"]["sentence_cluster_bootstrap_95ci"]
        axes[1].errorbar(
            estimate,
            i,
            xerr=[[estimate - lo], [hi - estimate]],
            fmt="o",
            color=["#30679c", "#d49242"][i],
            capsize=4,
        )
    axes[1].set_yticks([0, 1], ["With explicit duration", "Without explicit duration"])
    axes[1].set_ylim(-0.5, 1.5)
    axes[1].xaxis.set_major_locator(MaxNLocator(5))
    axes[1].axvline(0, color="black", ls="--", lw=1)
    axes[1].set(
        xlabel="Aligned EEG minus mean matched EEG shuffle",
        title="Paired sentence-bootstrap 95% intervals\nConditional on these ten participants",
    )
    fig.tight_layout()
    fig.savefig(root / "duration_ablation.png", dpi=180)
    plt.close(fig)
    return result
