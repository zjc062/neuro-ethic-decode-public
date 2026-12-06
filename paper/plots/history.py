"""Figures 2 and S3. Plot the word-history and instruction-transfer results."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

INK = "#213442"
TEAL = "#147d83"
NAVY = "#315f80"
GRAY = "#72848e"
MISMATCH = "#f7e8df"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": "#b5c1c8",
    "axes.axisbelow": True,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
}
HISTORIES = {
    "oracle_CN": "Ground-truth history",
    "shared_CN": "Shared decoded history",
    "selected_CN": "Model-generated history",
}


def _panel(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=9, weight="bold", va="top")
    fig.text(x + 0.028, y, title, fontsize=9, va="top")


def _offsets(count):
    """Separate observations deterministically within each categorical row."""
    return 0.16 * np.sin(np.arange(count) * 2.399963229728653)


def _example_table(fig, example):
    _panel(fig, 0.02, 0.98, "A", "Word prediction from EEG under three word histories")
    ax = fig.add_axes([0.02, 0.746, 0.96, 0.182])
    ax.set_axis_off()
    words = example["words"]
    column = example["word_position"] - 1
    keys = ["target", *HISTORIES]
    labels = ["Presented words", *HISTORIES.values()]
    widths = [
        max(len(words[key][i]) for key in keys) + 2 for i in range(len(words["target"]))
    ]
    edges = 0.29 + 0.71 * np.r_[0, np.cumsum(widths)] / sum(widths)
    for row, (key, label) in enumerate(zip(keys, labels)):
        y = 0.875 - 0.25 * row
        weight = "bold" if key == "target" else "normal"
        ax.text(0, y, label, fontsize=7.5, va="center", weight=weight)
        for i, token in enumerate(words[key]):
            left, right = edges[i : i + 2]
            if token != words["target"][i]:
                ax.add_patch(
                    Rectangle((left, y - 0.11), right - left, 0.22, color=MISMATCH, lw=0)
                )
            ax.text(
                (left + right) / 2,
                y,
                token,
                ha="center",
                va="center",
                fontsize=7.5,
                weight=weight,
            )
    ax.add_patch(
        Rectangle(
            (edges[column], 0),
            edges[column + 1] - edges[column],
            1,
            fill=False,
            ec=GRAY,
            lw=0.8,
        )
    )


def _gain_plot(ax, participants, summary_rows, labels, fields, color, limits):
    for y, (row, field) in enumerate(zip(summary_rows, fields)):
        cohort = participants[participants["cohort"] == row["cohort"]]
        values = 100 * cohort[field]
        mean = 100 * row["mean_gain"]
        ax.scatter(
            values, y + _offsets(len(values)), s=7, c=color, alpha=0.55, linewidths=0
        )
        ax.scatter(mean, y, s=22, marker="D", c=INK, zorder=3)
        ax.annotate(
            f"{mean:+.3f}",
            (mean, y),
            xytext=(3, 8),
            textcoords="offset points",
            fontsize=7,
        )
    ax.axvline(0, color=GRAY, lw=0.7)
    ax.grid(axis="x", color="#e3e9ec", lw=0.6)
    ax.set(
        xlim=limits,
        ylim=(len(labels) - 0.45, -0.55),
        xlabel="Accuracy change (percentage points)",
    )
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=2.5)
    ax.tick_params(axis="y", length=0)


def _paired_accuracy(ax, participants, summary):
    cohort = participants[participants["cohort"] == "C02"]
    left = 100 * cohort["ground_truth_accuracy"]
    right = 100 * cohort["model_generated_accuracy"]
    offsets = _offsets(len(cohort))
    ax.plot(
        np.stack((offsets, 1 + offsets)),
        np.stack((left, right)),
        color=GRAY,
        lw=0.42,
        alpha=0.19,
    )
    for x, (values, key, color) in enumerate(
        [(left, "ground_truth_accuracy", NAVY), (right, "model_generated_accuracy", TEAL)]
    ):
        mean = 100 * summary["mean_accuracy"][key]
        ax.scatter(x + offsets, values, s=7, c=color, alpha=0.65, lw=0)
        ax.hlines(mean, x - 0.24, x + 0.24, color=INK, lw=1.2)
        ax.text(x, mean + 3.6, f"{mean:.2f}%", ha="center", fontsize=7.5)
    ax.axhline(summary["chance_percent"], color=GRAY, lw=0.8, ls=":")
    ax.grid(axis="y", color="#e3e9ec", lw=0.6)
    ax.set(xlim=(-0.42, 1.42), ylim=(-1, 40), ylabel="Word accuracy (%)")
    ax.set_xticks([0, 1], ["Ground-truth\nhistory", "Model-generated\nhistory"])
    ax.text(
        1,
        1.04,
        f"{len(cohort)} participants",
        ha="right",
        transform=ax.transAxes,
        color=GRAY,
        fontsize=7,
    )
    ax.tick_params(length=2.5)


def _transfers(fig, path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig.text(
        0.02,
        0.32,
        "Intracortical word decoding under the same or the other instruction",
        fontsize=9,
    )
    participants = list(dict.fromkeys(r["participant"] for r in rows))
    cmap = LinearSegmentedColormap.from_list(
        "instruction_accuracy",
        [(0, "#f2f5f7"), (0.4, "#a6c9cd"), (0.75, TEAL), (1, "#08484d")],
    )
    for i, participant in enumerate(participants):
        selected = [r for r in rows if r["participant"] == participant]
        tests = list(dict.fromkeys(r["test_instruction"] for r in selected))
        values = {
            (r["training_relation"], r["test_instruction"]): float(
                r["balanced_accuracy_percent"]
            )
            for r in selected
        }
        matrix = np.array(
            [[values[relation, test] for test in tests] for relation in ("Same", "Other")]
        )
        x = 0.118 + 0.203 * i
        _panel(fig, x - 0.016, 0.293, "DEFG"[i], participant)
        ax = fig.add_axes([x, 0.08, 0.169, 0.166])
        image = ax.imshow(
            matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest"
        )
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value >= 70 else INK,
                fontsize=7,
            )
        ax.set_xticks(
            [0, 1], [s.replace("imaginedlistening", "imagined\nlistening") for s in tests]
        )
        ax.set_yticks([0, 1], ["Same", "Other"] if i == 0 else ["", ""])
        if i == 0:
            ax.set_ylabel("Training instruction", fontsize=7)
        ax.set_xticks([0.5], minor=True)
        ax.set_yticks([0.5], minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="both", length=0, labelsize=6.6, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(
        image, cax=fig.add_axes([0.922, 0.08, 0.012, 0.166]), ticks=[0, 50, 100]
    )
    colorbar.ax.tick_params(length=2, pad=2, labelsize=6.5)
    colorbar.set_label("Balanced accuracy (%)", fontsize=6.5, labelpad=3)
    colorbar.outline.set_visible(False)


def _inputs(data_dir):
    folder = Path(data_dir) / "history"
    example = json.loads((folder / "example.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    participants = np.genfromtxt(
        folder / "participants.csv",
        names=True,
        delimiter=",",
        dtype=None,
        encoding="utf-8",
    )
    return folder, example, summary, participants


def render_02(data_dir, output_pdf, assets_dir=None):
    """Plot all seven panels from the published display values and trial example."""
    folder, example, summary, participants = _inputs(data_dir)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.09, 5.48))
        _example_table(fig, example)
        _panel(fig, 0.02, 0.718, "B", "Gain from adding the current EEG")
        _gain_plot(
            fig.add_axes([0.16, 0.469, 0.27, 0.19]),
            participants,
            summary["fixed_history"],
            [
                "Ground-truth\n(222)",
                "Shared decoded\n(222)",
                "Shared decoded\nsecond lab (38)",
            ],
            ["ground_truth_gain", "shared_gain", "shared_gain"],
            TEAL,
            (-4, 8),
        )
        _panel(fig, 0.54, 0.718, "C", "Accuracy with each word history")
        _paired_accuracy(fig.add_axes([0.633, 0.469, 0.315, 0.19]), participants, summary)
        _transfers(fig, folder / "instruction_transfer.csv")
        fig.savefig(output_pdf)
        plt.close(fig)


def render_s03(data_dir, output_pdf, assets_dir=None):
    """Plot the supplied prefixes, equal-participant gains and paired word losses."""
    folder, example, summary, participants = _inputs(data_dir)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.09, 4.78))
        position = example["word_position"]
        target = example["words"]["target"][position - 1]
        _panel(fig, 0.02, 0.976, "A", f"At word {position}, the target is “{target}”")
        ax = fig.add_axes([0.034, 0.516, 0.50, 0.388])
        ax.set_axis_off()
        ax.text(0, 1, "Supplied earlier words", color=GRAY, fontsize=7.5)
        ax.text(0.8, 1, "Prediction", color=GRAY, fontsize=7.5, ha="center")
        for i, (key, label) in enumerate(HISTORIES.items()):
            y = 0.852 - i * 0.307
            ax.text(
                0,
                y,
                label,
                color=NAVY if i == 0 else TEAL if i == 2 else GRAY,
                fontsize=7.2,
            )
            ax.text(0, y - 0.12, example["prefixes"][key], fontsize=7.5)
            ax.annotate(
                "",
                (0.721, y - 0.1),
                (0.625, y - 0.1),
                arrowprops={"arrowstyle": "->", "lw": 0.7, "color": GRAY},
            )
            ax.text(
                0.8,
                y - 0.12,
                example["words"][key][position - 1],
                ha="center",
                fontsize=7.5,
                bbox={"facecolor": MISMATCH, "edgecolor": "none", "pad": 2.5},
            )
        _panel(fig, 0.583, 0.976, "B", "Each system generates its own history")
        fig.text(
            0.61, 0.89, "EEG + language minus language only", color=GRAY, fontsize=7.2
        )
        _gain_plot(
            fig.add_axes([0.704, 0.61, 0.26, 0.23]),
            participants,
            summary["own_history"],
            ["Original\n(222)", "Second lab\n(38)"],
            ["model_generated_gain"] * 2,
            NAVY,
            (-4, 4),
        )
        _panel(fig, 0.02, 0.483, "C", "Word prediction log loss")
        loss = summary["loss"]
        low, high = loss["axis_range_nats"]
        ax = fig.add_axes([0.16, 0.112, 0.275, 0.30])
        cmap = LinearSegmentedColormap.from_list(
            "word_counts", ["#e9f0f4", "#8ab8c5", NAVY, "#172f46"]
        )
        with np.load(folder / "word_losses.npz", allow_pickle=False) as pairs:
            bins = ax.hexbin(
                pairs["self_C__log_loss"],
                pairs["selected_CN__log_loss"],
                gridsize=loss["gridsize"],
                extent=(low, high, low, high),
                mincnt=1,
                bins="log",
                cmap=cmap,
                linewidths=0,
            )
        ax.plot([low, high], [low, high], color=GRAY, ls="--", lw=0.7)
        ax.set(
            xlim=(low, high),
            ylim=(low, high),
            aspect="equal",
            xticks=[0, 15, 30],
            yticks=[0, 15, 30],
            xlabel="Language only (nats)",
            ylabel="EEG + language (nats)",
        )
        colorbar = fig.colorbar(bins, cax=fig.add_axes([0.443, 0.112, 0.015, 0.30]))
        colorbar.set_label("Words", fontsize=7.5)
        fig.text(
            0.60,
            0.36,
            f"{loss['count']:,} words from {loss['participants']} participants",
            fontsize=8,
        )
        fig.text(0.60, 0.285, "Mean log loss by participant", fontsize=8, weight="bold")
        language, combined = loss["participant_means_nats"]
        fig.text(
            0.60,
            0.218,
            f"Language only     {language:.3f} nats\nEEG + language   {combined:.3f} nats",
            fontsize=7.7,
            va="top",
        )
        fig.text(
            0.60,
            0.09,
            f"Uniform reference     {loss['uniform_reference_nats_display']:.2f} nats",
            fontsize=7.7,
        )
        fig.savefig(output_pdf)
        plt.close(fig)
