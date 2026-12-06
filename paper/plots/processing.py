"""Draw the fMRI and EEG processing comparisons from participant-level results."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK = "#253847"
COLORS = ["#167c86", "#db8c36", "#7c65a8", "#ba5a70"]
TEAL = "#167c86"
ORANGE = "#b66b24"
GREY = "#a2aeb5"


def _style_fmri_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9eafb9")
    ax.set_yticks([])
    ax.tick_params(axis="x", length=3, pad=4)
    ax.grid(axis="x", color="#e6ecef", lw=0.6)
    ax.set_axisbelow(True)


def _fmri_plot(values):
    subjects = [str(subject) for subject in values["participants"]]
    absolute = values["absolute"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.labelsize": 8.3,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 8.1,
            "xtick.color": "#233744",
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig = plt.figure(figsize=(170 / 25.4, 178 / 25.4))
    role_handles = [
        Line2D(
            [], [], ls="", marker="o", ms=4, color=INK, label="Matched training pairs"
        ),
        Line2D(
            [], [], ls="", marker="x", ms=4, color=INK, label="Mismatched training pairs"
        ),
    ]
    fig.legend(
        handles=role_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.985),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.5,
    )
    top_labels = [
        "Centered",
        "Scaled",
        "Scaled +\n64 components",
        "Scaled +\nsmoothing",
        "Mean features\n(no fMRI)",
    ]
    label_ax = fig.add_axes([0.025, 0.60, 0.25, 0.27])
    label_ax.set_ylim(4.6, -0.6)
    label_ax.axis("off")
    for y, label in enumerate(top_labels):
        label_ax.text(0, y, label, va="center", fontsize=8.3)
    for index, (metric, title, xlabel) in enumerate(
        [
            ("mean_image_cosine", "A  Feature similarity", "Target-feature similarity"),
            ("top1", "B  Retrieval accuracy", "Top-1 accuracy (%)"),
        ]
    ):
        x0 = [0.30, 0.70][index]
        ax = fig.add_axes([x0, 0.60, [0.31, 0.285][index], 0.27])
        ax.set_ylim(4.6, -0.6)
        _style_fmri_axes(ax)
        ax.set_title(title, loc="left", fontsize=8.8, weight="bold", pad=10)
        for offset, subject, color in zip(np.linspace(-0.16, 0.16, 4), subjects, COLORS):
            for alignment, marker in [("aligned", "o"), ("group_misaligned", "x")]:
                observations = absolute[metric][f"{subject}/{alignment}"]
                ax.scatter(
                    observations,
                    np.arange(len(values["arms"])) + offset,
                    marker=marker,
                    color=color,
                    s=19 if marker == "o" else 22,
                    linewidths=0.8,
                    alpha=0.85,
                    zorder=3,
                )
            prior = absolute[metric][f"{subject}/mean_embedding_baseline"]
            ax.scatter(prior, 4 + offset, marker="s", color="#5d6d77", s=18, zorder=3)
        ax.axhline(3.5, color="#b9c5cc", lw=0.6)
        if index == 0:
            ax.set_xticks([0.66, 0.70, 0.74, 0.78])
            ax.set_xlim(0.658, 0.782)
        else:
            ax.set_xlim(-0.20, 8.45)
            ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel(xlabel, labelpad=5)
    difference_labels = [
        "Scaled minus\ncentered",
        "64 components\nminus scaled",
        "Smoothing minus scaled:\nmatched pairs",
        "Smoothing minus scaled:\nmismatched pairs",
    ]
    label_ax = fig.add_axes([0.025, 0.19, 0.255, 0.265])
    label_ax.set_ylim(3.6, -0.6)
    label_ax.axis("off")
    for y, label in enumerate(difference_labels):
        label_ax.text(0, y, label, va="center", fontsize=8.2)
    for index, (metric, title, xlabel) in enumerate(
        [
            ("mean_image_cosine", "C  Change in similarity", "Similarity change"),
            ("top1", "D  Change in retrieval", "Change (percentage points)"),
        ]
    ):
        x0 = [0.30, 0.70][index]
        plot_width = [0.235, 0.21][index]
        mean_column = [1.40, (0.989 - 0.70) / 0.21][index]
        ax = fig.add_axes([x0, 0.19, plot_width, 0.265])
        ax.set_ylim(3.6, -0.6)
        _style_fmri_axes(ax)
        ax.set_title(title, loc="left", fontsize=8.8, weight="bold", pad=12)
        ax.axvline(0, color="#788b97", lw=0.8, ls=(0, (3, 3)))
        for y, row in enumerate(values["contrasts"]):
            observations = row[metric]["participants"]
            mean = row[metric]["mean"]
            ax.scatter(
                observations,
                y + np.linspace(-0.14, 0.14, 4),
                c=COLORS,
                s=20,
                alpha=0.85,
                zorder=3,
            )
            ax.scatter([mean], [y], marker="D", color=INK, s=26, zorder=4)
            text = (
                ("\u2248 0" if abs(mean) < 1e-6 else f"{mean:+.4f}")
                if index == 0
                else ("0.00" if abs(mean) < 1e-9 else f"{mean:+.2f}")
            )
            ax.text(
                mean_column,
                y,
                text,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8.1,
                color=INK,
            )
        ax.text(
            mean_column,
            1.03,
            "Mean",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.1,
            color="#657984",
        )
        if index == 0:
            ax.set_xlim(-0.043, 0.004)
            ax.set_xticks([-0.04, -0.02, 0])
        else:
            ax.set_xlim(-6.1, 1.1)
            ax.set_xticks([-6, -3, 0])
        ax.set_xlabel(xlabel, labelpad=5)
    person_handles = [
        Line2D([], [], ls="", marker="o", ms=4, color=color, label=s)
        for s, color in zip(subjects, COLORS)
    ]
    person_handles.append(
        Line2D([], [], ls="", marker="D", ms=4.3, color=INK, label="Mean")
    )
    fig.legend(
        handles=person_handles,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.055),
        ncol=5,
        title="Participant (A-D)",
        title_fontsize=8.3,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.1,
    )
    return fig


def _eeg_plot(values):
    metrics = ("top1", "correct_accepted", "absent_false_acceptance")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.labelsize": 8.3,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    width_mm, height_mm = 170, 162
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    labels = fig.add_axes([0.025, 0.365, 0.29, 0.49])
    labels.set_ylim(6.65, -0.65)
    labels.set_xlim(0, 1)
    labels.axis("off")
    for y, row in enumerate(values["contrasts"]):
        labels.text(0, y - 0.13, row["label"], fontsize=8.3, va="center")
        labels.text(
            0,
            y + 0.20,
            "minus " + row["comparison"],
            fontsize=8.1,
            va="center",
            color="#5f707b",
        )
    titles = [
        ("A  Correct retrieval", "Top-1, all trials"),
        ("B  Correct retained", "Target present"),
        ("C  False retained", "Target absent"),
    ]
    limits = [(-1.12, 0.62), (-0.62, 0.62), (-60, 106)]
    ticks = [[-1, -0.5, 0, 0.5], [-0.5, 0, 0.5], [-50, 0, 50, 100]]
    offsets = np.linspace(-0.15, 0.15, len(values["participant_order"]))
    for index, metric in enumerate(metrics):
        x0 = 0.335 + index * 0.221
        ax = fig.add_axes([x0, 0.365, 0.190, 0.49])
        ax.set_xlim(*limits[index])
        ax.set_ylim(6.65, -0.65)
        ax.set_xticks(ticks[index])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", width=0.6, length=3, pad=3)
        ax.axvline(0, lw=0.75, ls=(0, (3, 3)), color="#788994", zorder=1)
        ax.grid(axis="x", color="#e5eaed", linewidth=0.6)
        for y in range(len(values["contrasts"])):
            ax.axhline(y + 0.47, color="#edf0f2", lw=0.55, zorder=0)
        color = ORANGE if metric == "absent_false_acceptance" else TEAL
        for y, row in enumerate(values["contrasts"]):
            entry = row["metrics"][metric]
            observed = entry["participants"]
            mean = entry["mean"]
            ax.scatter(
                observed, y + offsets, s=10, c=GREY, alpha=0.8, linewidths=0, zorder=2
            )
            ax.scatter(
                [mean],
                [y],
                s=22,
                marker="D",
                c=color,
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )
            text = "0.00" if abs(mean) < 1e-9 else f"{mean:+.2f}"
            ax.text(
                0.99,
                y + 0.32,
                text,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8.1,
                color=color,
            )
        fig.text(x0, 0.905, titles[index][0], fontsize=8.5, weight="bold")
        fig.text(x0, 0.882, titles[index][1], fontsize=8.1, color="#5f707b")
    fig.text(0.025, 0.905, "Condition and comparison", fontsize=8.5, weight="bold")
    fig.legend(
        handles=[
            Line2D(
                [], [], ls="", marker="o", ms=3.2, color=GREY, label="10 participants"
            ),
            Line2D([], [], ls="", marker="D", ms=4, color=INK, label="Participant mean"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.013, 0.976),
        frameon=False,
        ncol=2,
        handlelength=1,
        handletextpad=0.5,
        columnspacing=1.7,
        fontsize=8.3,
    )
    fig.text(0.335, 0.315, "Change (percentage points)", fontsize=8.3)
    fig.text(
        0.975, 0.315, "Higher means more errors", color=ORANGE, fontsize=8.1, ha="right"
    )
    fig.text(
        0.025,
        0.268,
        "D  Absolute rates for four processing conditions",
        fontsize=8.7,
        weight="bold",
    )
    table = fig.add_axes([0.025, 0.037, 0.95, 0.212])
    table.axis("off")
    table.set_xlim(0, 1)
    table.set_ylim(0, 5.5)
    table.text(0, 5.12, "Processing", fontsize=8.3, weight="bold", va="center")
    table.text(
        0.58,
        5.20,
        "Correct retained",
        fontsize=8.3,
        weight="bold",
        ha="center",
        color=TEAL,
    )
    table.text(
        0.58, 4.77, "target-present trials", fontsize=8.1, ha="center", color="#5f707b"
    )
    table.text(
        0.91,
        5.20,
        "False retained",
        fontsize=8.3,
        weight="bold",
        ha="center",
        color=ORANGE,
    )
    table.text(
        0.91, 4.77, "target-absent trials", fontsize=8.1, ha="center", color="#5f707b"
    )
    table.axhline(4.46, color="#b9c4cb", lw=0.75)
    for i, row in enumerate(values["absolute_rates"]):
        y = 3.83 - i
        table.text(0, y, row["label"], fontsize=8.3, va="center")
        table.text(
            0.58,
            y,
            f"{row['correct_retained_count']} / {row['target_present_trials']:,} ({row['correct_retained_percent']:.2f}%)",
            fontsize=8.3,
            va="center",
            ha="center",
            color=TEAL,
        )
        table.text(
            0.91,
            y,
            f"{row['false_retained_percent_of_target_absent_trials']:.2f}%",
            fontsize=8.3,
            va="center",
            ha="center",
            color=ORANGE,
        )
        table.axhline(y - 0.5, color="#edf0f2", lw=0.6)
    return fig


def _write_plot(plot, source, output_pdf):
    values = json.loads(source.read_text(encoding="utf-8"))
    with mpl.rc_context(rc=mpl.rcParamsDefault):
        fig = plot(values)
        try:
            fig.savefig(output_pdf, dpi=300, facecolor="white")
        finally:
            plt.close(fig)


def render_s19(data_dir: Path, output_pdf: Path, assets_dir: Path | None = None) -> None:
    """Draw PNAS S19, the fMRI processing comparisons in four NSD participants."""
    _write_plot(_fmri_plot, data_dir / "processing/fmri_processing.json", output_pdf)


def render_s20(data_dir: Path, output_pdf: Path, assets_dir: Path | None = None) -> None:
    """Draw PNAS S20, the EEG processing comparisons in ten THINGS-EEG2 participants."""
    _write_plot(_eeg_plot, data_dir / "processing/eeg_processing.json", output_pdf)
