"""Replot the paper's S13 retention counts and S14 risk–coverage curves."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK, GRAY = "#233744", "#677985"
TEAL, ORANGE, BLUE = "#087e8b", "#c56530", "#4163a3"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#aeb9c0",
    "axes.linewidth": 0.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


def _retention(data_dir):
    return np.genfromtxt(
        Path(data_dir) / "selection" / "retention.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )


def _axes(fig, x, y, width, height):
    """Place axes using millimetres on the 170 × 105 mm publication page."""
    return fig.add_axes([x / 170, y / 105, width / 170, height / 105])


def _text(fig, x, y, text, **kwargs):
    return fig.text(x / 170, y / 105, text, **kwargs)


def _grid(ax, direction="y"):
    ax.grid(axis=direction, color="#e5eaed", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, pad=3)


@mpl.rc_context(STYLE)
def render_s13(data_dir, output_pdf, assets_dir=None):
    """Show the accepted and correct counts at the preset calibration cutoff."""
    records = _retention(data_dir)
    rows = records[records["calibration_quantile"] == 0.95]
    fig = plt.figure(figsize=(170 / 25.4, 105 / 25.4), dpi=200)
    ax = _axes(fig, 39, 17, 59, 65)
    positions = [0, 1, 2.3, 3.3]
    labels = [
        "Single trial\nRandom",
        "Single trial\nPretrained",
        "Four-trial average\nRandom",
        "Four-trial average\nPretrained",
    ]
    conditions = [(1, "random"), (1, "pretrained"), (4, "random"), (4, "pretrained")]
    for y, (repeats, arm) in zip(positions, conditions):
        (row,) = rows[(rows["repeats"] == repeats) & (rows["arm"] == arm)]
        correct = 100 * row["present_correct_accepted_n"] / row["n_present"]
        wrong = 100 * row["present_wrong_accepted_n"] / row["n_present"]
        absent = 100 * row["absent_accepted_n"] / row["n_absent"]
        ax.barh(y - 0.16, correct, height=0.27, color=TEAL)
        ax.barh(y - 0.16, wrong, left=correct, height=0.27, color=ORANGE)
        ax.barh(y + 0.16, absent, height=0.27, fc="white", ec=INK, lw=0.8)
        for yy, correct_count, retained, denominator in [
            (
                y - 0.16,
                row["present_correct_accepted_n"],
                row["present_accepted_n"],
                row["n_present"],
            ),
            (y + 0.16, 0, row["absent_accepted_n"], row["n_absent"]),
        ]:
            ax.text(
                1.30,
                yy,
                f"{correct_count:,}",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                fontsize=8.5,
            )
            ax.text(
                1.87,
                yy,
                f"{retained:,} / {denominator:,}",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                fontsize=8.5,
            )
    ax.set_yticks(positions, labels)
    ax.set_ylim(3.85, -0.55)
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    _grid(ax, "x")
    ax.set_xlabel("Retained (% of all test trials)")
    ax.text(
        1.30,
        -0.63,
        "Correct",
        transform=ax.get_yaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8,
    )
    ax.text(
        1.87,
        -0.63,
        "Retained / all trials",
        transform=ax.get_yaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8,
    )
    handles = [
        Patch(fc=TEAL, label="Target present: correct"),
        Patch(fc=ORANGE, label="Target present: incorrect"),
        Patch(fc="white", ec=INK, label="Target absent: all incorrect"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.99),
        ncol=2,
        fontsize=8,
        columnspacing=1.5,
        handlelength=1.0,
    )
    _text(
        fig,
        39,
        3,
        "10 participants; 199 candidates; preset cutoff from calibration data",
        fontsize=8,
    )
    fig.savefig(output_pdf, dpi=300)
    plt.close(fig)


@mpl.rc_context(STYLE)
def render_s14(data_dir, output_pdf, assets_dir=None):
    """Plot mean participant coverage against pooled error among retained trials."""
    points = _retention(data_dir)
    fig = plt.figure(figsize=(170 / 25.4, 105 / 25.4), dpi=200)
    for i, repeats in enumerate((1, 4)):
        ax = _axes(fig, 16 + i * 84, 43, 65, 49)
        ax.set_title(
            ("A  Single trial" if repeats == 1 else "B  Four-trial average"),
            loc="left",
            weight="bold",
            pad=7,
        )
        strict = []
        preset_labels = []
        for arm, color, ls in [("random", GRAY, "--"), ("pretrained", BLUE, "-")]:
            rows = points[(points["repeats"] == repeats) & (points["arm"] == arm)]
            rows.sort(order="calibration_quantile")
            xs = rows["mean_present_coverage"] * 100
            ys = rows["pooled_present_error_given_acceptance"] * 100
            ax.plot(xs, ys, marker="o", ms=2.7, color=color, ls=ls, lw=1.1)
            (preset,) = rows[rows["calibration_quantile"] == 0.95]
            (endpoint,) = rows[rows["calibration_quantile"] == 1]
            ax.scatter(
                preset["mean_present_coverage"] * 100,
                preset["pooled_present_error_given_acceptance"] * 100,
                marker="D",
                color=color,
                s=28,
                ec="white",
                lw=0.4,
                zorder=4,
            )
            preset_labels.append(
                (
                    arm.title(),
                    preset["present_correct_accepted_n"],
                    preset["present_accepted_n"],
                    color,
                )
            )
            strict.append(endpoint["present_accepted_n"])
        ax.set(
            xlim=(-1.2, 101.2),
            ylim=(70, 100),
            xlabel="Target-present predictions retained (%)",
        )
        ax.set_yticks([70, 80, 90, 100])
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        if i == 0:
            ax.set_ylabel("Incorrect among retained (%)")
        _grid(ax)
        ax.text(
            0.15,
            0.23,
            "Preset cutoff: correct / retained",
            transform=ax.transAxes,
            fontsize=8,
        )
        for j, (arm, correct, retained, color) in enumerate(preset_labels):
            ax.text(
                0.15,
                0.15 - j * 0.085,
                f"{arm}: {correct} / {retained}",
                transform=ax.transAxes,
                color=color,
                fontsize=8,
            )
        _text(fig, 16 + i * 84, 28, "Stricter cutoff toward left", fontsize=8)
        _text(
            fig,
            16 + i * 84,
            22,
            f"Strictest: {strict[0]} random; {strict[1]} pretrained retained",
            fontsize=8,
        )
        _text(
            fig,
            16 + i * 84,
            16,
            f"Of {int(preset['n_present']):,} target-present trials per model",
            fontsize=8,
        )
    handles = [
        Line2D(
            [], [], color=GRAY, ls="--", marker="o", ms=3, label="Random initialization"
        ),
        Line2D([], [], color=BLUE, marker="o", ms=3, label="Pretrained initialization"),
        Line2D(
            [],
            [],
            color=INK,
            marker="D",
            ls="none",
            ms=4,
            label="Preset: 95th percentile",
        ),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.012),
        fontsize=8,
        handlelength=1.3,
        columnspacing=1.2,
    )
    fig.savefig(output_pdf, dpi=300)
    plt.close(fig)
