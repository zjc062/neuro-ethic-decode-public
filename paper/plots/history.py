"""Draw the original word-history and instruction panels in their PNAS positions."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK, TEAL, NAVY, GRAY = "#213442", "#147d83", "#315f80", "#87949d"
GRID, MISMATCH = "#dfe6e9", "#f7e8df"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.7,
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
}
HISTORIES = {
    "oracle_CN": "Ground-truth history",
    "shared_CN": "Shared decoded history",
    "selected_CN": "Model-generated history",
}


@dataclass
class Panel:
    """Place manuscript elements in millimetres from a panel's top-left origin."""

    fig: plt.Figure
    left: float
    top: float

    def point(self, x, y):
        width, height = self.fig.get_size_inches() * 25.4
        return (self.left + x) / width, 1 - (self.top + y) / height

    def axis(self, x, y, width, height):
        left, bottom = self.point(x, y + height)
        page_width, page_height = self.fig.get_size_inches() * 25.4
        return self.fig.add_axes([left, bottom, width / page_width, height / page_height])

    def text(self, x, y, label, **kwargs):
        return self.fig.text(
            *self.point(x, y), label, va=kwargs.pop("va", "top"), **kwargs
        )

    def title(self, letter, label, x=0, y=0):
        self.text(x, y, letter, fontsize=9, weight="bold")
        self.text(x + 5, y + 0.15, label, fontsize=9)


def _offsets(count, width):
    """Use the manuscript's deterministic jitter on the categorical axis."""
    return width * (2 * ((np.arange(count) * 0.618033988749895) % 1) - 1)


def _grid(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=0.55)
    ax.tick_params(length=3, color=GRAY, pad=3)


def _example_table(panel, example):
    panel.title("A", "Word prediction from EEG under three word histories")
    ax = panel.axis(0, 6, 165, 24)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    words = example["words"]
    keys = ["target", *HISTORIES]
    sizes = [
        max(len(words[key][i]) for key in keys) + 1.8 for i in range(len(words["target"]))
    ]
    edges = 0.29 + 0.71 * np.r_[0, np.cumsum(sizes)] / sum(sizes)
    for i, (key, label) in enumerate(zip(keys, ["Presented words", *HISTORIES.values()])):
        y = 0.88 - 0.25 * i
        weight = "normal" if i else "bold"
        ax.text(0, y, label, va="center", color=INK, weight=weight)
        for col, word in enumerate(words[key]):
            left, right = edges[col : col + 2]
            if word != words["target"][col]:
                ax.add_patch(
                    Rectangle(
                        (left + 0.001, y - 0.102),
                        right - left - 0.002,
                        0.204,
                        fc=MISMATCH,
                        ec="none",
                    )
                )
            ax.text((left + right) / 2, y, word, ha="center", va="center", weight=weight)
    col = example["word_position"] - 1
    left, right = edges[col : col + 2]
    ax.add_patch(
        Rectangle(
            (left - 0.002, 0.025), right - left + 0.004, 0.96, fill=False, ec=GRAY, lw=0.7
        )
    )


def _paired_accuracy(panel, participants, summary):
    panel.title("C", "Accuracy with each word history")
    ax = panel.axis(11, 10, 57, 40)
    cohort = participants[participants["cohort"] == "C02"]
    offsets = _offsets(len(cohort), 0.17)
    fields = ["ground_truth_accuracy", "model_generated_accuracy"]
    for offset, left, right in zip(offsets, cohort[fields[0]], cohort[fields[1]]):
        ax.plot(
            [offset, 1 + offset],
            [100 * left, 100 * right],
            color=GRAY,
            alpha=0.13,
            lw=0.4,
            zorder=1,
        )
    for i, (field, color) in enumerate(zip(fields, [NAVY, TEAL])):
        mean = 100 * summary["mean_accuracy"][field]
        ax.scatter(
            i + offsets,
            100 * cohort[field],
            s=6.5,
            alpha=0.58,
            c=color,
            ec="none",
            zorder=3,
        )
        ax.plot([i - 0.23, i + 0.23], [mean, mean], color=INK, lw=1.3, zorder=4)
        ax.text(i, mean + 4.1, f"{mean:.2f}%", ha="center", fontsize=8, color=INK)
    ax.axhline(summary["chance_percent"], color=GRAY, ls=(0, (1, 2)), lw=0.7)
    ax.set(
        xlim=(-0.38, 1.38),
        ylim=(-1, 40),
        ylabel="Word accuracy (%)",
        yticks=[0, 10, 20, 30, 40],
    )
    ax.set_xticks([0, 1], ["Ground-truth\nhistory", "Model-generated\nhistory"])
    _grid(ax, "y")
    panel.text(68, 5, f"{len(cohort)} participants", ha="right", color=GRAY)


def _gain(ax, row, participants, field, index, *, width, size, color, offset, align):
    cohort = participants[participants["cohort"] == row["cohort"]]
    vals = 100 * cohort[field]
    mean = 100 * row["mean_gain"]
    ax.scatter(
        vals, index + _offsets(len(vals), width), s=size, alpha=0.45, c=color, ec="none"
    )
    ax.scatter(mean, index, s=22, marker="D", c=INK, zorder=4)
    ax.annotate(
        f"{mean:+.3f}",
        (mean, index),
        xytext=offset,
        textcoords="offset points",
        fontsize=7.5,
        va="bottom",
        ha=align,
        bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9),
    )


def _fixed_history(panel, participants, summary):
    panel.title("B", "Gain from adding the current EEG")
    ax = panel.axis(24, 8, 38, 36)
    for index, (row, field, name) in enumerate(
        zip(
            summary["fixed_history"],
            ["ground_truth_gain", "shared_gain", "shared_gain"],
            ["Ground-truth", "Shared decoded", "Shared decoded\nSecond lab"],
        )
    ):
        _gain(
            ax,
            row,
            participants,
            field,
            index,
            width=0.17,
            size=5.2,
            color=TEAL,
            offset=(5, 6),
            align="left",
        )
        sep = " " if index == 2 else "\n"
        ax.text(
            -0.06,
            index,
            f"{name}{sep}({row['n']})",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7,
        )
    ax.axvline(0, color=GRAY, lw=0.7)
    ax.set(
        xlim=(-4, 8),
        ylim=(2.55, -0.6),
        xticks=[-4, 0, 4, 8],
        yticks=[],
        xlabel="Accuracy change\n(percentage points)",
    )
    _grid(ax)


def _transfers(panel, path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    panel.text(
        0,
        0,
        "Intracortical word decoding: trained under the same or the other instruction",
        fontsize=9,
    )
    cmap = LinearSegmentedColormap.from_list(
        "instruction_accuracy",
        [(0, "#f2f5f7"), (0.4, "#a6c9cd"), (0.75, TEAL), (1, "#08484d")],
    )
    for i, participant in enumerate(dict.fromkeys(row["participant"] for row in rows)):
        selected = [r for r in rows if r["participant"] == participant]
        tests = list(dict.fromkeys(r["test_instruction"] for r in selected))
        scores = {
            (r["training_relation"], r["test_instruction"]): float(
                r["balanced_accuracy_percent"]
            )
            for r in selected
        }
        matrix = np.array(
            [[scores[relation, test] for test in tests] for relation in ("Same", "Other")]
        )
        x = 18 + 36 * i
        panel.title("DEFG"[i], participant, x - 3, 6)
        ax = panel.axis(x, 11, 28, 24)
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
                fontsize=7.5,
            )
        ax.set_xticks(
            [0, 1], [s.replace("imaginedlistening", "imagined\nlistening") for s in tests]
        )
        ax.set_yticks([0, 1], ["Same", "Other"] if i == 0 else ["", ""])
        ax.tick_params(length=0, labelsize=7, pad=3)
        ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
        ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", lw=0.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i == 0:
            ax.set_ylabel("Training instruction", fontsize=7, labelpad=4)
    bar = panel.fig.colorbar(image, cax=panel.axis(159, 11, 1.6, 24), ticks=[0, 50, 100])
    bar.ax.tick_params(labelsize=7, length=2, pad=2)
    bar.outline.set_visible(False)
    panel.text(
        171,
        23,
        "Balanced accuracy (%)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7,
    )


def _prefix_example(panel, example):
    position = example["word_position"]
    target = example["words"]["target"][position - 1]
    panel.text(-4.232, -0.25, "A", fontsize=9, weight="bold")
    panel.text(0, 0, f'At word {position}, the target is "{target}"', fontsize=8)
    panel.text(0, 5, "Supplied earlier words", color=GRAY)
    panel.text(75, 5, "Prediction", color=GRAY, ha="center")
    for i, (key, label, color) in enumerate(
        zip(
            HISTORIES,
            ["Ground-truth history", "Shared decoded history", "Own generated history"],
            [NAVY, "#647888", TEAL],
        )
    ):
        y = 11 + 13 * i
        panel.text(0, y, label, color=color)
        panel.text(0, y + 5, example["prefixes"][key])
        for coords in [
            [(62, y + 6.7), (68, y + 6.7)],
            [(67, y + 5.8), (68, y + 6.7), (67, y + 7.6)],
        ]:
            positions = [panel.point(*point) for point in coords]
            panel.fig.add_artist(
                Line2D(
                    *zip(*positions), transform=panel.fig.transFigure, color=GRAY, lw=0.7
                )
            )
        panel.text(
            75,
            y + 5,
            example["words"][key][position - 1],
            ha="center",
            color=INK,
            bbox=dict(fc=MISMATCH, ec="none", pad=2.3),
        )


def _own_history(panel, participants, summary):
    panel.title("B", "Each system generates history")
    ax = panel.axis(19, 8, 28, 36)
    rows = summary["own_history"]
    for i, row in enumerate(rows):
        _gain(
            ax,
            row,
            participants,
            "model_generated_gain",
            i,
            width=0.14,
            size=5.4,
            color=NAVY,
            offset=(0, 8),
            align="center",
        )
    ax.axvline(0, color=GRAY, lw=0.7)
    ax.set(
        xlim=(-4, 4),
        ylim=(1.5, -0.6),
        xticks=[-4, 0, 4],
        yticks=[0, 1],
        yticklabels=[
            f"{label}\n({row['n']})" for row, label in zip(rows, ["Original", "New lab"])
        ],
        xlabel="Accuracy change\n(percentage points)",
    )
    _grid(ax)
    ax.tick_params(axis="y", length=0, labelsize=7)
    panel.text(0, 4, "EEG + language minus language only", fontsize=7, color=GRAY)


def _log_loss(panel, loss, folder):
    panel.title("C", "Word prediction log loss")
    ax = panel.axis(6, 8, 29, 29)
    low, high = loss["axis_range_nats"]
    cmap = LinearSegmentedColormap.from_list(
        "word_counts", ["#e9f0f4", "#8ab8c5", NAVY, "#172f46"]
    )
    with np.load(folder / "word_losses.npz", allow_pickle=False) as pairs:
        bins = ax.hexbin(
            pairs["self_C__log_loss"],
            pairs["selected_CN__log_loss"],
            gridsize=loss["gridsize"],
            bins="log",
            mincnt=1,
            cmap=cmap,
            extent=(low, high, low, high),
            linewidths=0,
        )
    ax.plot([low, high], [low, high], color=GRAY, ls="--", lw=0.7)
    ax.set(
        xlim=(low, high),
        ylim=(low, high),
        xticks=[0, 15, 30],
        yticks=[0, 15, 30],
        xlabel="Language only",
        ylabel="EEG + language",
    )
    ax.tick_params(length=2, pad=2)
    cb = panel.fig.colorbar(bins, cax=panel.axis(38, 8, 1.4, 29), ticks=[1, 100, 1000])
    cb.ax.tick_params(labelsize=6.5, pad=2, length=2)
    cb.outline.set_visible(False)
    panel.text(6, 4, "Log loss (nats)", fontsize=7, color=GRAY)
    panel.text(39, 4, "Words", ha="center", fontsize=7, color=GRAY)
    panel.text(24, 51, "Lower is better", ha="center", fontsize=7, color=GRAY)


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
    """Place the original panels at their assembled PNAS positions, in millimetres."""
    folder, example, summary, participants = _inputs(data_dir)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(180 / 25.4, 136.533834 / 25.4))
        _example_table(Panel(fig, 0.529167, 1.094234), example)
        _fixed_history(Panel(fig, 0.529167, 33.881515), participants, summary)
        _paired_accuracy(Panel(fig, 111.473630, 33.881520), participants, summary)
        _transfers(Panel(fig, 0.529167, 94.752212), folder / "instruction_transfer.csv")
        fig.savefig(output_pdf)
        plt.close(fig)


def render_s03(data_dir, output_pdf, assets_dir=None):
    """Lay out the supplied prefixes, accuracy gains and 66,060 paired word losses."""
    folder, example, summary, participants = _inputs(data_dir)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(180 / 25.4, 113.907022 / 25.4))
        _prefix_example(Panel(fig, 4.762500, 1.031447), example)
        _own_history(Panel(fig, 131.081871, 1.094226), participants, summary)
        _log_loss(Panel(fig, 2.825000, 60.056508), summary["loss"], folder)
        fig.savefig(output_pdf)
        plt.close(fig)
