"""Personal training data and calibration comparisons in manuscript Figures S17–S18."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK, GRAY, PALE = "#233744", "#677985", "#a6b6bf"
TEAL, PURPLE, ORANGE = "#087e8b", "#8050a1", "#c56530"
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


def _axes_mm(fig, x, y, w, h):
    width, height = fig.get_size_inches() * 25.4
    return fig.add_axes([x / width, y / height, w / width, h / height])


def _text_mm(fig, x, y, text, **kwargs):
    width, height = fig.get_size_inches() * 25.4
    return fig.text(x / width, y / height, text, **kwargs)


def _grid(ax, direction="y"):
    ax.grid(axis=direction, color="#e5eaed", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, pad=3)


def _paired(ax, panel, labels, color=TEAL, fmt=".2f"):
    rows = panel["participant_values"]
    means = panel["stored_means"]
    for i, values in enumerate(rows):
        offset = (i - (len(rows) - 1) / 2) * min(0.015, 0.16 / len(rows))
        ax.plot(
            np.arange(len(labels)) + offset,
            values,
            color=PALE,
            lw=0.65,
            marker="o",
            ms=2.6,
            alpha=0.85,
        )
    ax.plot(np.arange(len(labels)), means, marker="D", color=color, lw=1.1, ms=4)
    for x, value in enumerate(means):
        ax.annotate(
            format(value, fmt),
            (x, value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=color,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.25, len(labels) - 0.75)
    _grid(ax)


@plt.style.context(STYLE, after_reset=True)
def render_s17(data_dir, output_pdf, assets_dir=None):
    """Plot participant-level retrieval accuracy and cross-movie effects."""
    panels = json.loads(
        (Path(data_dir) / "calibration/personal_training.json").read_text()
    )
    fig = plt.figure(figsize=(170 / 25.4, 137 / 25.4), dpi=200)
    _text_mm(
        fig,
        3,
        132,
        "Image EEG: which training data are available?",
        fontsize=9,
        weight="bold",
    )
    aa = _axes_mm(fig, 17, 89, 62, 31)
    ab = _axes_mm(fig, 102, 89, 62, 31)
    _paired(aa, panels["A"], ["Image A,\ntwo trials", "Images A and B,\none trial each"])
    _paired(
        ab,
        panels["B"],
        ["2 people,\n2 trials", "4 people,\n1 trial", "4 people,\n2 trials"],
        PURPLE,
    )
    aa.set_title("A  Repeated or new images", loc="left", weight="bold", pad=7)
    ab.set_title("B  Other training participants", loc="left", weight="bold", pad=7)
    aa.set_ylim(-0.2, 7.3)
    aa.set_yticks([0, 2, 4, 6])
    ab.set_ylim(-0.08, 2.7)
    ab.set_yticks([0, 1, 2])
    for ax in (aa, ab):
        ax.set_ylabel("Top-1 accuracy (%)")
        ax.axhline(0.5, color=GRAY, ls=":", lw=0.8)
    arm_a = panels["A"]
    arm_b = panels["B"]
    aa.text(
        0.5,
        0.97,
        f"{len(arm_a['participant_ids'])} participants; {arm_a['pooled_denominator']:,} test predictions\n"
        f"{arm_a['pooled_correct_counts'][0]} correct in each arm",
        transform=aa.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    ab.text(
        0.5,
        0.97,
        f"{len(arm_b['participant_ids'])} held-out participants\n{arm_b['pooled_denominator']} test predictions",
        transform=ab.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    for x, count in enumerate(arm_b["pooled_correct_counts"]):
        ab.text(
            x,
            -0.38,
            f"{count} / {arm_b['pooled_denominator']}",
            transform=ab.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=8,
            color=PURPLE,
        )
    _text_mm(
        fig,
        17,
        73,
        "Four-trial averages; dotted line: chance 0.5%\nDiamonds: equal-participant means",
        fontsize=8,
        va="top",
    )
    _text_mm(fig, 102, 71, "Correct / all test predictions", fontsize=8, color=PURPLE)
    _text_mm(
        fig,
        3,
        60,
        "Depth electrodes: same-movie versus other-movie training",
        fontsize=9,
        weight="bold",
    )
    for x, letter, title in [
        (17, "C", "C  Part of speech"),
        (102, "D", "D  Speech detection"),
    ]:
        ax = _axes_mm(fig, x, 16, 62, 34)
        block = panels[letter]
        values = block["stored_effects_AUROC"]
        ax.barh(
            range(len(values)),
            values,
            height=0.56,
            color=[TEAL if v >= 0 else ORANGE for v in values],
            alpha=0.8,
        )
        for y, value in enumerate(values):
            ax.text(
                0.99,
                y,
                f"{value:+.3f}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            )
        mean = block["stored_equal_person_mean_AUROC"]
        ax.axvline(mean, color=INK, ls="--", lw=1.1)
        ax.axvline(0, color=GRAY, lw=0.6)
        ax.set_yticks(range(len(values)), [v[1:] for v in block["participants"]])
        ax.set_ylim(len(values) - 0.4, -0.6)
        ax.set_xlim(-0.075, 0.080)
        ax.set_xticks([-0.05, 0, 0.05])
        ax.set_title(title, loc="left", weight="bold", pad=7)
        ax.set_xlabel("Same movie minus other movie (AUROC)", fontsize=8)
        ax.set_ylabel("Participant")
        _grid(ax, "x")
        _text_mm(fig, x, 3, f"Dashed line: saved mean {mean:+.3f}", fontsize=8)
    fig.savefig(output_pdf, dpi=300)
    plt.close(fig)


@plt.style.context(STYLE, after_reset=True)
def render_s18(data_dir, output_pdf, assets_dir=None):
    """Plot paired ZuCo calibration and later-session THINGS-EEG2 results."""
    panels = json.loads(
        (Path(data_dir) / "calibration/calibration_refresh.json").read_text()
    )
    access = panels["A"]
    rows_a = access["participant_values"]
    mean_a = access["stored_means"]
    participants = len(access["participant_ids"])
    gallery_size = panels["gallery_size"]
    fig = plt.figure(figsize=(170 / 25.4, 158 / 25.4), dpi=200)
    aa = _axes_mm(fig, 15, 102, 65, 39)
    ab = _axes_mm(fig, 104, 102, 58, 39)
    _text_mm(
        fig,
        3,
        153,
        "ZuCo: earlier data from the same participant",
        weight="bold",
        fontsize=9,
    )
    _text_mm(
        fig,
        3,
        147.5,
        f"{participants} participants; {access['pooled_denominator']} test windows; {gallery_size} candidate sentences",
        fontsize=8,
    )
    aa.set_title("A  Adding labels", loc="left", weight="bold", pad=6)
    ab.set_title("B  Amount of earlier data", loc="left", weight="bold", pad=6)
    for i, values in enumerate(rows_a):
        offset = (i - (participants - 1) / 2) * 0.014
        aa.plot(
            np.arange(3) + offset,
            values,
            color=PALE,
            lw=0.6,
            alpha=0.75,
            marker="o",
            ms=2.5,
        )
    aa.plot(np.arange(3), mean_a, color=TEAL, marker="D", lw=1.1, ms=4.5)
    for x, value in enumerate(mean_a):
        aa.annotate(
            f"{value:.2f}",
            (x, value),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            color=TEAL,
            fontsize=8,
        )
    aa.set_xticks(
        range(3),
        ["No extra\ndata", "Earlier data,\nno labels", "Earlier data,\nwith labels"],
    )
    aa.set_xlim(-0.25, 2.25)
    aa.set_ylim(-0.65, 20.2)
    aa.set_yticks([0, 5, 10, 15, 20])
    aa.set_ylabel("Top-1 accuracy (%)")
    aa.text(
        0.5,
        0.96,
        f"Pooled: {access['pooled_correct_counts'][0]} / {access['pooled_denominator']} correct in every arm",
        transform=aa.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    for kind, color, marker, baseoffset in (
        ("unlabeled", TEAL, "o", -0.06),
        ("labeled", PURPLE, "s", 0.06),
    ):
        entry = panels["B_" + kind]
        for i, values in enumerate(entry["participant_values_percent"]):
            offset = baseoffset + (i - (participants - 1) / 2) * 0.006
            ab.plot(
                np.arange(2) + offset,
                values,
                color=color,
                lw=0.45,
                alpha=0.27,
                marker=marker,
                ms=2,
            )
        ab.plot(
            np.arange(2) + baseoffset,
            entry["stored_means_percent"],
            color=color,
            marker=marker,
            ms=4,
            lw=1.1,
            label="No labels" if kind == "unlabeled" else "With labels",
        )
    ab.set_xlim(-0.25, 1.25)
    ab.set_xticks([0, 1], ["First half", "Whole segment"])
    ab.set_ylim(-0.3, 9.0)
    ab.set_yticks([0, 2, 4, 6, 8])
    ab.set_ylabel("Top-1 accuracy (%)")
    ab.legend(frameon=False, fontsize=8, loc="upper left", handlelength=1.3)
    unlabeled = panels["B_unlabeled"]
    counts = unlabeled["pooled_correct_counts"]
    total = unlabeled["pooled_denominator"]
    means = unlabeled["stored_means_percent"]
    ab.text(
        0.5,
        0.48,
        f"Pooled: {counts[0]} / {total} to {counts[1]} / {total}\nMean: {means[0]:.2f}% to {means[1]:.2f}%\nWith or without labels",
        transform=ab.transAxes,
        ha="center",
        va="center",
        fontsize=8,
    )
    for ax in (aa, ab):
        ax.grid(axis="y", color="#e5eaed", lw=0.5)
        ax.set_axisbelow(True)
        ax.axhline(100 / gallery_size, color=GRAY, ls=":", lw=0.8, zorder=1)
        ax.tick_params(length=3, pad=3)
    _text_mm(
        fig,
        15,
        88.2,
        f"Points/lines: participants; bold markers: equal-participant means. Dotted line: chance (1/{gallery_size}).",
        fontsize=8,
    )

    _text_mm(
        fig, 3, 79.2, "THINGS-EEG2: later-session predictions", weight="bold", fontsize=9
    )
    _text_mm(
        fig,
        3,
        74,
        f"{len(panels['C']['participant_ids'])} participants; {sum(panels['C']['participant_denominators'])} trials evaluated with the target present and absent",
        fontsize=8,
    )
    ac = _axes_mm(fig, 57, 17, 40, 46)
    ad = _axes_mm(fig, 119, 17, 39, 46)
    positions = np.array([0, 1, 2, 3.65, 4.65])
    labels = [
        "No update (reference)",
        "Normalization only",
        "Normalization + new cutoff",
        "Old-data update",
        "New-data update",
    ]
    for ax, letter, color, limit, ticks, title, xlabel in (
        (
            ac,
            "C",
            TEAL,
            1.22,
            [0, 0.5, 1],
            "C  Target present",
            "Correct and retained (%)",
        ),
        (
            ad,
            "D",
            ORANGE,
            14.0,
            [0, 5, 10],
            "D  Target absent",
            "Retained, all incorrect (%)",
        ),
    ):
        ax.set_title(title, loc="left", weight="bold", pad=9)
        rows = panels[letter]["participant_values"]
        means = panels[letter]["stored_means"]
        ax.set_ylim(5.2, -0.6)
        ax.set_xlim(-limit * 0.035, limit)
        ax.set_xticks(ticks)
        ax.set_yticks(positions, [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#e5eaed", lw=0.5)
        for y in positions:
            ax.axhline(y, color="#f0f2f4", lw=0.6, zorder=0)
        for i, (values, marker) in enumerate(zip(rows, ("o", "s", "^"))):
            ax.scatter(
                values,
                positions + (i - 1) * 0.13,
                marker=marker,
                s=13,
                color=GRAY,
                alpha=0.75,
                linewidths=0,
                zorder=3,
            )
        ax.scatter(
            means,
            positions,
            marker="D",
            s=25,
            color=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=4,
        )
        for y, value in zip(positions, means):
            ax.text(
                1.04,
                y,
                f"{value:.2f}",
                transform=ax.get_yaxis_transform(),
                color=color,
                ha="left",
                va="center",
                fontsize=8.5,
            )
        ax.text(
            1.04,
            -0.58,
            "Mean",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=8,
        )
        ax.set_xlabel(xlabel, labelpad=4)
        ax.tick_params(axis="x", length=3, pad=3)
    for y, label in zip(positions, labels):
        ac.text(
            -0.12,
            y,
            label,
            transform=ac.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
        )
    ac.text(
        -0.12,
        2.82,
        "Alternative updates after\nnormalization + cutoff:",
        transform=ac.get_yaxis_transform(),
        ha="right",
        va="center",
        fontsize=8,
        weight="bold",
    )
    # Both update rows belong to the same comparison branch. No line links
    # conditions or connects old-data updating to new-data updating.
    ac.plot(
        [-0.085, -0.065, -0.065, -0.085],
        [3.4, 3.4, 4.9, 4.9],
        transform=ac.get_yaxis_transform(),
        color=GRAY,
        lw=0.7,
        clip_on=False,
    )
    handles = [
        Line2D([], [], ls="none", marker=m, color=GRAY, ms=3.5, label=f"Participant {i}")
        for i, m in enumerate(("o", "s", "^"), 1)
    ]
    handles.append(
        Line2D(
            [], [], ls="none", marker="D", color=INK, ms=4, label="Equal-participant mean"
        )
    )
    fig.legend(
        handles=handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncol=4,
        fontsize=8,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    fig.savefig(output_pdf, dpi=300)
    plt.close(fig)
