"""Plot PNAS S15 (CBraMod initialization) and S16 (observation windows and timing)."""

import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

INK, GRAY, PALE = "#233744", "#677985", "#a6b6bf"
TEAL, PURPLE, ORANGE, BLUE = "#087e8b", "#8050a1", "#c56530", "#4163a3"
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


def canvas(height):
    return Figure(figsize=(170 / 25.4, height / 25.4), dpi=200)


def axmm(fig, x, y, w, h):
    width, height = fig.get_size_inches() * 25.4
    return fig.add_axes([x / width, y / height, w / width, h / height])


def textmm(fig, x, y, text, **kwargs):
    width, height = fig.get_size_inches() * 25.4
    return fig.text(x / width, y / height, text, **kwargs)


def grid(ax, direction="y"):
    ax.grid(axis=direction, color="#e5eaed", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, pad=3)


def paired(ax, panel, labels, color=TEAL, fmt=".2f"):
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
    grid(ax)


@rc_context(rc=STYLE)
def render_s15(data_dir, output_pdf, assets_dir=None):
    """Plot accuracy for matched pretrained and random fits in ten participants."""
    path = Path(data_dir) / "pretraining_timing" / "cbramod_initialization.json"
    block = json.loads(path.read_text())
    fig = canvas(90)
    ax = axmm(fig, 16, 17, 149, 60)
    ax.set_title(
        f"Image retrieval from {block['candidate_count']} candidates",
        loc="left",
        weight="bold",
        pad=8,
    )
    for repeats, start in [(1, 0), (4, 3)]:
        random = next(
            x
            for x in block["conditions"]
            if x["id"] == "random" and x["repeats"] == repeats
        )
        pretrained = next(
            x
            for x in block["conditions"]
            if x["id"] == "pretrained" and x["repeats"] == repeats
        )
        if random["participant_ids"] != pretrained["participant_ids"]:
            raise ValueError("CBraMod conditions must have matching participant IDs")
        for i, (left, right) in enumerate(
            zip(
                random["participant_values"],
                pretrained["participant_values"],
                strict=True,
            )
        ):
            xs = (
                np.array([start, start + 1])
                + (i - (len(random["participant_ids"]) - 1) / 2) * 0.015
            )
            ax.plot(xs, [100 * left, 100 * right], color=PALE, lw=0.85)
            ax.scatter(
                xs,
                [100 * left, 100 * right],
                c=[GRAY, BLUE],
                s=15,
                edgecolors="white",
                linewidths=0.3,
                zorder=3,
            )
        for j, row in enumerate([random, pretrained]):
            value = row["mean"] * 100
            ax.plot(
                [start + j - 0.17, start + j + 0.17], [value, value], color=INK, lw=1.8
            )
            ax.annotate(
                f"{value:.2f}",
                (start + j, value),
                xytext=(-18 if j == 0 else 18, 0),
                textcoords="offset points",
                ha="right" if j == 0 else "left",
                va="center",
                fontsize=8,
            )
    ax.axhline(100 * block["chance"], color=GRAY, ls=(0, (2, 3)), lw=0.8)
    ax.text(2.22, 0.85, f"Chance {block['chance']:.1%}", color=GRAY, fontsize=8)
    ax.set(ylim=(0, 16), xlim=(-0.5, 4.5), ylabel="Top-1 accuracy (%)")
    ax.set_xticks([0.5, 3.5], ["Single trial", "Four-trial average"])
    ax.set_yticks(range(0, 17, 2))
    grid(ax)
    handles = [
        Line2D(
            [], [], ls="none", marker="o", color=GRAY, ms=4, label="Random initialization"
        ),
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            color=BLUE,
            ms=4,
            label="Pretrained initialization",
        ),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left", ncol=2, fontsize=8)
    textmm(
        fig,
        16,
        3,
        "10 paired participants; 800 single-trial or 200 four-trial-average predictions per participant",
        fontsize=8,
    )
    fig.savefig(output_pdf, format="pdf")


@rc_context(rc=STYLE)
def render_s16(data_dir, output_pdf, assets_dir=None):
    """Plot the recorded intracortical, fMRI and MEG timing comparisons."""
    path = Path(data_dir) / "pretraining_timing" / "observation_and_timing.json"
    data = json.loads(path.read_text())
    fig = canvas(178)
    textmm(
        fig,
        3,
        173,
        f"Intracortical: {len(data['intracortical_participants'])} participants, "
        f"{data['intracortical_trials']:,} cued trials",
        fontsize=9,
        weight="bold",
    )
    for x, field, title, chance in [
        (17, "word_accuracy_percent", "A  Word identity (7 words)", 100 / 7),
        (102, "behavior_accuracy_percent", "B  Instruction condition", 50),
    ]:
        ax = axmm(fig, x, 131, 62, 31)
        paired(ax, data[field], [str(ms) for ms in data["prefix_ms"]])
        ax.set_title(title, loc="left", weight="bold", pad=7)
        ax.set(
            ylim=(0, 110), ylabel="Accuracy (%)", xlabel="Signal after supplied cue (ms)"
        )
        ax.set_yticks([0, 50, 100])
        ax.axhline(chance, color=GRAY, ls=":", lw=0.8)
    textmm(
        fig,
        17,
        117,
        "Observation windows; filtering may use later samples. These are not response times.",
        fontsize=8,
    )
    textmm(
        fig,
        3,
        109,
        f"fMRI: {len(data['fmri_participants'])} participants, 60-second blocks (secondary analysis)",
        fontsize=9,
        weight="bold",
    )
    for x, field, title, ylabel, limits, ticks, fmt in [
        (
            17,
            "bert_recall_gain",
            "C  Text-similarity gain",
            "BERTScore recall gain",
            (-0.0007, 0.0049),
            [0, 0.002, 0.004],
            "+.4f",
        ),
        (
            102,
            "wer_reduction_percentage_points",
            "D  Word-error reduction",
            "Reduction\n(percentage points)",
            (-2.0, 1.6),
            [-2, -1, 0, 1],
            "+.2f",
        ),
    ]:
        ax = axmm(fig, x, 76, 62, 23)
        paired(
            ax,
            data[field],
            [
                {
                    "aligned": "Matched",
                    "shifted": "Time-shifted",
                    "prior": "Language-\nmodel only",
                }[arm]
                for arm in data["timing_comparisons"]
            ],
            PURPLE,
            fmt,
        )
        ax.set_title(title, loc="left", weight="bold", pad=7)
        ax.set(ylim=limits, ylabel=ylabel)
        ax.set_yticks(ticks)
        ax.axhline(0, color=GRAY, lw=0.7, ls="--")
    textmm(
        fig,
        17,
        61,
        "fMRI-derived minus training-rate timing; grey lines: participants; diamonds: saved means",
        fontsize=8,
    )
    textmm(
        fig,
        3,
        56,
        f"MEG: one record, {data['meg_press_detections']['neural_plus_timing']['groups']} "
        "validation periods; not real-time decoding",
        fontsize=9,
        weight="bold",
    )
    ae = axmm(fig, 49, 12, 46, 34)
    af = axmm(fig, 120, 12, 44, 34)
    textmm(fig, 3, 49.5, "E  Key errors", fontsize=9, weight="bold")
    af.set_title("F  Detected key presses", loc="left", weight="bold", pad=7)
    conditions = [
        "observed_onset",
        "neural_plus_timing_oracle_count",
        "neural_plus_timing_threshold_count",
        "timing_only_oracle_count",
        "timing_only_threshold_count",
    ]
    errors = data["meg_press_errors"]
    vals = [
        100 * errors[condition]["raw_press_token_edit_rate"] for condition in conditions
    ]
    ae.barh(
        range(5), vals, height=0.56, color=[GRAY, TEAL, TEAL, PURPLE, PURPLE], alpha=0.85
    )
    for i, value in enumerate(vals):
        ae.text(value + 7, i, f"{value:.1f}", va="center", fontsize=8)
    ae.set_yticks(
        range(5),
        [
            "Press times known",
            "Neural + timing,\ncount known",
            "Neural + timing,\ncount inferred",
            "Timing only,\ncount known",
            "Timing only,\ncount inferred",
        ],
    )
    ae.set_ylim(4.6, -0.6)
    ae.set_xlim(0, 470)
    ae.set_xticks([0, 200, 400])
    ae.axvline(100, color=GRAY, ls="--", lw=0.7)
    ae.set_xlabel(
        f"Key errors / {errors['observed_onset']['observed_presses']} presses (%)",
        fontsize=8,
    )
    grid(ae, "x")
    events = data["meg_press_detections"]
    for offset, color, key, label in [
        (-0.17, TEAL, "true_positives", "Matched"),
        (0.17, ORANGE, "false_positives", "False"),
    ]:
        values = [events[k][key] for k in ("neural_plus_timing", "timing_only")]
        xs = np.arange(2) + offset
        af.bar(xs, values, width=0.3, color=color, label=label)
        for x, value in zip(xs, values):
            af.text(x, value + 8, str(value), ha="center", fontsize=8)
    af.set_xticks([0, 1], ["Neural +\ntiming", "Timing only"])
    af.set_ylim(0, 690)
    af.set_yticks([0, 300, 600])
    af.set_ylabel("Detections")
    af.legend(frameon=False, loc="upper left", fontsize=8, handlelength=1)
    grid(af)
    fig.savefig(output_pdf, format="pdf")
