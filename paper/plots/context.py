"""Draw the word-history and recording-increment comparisons in Figures S6 and S7."""

import json

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from .supplement_style import (
    BLUE,
    GRAY,
    INK,
    ORANGE,
    PURPLE,
    TEAL,
    ax,
    cloud,
    figure,
    grid,
    paired,
    save_pdf,
    text,
    title,
)


def render_s06(data_dir, output_pdf, assets_dir=None):
    """Draw the history comparisons using participant differences and paired losses."""
    effects = json.loads((data_dir / "context/history_effects.json").read_text())
    example = json.loads((data_dir / "history/example.json").read_text())
    with np.load(data_dir / "history/word_losses.npz", allow_pickle=False) as losses:
        language = losses["self_C__log_loss"]
        neural = losses["selected_CN__log_loss"]

    f = figure(174)
    title(f, 4, 166, "A  Current EEG added; earlier word history held fixed")
    a = ax(f, 49, 126, 102, 33)
    for i, record in enumerate(r for r in effects if r["panel"] == "A"):
        cloud(
            a, np.array(record["participant_differences"]) * 100, i, 100 * record["mean"]
        )
        a.text(
            1.035,
            i,
            f"{100 * record['mean']:+.2f}",
            transform=a.get_yaxis_transform(),
            ha="left",
            va="center",
            color=TEAL,
        )
    a.set_yticks(
        range(3), ["Ground-truth history", "No word history", "Shared decoded history"]
    )
    a.set(
        ylim=(2.5, -0.5), xlim=(-3, 8), xlabel="Top-1 accuracy change (percentage points)"
    )
    a.axvline(0, c=GRAY, lw=0.7, ls="--")
    grid(a, "x")

    title(f, 4, 108, "B  Each system generates its own history")
    a = ax(f, 49, 77, 44, 27)
    for i, record in enumerate(r for r in effects if r["panel"] == "B"):
        mean = 100 * record["mean"]
        cloud(a, np.array(record["participant_differences"]) * 100, i, mean, PURPLE)
        a.annotate(
            f"{mean:+.2f}",
            (mean, i),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            c=PURPLE,
        )
    a.set_yticks([0, 1], ["Original cohort (222)", "New laboratory (38)"])
    a.set(
        ylim=(1.5, -0.5),
        xlim=(-4, 4),
        xlabel="EEG + language minus language only\n(percentage points)",
    )
    a.axvline(0, c=GRAY, lw=0.7, ls="--")
    grid(a, "x")

    title(f, 111, 113, "C  Word-level log loss")
    a = ax(f, 120, 76, 37, 37)
    limit = float(np.ceil(max(language.max(), neural.max())))
    cmap = LinearSegmentedColormap.from_list("word_count", ["#eef4f7", TEAL, INK])
    bins = a.hexbin(
        language,
        neural,
        gridsize=30,
        bins="log",
        mincnt=1,
        cmap=cmap,
        extent=(0, limit, 0, limit),
        linewidths=0,
        rasterized=True,
    )
    a.plot([0, limit], [0, limit], c=GRAY, lw=0.7, ls="--")
    a.set(
        xlim=(0, limit),
        ylim=(0, limit),
        xlabel="Language only (nats)",
        ylabel="EEG + language (nats)",
        aspect="equal",
    )
    a.set_xticks([0, 15, 30])
    a.set_yticks([0, 15, 30])
    bar = f.colorbar(bins, cax=ax(f, 160, 76, 2, 37))
    bar.set_ticks([1, 100, 1000])
    bar.ax.tick_params(labelsize=8, pad=2, length=2)
    text(f, 164, 114, "Words", fontsize=8, color=GRAY, ha="center")

    title(f, 4, 55, "D  The same sentence under three word histories")
    text(
        f,
        4,
        49,
        "Shading: prediction differs from the presented word",
        fontsize=8,
        color=GRAY,
    )
    a = ax(f, 4, 3, 162, 41)
    a.axis("off")
    words = example["words"]
    edges = np.linspace(0.29, 1, len(words["target"]) + 1)
    for i, (key, label) in enumerate(
        [
            ("target", "Presented words"),
            ("oracle_CN", "Ground-truth history"),
            ("shared_CN", "Shared decoded history"),
            ("selected_CN", "Own generated history"),
        ]
    ):
        y = 0.87 - i * 0.24
        a.text(0, y, label, va="center", fontsize=8)
        for j, word in enumerate(words[key]):
            if word != words["target"][j]:
                a.add_patch(
                    Rectangle(
                        (edges[j] + 0.002, y - 0.095),
                        edges[j + 1] - edges[j] - 0.004,
                        0.19,
                        fc="#f6e8df",
                        ec="none",
                    )
                )
            a.text(
                (edges[j] + edges[j + 1]) / 2,
                y,
                word,
                ha="center",
                va="center",
                fontsize=8,
            )
    save_pdf(f, output_pdf)


def render_s07(data_dir, output_pdf, assets_dir=None):
    """Draw three candidate-ranking comparisons and the saved recording effects."""
    results = json.loads((data_dir / "context/context_effects.json").read_text())
    f = figure(174)
    for task, x, y, heading in [
        ("word_family", 44, 122, "A  Word EEG"),
        ("speech", 124, 122, "B  Speech EEG (listening)"),
        ("sentence", 44, 16, "E  Sentence EEG"),
    ]:
        scores = results[task]
        sentence = task == "sentence"
        a = ax(f, x, y, 38, 32 if sentence else 34)
        title(f, 102 if task == "speech" else 4, y + (39 if sentence else 42), heading)
        a.barh(
            range(4),
            scores["top1_percent"],
            color=[GRAY, BLUE, PURPLE, TEAL],
            height=0.55,
        )
        a.set_yticks(range(4), [] if task == "speech" else scores["conditions"])
        a.set_ylim(3.6, -0.6)
        limit = 1.08 if sentence else 35
        for row, value in enumerate(scores["top1_percent"]):
            a.text(value + limit * 0.025, row, f"{value:.2f}", va="center", fontsize=8)
        a.set_xlim(0, limit)
        a.set_xlabel("Top-1 accuracy (%)")
        grid(a, "x")
        a.tick_params(axis="y", length=0)
        if sentence:
            a.axvline(100 / 241, c=GRAY, ls=":", lw=0.8)
        else:
            text(
                f,
                x,
                y + 37,
                f"{scores['participants']} participants; {scores['test_items']:,} words",
                fontsize=8,
                color=GRAY,
            )

    a = ax(f, 44, 77, 38, 25)
    title(f, 4, 107, "C  Participant increments")
    tasks = ("word_family", "speech")
    for row, task in enumerate(tasks):
        values = results[task]["participant_effects_pp"]
        mean = results[task]["mean_effect_pp"]
        cloud(a, values, row, mean)
        a.annotate(
            f"{mean:+.2f}",
            (mean, row),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=TEAL,
        )
    observations = np.concatenate([results[t]["participant_effects_pp"] for t in tasks])
    pad = max(0.5, 0.1 * np.ptp(observations))
    a.set(
        ylim=(1.5, -0.5),
        xlim=(observations.min() - pad, observations.max() + pad),
        xlabel="EEG added to true history\n(percentage points)",
    )
    a.set_yticks([0, 1], ["Word", "Speech"])
    a.axvline(0, c=GRAY, ls="--", lw=0.7)
    grid(a, "x")

    a = ax(f, 123, 77, 39, 25)
    title(f, 102, 107, "D  Depth-electrode increment")
    depth = results["depth_electrodes"]
    paired(
        a,
        depth["auroc_gain"],
        depth["mean_auroc_gain"],
        ["No word\nhistory", "True last\nfive words"],
        fmt=".3f",
    )
    a.set_ylim(-0.025, 0.20)
    a.set_ylabel("Gain in AUROC")
    a.axhline(0, c=GRAY, ls="--", lw=0.7)

    a = ax(f, 113, 16, 49, 32)
    title(f, 102, 55, "F  Corrections and new errors")
    for xs, field, color, label in [
        ([-0.19, 0.81], "corrected", TEAL, "Corrected"),
        ([0.19, 1.19], "new_errors", ORANGE, "New errors"),
    ]:
        values = [results[t][field] for t in tasks]
        a.bar(xs, values, width=0.34, color=color, label=label)
        for x, value in zip(xs, values):
            a.text(x, value + 120, f"{value:,}", ha="center", fontsize=8)
    a.set_xticks(
        [0, 1],
        [
            f"Word\n{results['word_family']['test_items']:,} words",
            f"Speech\n{results['speech']['test_items']:,} words",
        ],
    )
    a.set_ylim(0, 5200)
    a.set_ylabel("Test words changed")
    a.legend(frameon=False, fontsize=8, loc="upper right", handlelength=1)
    grid(a)
    save_pdf(f, output_pdf)
