"""Draw the MEG and fMRI recording comparisons in Figure 1 and Figure S1."""

import csv
import hashlib
import json
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from .recording_sources import prepare_assets as prepare_assets

PRIOR, CONTROL, MATCHED = "#A18470", "#9DAAB4", "#315F80"
BASELINE = "#C0C9CF"
CONDITION_COLORS = (PRIOR, CONTROL, MATCHED)


def _rows(folder, filename):
    with (folder / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _title(ax, label):
    ax.set_title(label, loc="left", fontsize=9, weight="bold", pad=7)


def _clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#b2b9bc")
    ax.tick_params(labelsize=7.5, length=2)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, linewidth=0.45, color="#e5e8e9")


def _participant_values(folder, name, arm_ids, measure):
    rows = _rows(folder, f"{name}_participants.csv")
    values = np.array([[float(row[arm]) for row in rows] for arm in arm_ids])
    reported_means = {
        row["condition"]: float(row["mean"])
        for row in _rows(folder, "condition_means.csv")
        if row["measure"] == measure
    }
    return values, np.array([reported_means[arm] for arm in arm_ids])


def draw_main(fig, slots, data_dir, assets_dir=None):
    """Draw A and B in their two subplot slots of manuscript Figure 1."""
    folder = Path(data_dir) / "recording"
    ax = fig.add_subplot(slots[0])
    values, means = _participant_values(
        folder,
        "meg",
        ("prior_on", "permuted_on", "aligned_on"),
        "meg_character_error_rate",
    )
    values, means = 100 * values, 100 * means
    pos = np.arange(3)
    offsets = np.linspace(-0.135, 0.135, values.shape[1])
    ax.bar(pos, means, width=0.63, color=CONDITION_COLORS, alpha=0.48, zorder=2)
    for offset, person in zip(offsets, values.T, strict=True):
        ax.plot(pos + offset, person, color="#7d8c97", lw=0.5, alpha=0.43, zorder=3)
    for i, color in enumerate(CONDITION_COLORS):
        ax.scatter(
            i + offsets,
            values[i],
            s=12,
            facecolors="white",
            edgecolors=color,
            linewidth=0.6,
            zorder=4,
        )
        ax.hlines(means[i], i - 0.24, i + 0.24, color=color, lw=1.4, zorder=5)
        ax.text(i, means[i] + 5, f"{means[i]:.2f}%", ha="center", fontsize=7.5)
    ax.set_xticks(pos, ["Language\nmodel only", "Mismatched", "Matched"])
    ax.set(ylim=(0, 101), yticks=[0, 25, 50, 75, 100], ylabel="Character errors (%)")
    _clean(ax)
    _title(ax, f"A   Cued typing from MEG ({values.shape[1]} people)")

    ax = fig.add_subplot(slots[1])
    values, means = _participant_values(
        folder,
        "fmri",
        ("prior_train_timing", "shifted_train_timing", "aligned_train_timing"),
        "fmri_bertscore_recall",
    )
    offsets = np.linspace(-0.12, 0.12, values.shape[1])
    for offset, person in zip(offsets, values.T, strict=True):
        ax.plot(person, pos + offset, lw=0.8, color="#9ca9b1", zorder=2)
    for i, color in enumerate(CONDITION_COLORS):
        ax.scatter(
            values[i],
            i + offsets,
            s=18,
            color=color,
            edgecolors="white",
            lw=0.4,
            zorder=3,
        )
        ax.vlines(means[i], i - 0.24, i + 0.24, lw=1.2, color="#25343d", zorder=4)
        ax.annotate(
            f"{means[i]:.3f}",
            (means[i], i + 0.24),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    ax.set_yticks(pos, ["Language\nmodel only", "Time-shifted", "Matched"])
    ax.set(
        xlim=(0.77, 0.82),
        ylim=(-0.5, 2.75),
        xticks=[0.77, 0.79, 0.81],
        xlabel="Text similarity (BERTScore recall)",
    )
    _clean(ax, "x")
    _title(ax, f"B   Story decoding from fMRI ({values.shape[1]} people)")


def _references(assets_dir, examples):
    if assets_dir is None:
        return {}
    path = Path(assets_dir) / "recording/reference_texts.json"
    if not path.is_file():
        return {}
    refs = json.loads(path.read_text(encoding="utf-8"))
    for key, text in refs.items():
        family = {"meg_cue": "meg", "fmri_story_excerpt": "fmri"}[key]
        if (
            hashlib.sha256(text.encode("utf-8")).hexdigest()
            != examples[family]["reference_sha256"]
        ):
            raise ValueError(
                f"{path}: the {key} text differs from the manuscript example"
            )
    return refs


def _examples(fig, slots, examples, references):
    meg = examples["meg"]
    ax = fig.add_subplot(slots[0])
    ax.set_axis_off()
    _title(ax, f"A   Cued typing from MEG · participant {meg['participant']}")
    ax.text(0.98, 1.08, "Character errors", ha="right", fontsize=7.5)
    rows = [
        ("Cued sentence", meg["cue"], "#26363e", "", 0.91),
        ("Language model only", meg["outputs"]["prior"], PRIOR, "prior", 0.49),
        ("Matched recording", meg["outputs"]["aligned"], MATCHED, "aligned", 0.24),
    ]
    for label, value, color, arm, y in rows:
        ax.text(0, y, label, color=color, va="center", fontsize=8)
        ax.text(0.25, y, value, va="center", fontsize=8)
        if arm:
            ax.text(
                0.98,
                y,
                f"{100 * meg['character_error_rate'][arm]:.2f}%",
                ha="right",
                va="center",
                color=color,
                fontsize=8,
            )
    for pos, gloss in [(0.70, meg["cue_gloss"]), (0.02, meg["aligned_gloss"])]:
        ax.text(0.25, pos, gloss, va="center", fontsize=7.5, color="#627079")

    fmri = examples["fmri"]
    ax = fig.add_subplot(slots[1])
    ax.set_axis_off()
    start, end = fmri["time_seconds"]
    _title(
        ax,
        f"B   Story decoding from fMRI · participant {fmri['participant']}, {start}–{end} s",
    )
    story = references.get(
        "fmri_story_excerpt",
        f"{fmri['reference_words']} words in the heard interval. "
        "Fetch the OpenNeuro transcript to include the excerpt.",
    )
    for x, label, value, color in (
        (0, "Heard story", story, "#26363e"),
        (0.34, "Language model only", fmri["outputs"]["prior"], PRIOR),
        (0.68, "Matched recording", fmri["outputs"]["aligned"], MATCHED),
    ):
        ax.text(x, 0.91, label, va="top", color=color, weight="bold", fontsize=7.8)
        ax.text(x, 0.68, fill(value, width=34), va="top", fontsize=7.5, linespacing=1.24)


def _sentence_errors(fig, slot, folder):
    ax = fig.add_subplot(slot)
    rows = _rows(folder, "meg_sentence_errors.csv")
    matched = [100 * float(row["aligned"]) for row in rows]
    for field, label, color, marker in (
        ("prior", "Language model only", PRIOR, "o"),
        ("reassigned", "Mismatched recording", CONTROL, "^"),
    ):
        x = [100 * float(row[field]) for row in rows]
        ax.scatter(
            x, matched, marker=marker, s=9, lw=0, alpha=0.7, color=color, label=label
        )
    _clean(ax)
    ax.plot([0, 100], [0, 100], ls="--", color="#6f7b84", lw=0.8)
    ax.set(
        xlim=(0, 100),
        ylim=(0, 100),
        xticks=[0, 50, 100],
        yticks=[0, 50, 100],
        xlabel="Comparison errors (%)",
        ylabel="Matched errors (%)",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.3)
    _title(ax, f"C   Character errors in {len(rows)} sentences")


def _heatmaps(fig, slot, folder, limits):
    rows = _rows(folder, "fmri_window_differences.csv")
    people = list(dict.fromkeys(r["participant"] for r in rows))
    grouped = [[r for r in rows if r["participant"] == who] for who in people]
    times = [float(r["midpoint_seconds"]) for r in grouped[0]]
    colors = LinearSegmentedColormap.from_list(
        "bertscore_gain", ["#B47750", "#FAFAF8", MATCHED]
    )
    grid = slot.subgridspec(2, 2, width_ratios=[1, 0.035], wspace=0.18, hspace=0.8)
    for i, (field, title) in enumerate(
        (
            ("aligned_minus_prior", "D   Matched minus language model"),
            ("aligned_minus_shifted", "Matched minus time-shifted"),
        )
    ):
        ax = fig.add_subplot(grid[i, 0])
        differences = [
            [float(row[field]) for row in participant] for participant in grouped
        ]
        img = ax.imshow(
            differences,
            cmap=colors,
            vmin=limits[0],
            vmax=limits[1],
            extent=(times[0] - 0.5, times[-1] + 0.5, len(people) + 0.5, 0.5),
            interpolation="nearest",
            aspect="auto",
        )
        ax.set_yticks(range(1, len(people) + 1), people, fontsize=7)
        ax.set_xticks([100, 300, 500])
        ax.tick_params(length=2, pad=2, labelsize=7, labelbottom=i == 1)
        if i:
            ax.set_xlabel("Story time (s)", fontsize=8)
        ax.set_title(
            title, loc="left", fontsize=8.2, weight="bold" if i == 0 else "normal"
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_subplot(grid[:, 1])
    fig.colorbar(img, cax=cax, ticks=[-0.05, 0, 0.05])
    cax.tick_params(labelsize=6.5, length=2)
    cax.set_ylabel("BERTScore recall difference", fontsize=7.5)


def _encoding(fig, slot, folder, limits):
    rows = _rows(folder, "fmri_encoding.csv")
    people = list(dict.fromkeys(r["participant"] for r in rows))
    grid = slot.subgridspec(1, len(people), wspace=0.32)
    for i, (person, letter) in enumerate(zip(people, "EFG", strict=True)):
        ax = fig.add_subplot(grid[0, i])
        records = [r for r in rows if r["participant"] == person]
        x = np.arange(len(records))
        for delta, column, color in (
            (-0.19, "acoustic_timing_r2", BASELINE),
            (0.19, "acoustic_timing_contextual_r2", MATCHED),
        ):
            ax.bar(
                x + delta,
                [float(r[column]) for r in records],
                width=0.34,
                color=color,
                zorder=3,
            )
        ax.set_xticks(x, [f"{float(r['training_minutes']):.0f}" for r in records])
        ax.set(ylim=limits, yticks=[0, 0.005, 0.010])
        if i == 0:
            ax.set_ylabel("Mean voxelwise $R^2$")
        else:
            ax.tick_params(labelleft=False)
        if i == 1:
            ax.set_xlabel("Recorded training time (minutes)")
        _title(ax, f"{letter}   Participant {person}")
        _clean(ax)


def render_s01(data_dir, output_pdf, assets_dir=None):
    """Draw the seven supplementary panels from the bundled MEG and fMRI results."""
    folder = Path(data_dir) / "recording"
    examples = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    limits = json.loads((folder / "axis_limits.json").read_text(encoding="utf-8"))
    references = _references(assets_dir, examples)
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(7.1, 7.15))
        try:
            grid = fig.add_gridspec(
                4,
                2,
                height_ratios=[0.68, 0.92, 1.5, 1.2],
                left=0.104,
                right=0.92,
                bottom=0.145,
                top=0.965,
                hspace=0.72,
                wspace=0.38,
            )
            _examples(fig, [grid[0, :], grid[1, :]], examples, references)
            _sentence_errors(fig, grid[2, 0], folder)
            _heatmaps(fig, grid[2, 1], folder, limits["bertscore_difference"])
            _encoding(fig, grid[3, :], folder, limits["encoding_r2"])
            fig.legend(
                handles=[
                    Patch(color=BASELINE, label="Sound + word timing"),
                    Patch(color=MATCHED, label="+ Contextual features"),
                ],
                loc="lower center",
                bbox_to_anchor=(0.51, 0.015),
                ncol=2,
                frameon=False,
                fontsize=8,
            )
            fig.savefig(output_pdf)
        finally:
            plt.close(fig)
