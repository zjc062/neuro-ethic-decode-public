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


def _clean(ax, axis="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DFE6E9")
    ax.tick_params(labelsize=7.8, length=2.4, pad=2.5, color="#87949D")
    ax.set_axisbelow(True)
    ax.grid(axis=axis, linewidth=0.55, color="#DFE6E9")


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
    meg = fig.add_subplot(slots[0])
    meg.set_axis_off()
    ax = meg.inset_axes([0.12, 0.16, 0.85, 0.71])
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
        ax.annotate(
            f"{means[i]:.2f}%",
            (i, values[i].max()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax.set_xticks(pos, ["Language model only", "Mismatched", "Matched"])
    ax.set(ylim=(0, 101), yticks=[0, 25, 50, 75, 100], ylabel="Character errors (%)")
    _clean(ax)
    meg.text(
        0,
        1,
        f"A   Cued typing from MEG (n = {values.shape[1]})",
        va="top",
        fontsize=9,
        weight="bold",
        color="#213442",
    )

    fmri = fig.add_subplot(slots[1])
    fmri.set_axis_off()
    ax = fmri.inset_axes([0.40, 0.38, 0.57, 0.46])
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
    ax.set_yticks(pos, ["Language model only", "Time-shifted", "Matched"])
    ax.set(
        xlim=(0.77, 0.82),
        ylim=(-0.5, 2.75),
        xticks=[0.77, 0.79, 0.81],
        xlabel="BERTScore recall",
    )
    _clean(ax, "x")
    fmri.text(
        0,
        1,
        f"B   Story decoding from fMRI (n = {values.shape[1]})",
        va="top",
        fontsize=9,
        weight="bold",
        color="#213442",
    )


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


# Positions in points from the top left of the manuscript S1 page.
S1_WIDTH, S1_HEIGHT = 510.24, 416.49


def _text(fig, x, top, label, **style):
    fig.text(x / S1_WIDTH, 1 - top / S1_HEIGHT, label, va="top", **style)


def _heading(fig, x, top, letter, label):
    _text(fig, x, top, letter, fontsize=9, weight="bold")
    _text(fig, x + 12, top, label, fontsize=9)


def _axes(fig, x, top, width, height):
    return fig.add_axes(
        [
            x / S1_WIDTH,
            1 - (top + height) / S1_HEIGHT,
            width / S1_WIDTH,
            height / S1_HEIGHT,
        ]
    )


def _examples(fig, examples, references):
    meg = examples["meg"]
    _heading(fig, 2, 2, "A", f"Cued typing from MEG, participant {meg['participant']}")
    _text(fig, 404, 2, "Character errors", color="#64717B")
    _text(fig, 7, 19, "Cued sentence")
    _text(fig, 118, 19, meg["cue"])
    _text(fig, 118, 30, f"English: {meg['cue_gloss']}", color="#64717B")
    for arm, label, color, y in (
        ("prior", "Language model only", PRIOR, 47),
        ("aligned", "Matched recording", MATCHED, 61),
    ):
        _text(fig, 7, y, label, color=color)
        _text(fig, 118, y, meg["outputs"][arm])
        rate = meg["character_error_rate"][arm]
        _text(fig, 441, y, f"{100 * rate:.2f}%", ha="center", color=color)
    _text(fig, 118, 72, f"English: {meg['aligned_gloss']}", color="#64717B")

    fmri = examples["fmri"]
    start, end = fmri["time_seconds"]
    _heading(
        fig,
        2,
        90,
        "B",
        f"Story decoding from fMRI, participant {fmri['participant']}, {start}–{end} s",
    )
    excerpt = references.get("fmri_story_excerpt")
    if excerpt is None:
        # Use this space for the two observed outputs when the stimulus is external.
        columns = [
            (7, "Language model only", fmri["outputs"]["prior"], PRIOR),
            (258, "Matched recording", fmri["outputs"]["aligned"], MATCHED),
        ]
        wrap_width = 62
    else:
        columns = [
            (7, "Heard story", excerpt, "#213442"),
            (171, "Language model only", fmri["outputs"]["prior"], PRIOR),
            (335, "Matched recording", fmri["outputs"]["aligned"], MATCHED),
        ]
        wrap_width = 40
    for x, label, value, color in columns:
        _text(fig, x, 107, label, color=color)
        _text(fig, x, 119, fill(value, width=wrap_width), linespacing=1.12)


def _sentence_errors(fig, folder):
    ax = _axes(fig, 38, 170, 128, 100)
    rows = _rows(folder, "meg_sentence_errors.csv")
    matched = [100 * float(row["aligned"]) for row in rows]
    for field, label, color, marker in (
        ("prior", "Language model only", PRIOR, "o"),
        ("reassigned", "Mismatched recording", CONTROL, "^"),
    ):
        x = [100 * float(row[field]) for row in rows]
        ax.scatter(
            x, matched, marker=marker, s=6, lw=0, alpha=0.6, color=color, label=label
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
    _heading(fig, 2, 153, "C", f"Character errors in {len(rows)} sentences")


def _heatmaps(fig, folder, limits):
    rows = _rows(folder, "fmri_window_differences.csv")
    people = list(dict.fromkeys(r["participant"] for r in rows))
    grouped = [[r for r in rows if r["participant"] == who] for who in people]
    times = [float(r["midpoint_seconds"]) for r in grouped[0]]
    colors = LinearSegmentedColormap.from_list(
        "bertscore_gain", ["#B47750", "#FAFAF8", MATCHED]
    )
    _heading(fig, 259, 153, "D", "BERTScore recall change along the story")
    for i, (field, title) in enumerate(
        (
            ("aligned_minus_prior", "Matched minus language model"),
            ("aligned_minus_shifted", "Matched minus time-shifted"),
        )
    ):
        top = 179 + i * 37
        _text(fig, 291, top - 12, title)
        ax = _axes(fig, 291, top, 184, 23)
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
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = _axes(fig, 481, 179, 4.5, 60)
    colorbar = fig.colorbar(img, cax=cax)
    colorbar.set_ticks([-0.05, 0, 0.05], labels=["−0.05", "0", "+0.05"])
    cax.tick_params(labelsize=6.5, length=2)


def _encoding(fig, folder, limits):
    rows = _rows(folder, "fmri_encoding.csv")
    people = list(dict.fromkeys(r["participant"] for r in rows))
    _text(fig, 4, 303, "Predict brain responses from story features", fontsize=9)
    fig.legend(
        handles=[
            Patch(color=BASELINE, label="Sound + word timing"),
            Patch(color=MATCHED, label="+ Contextual features"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.98, 1 - 303 / S1_HEIGHT),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        borderpad=0,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    for i, (person, letter) in enumerate(zip(people, "EFG", strict=True)):
        x_pt = 38 + i * 157.5
        ax = _axes(fig, x_pt, 337, 131, 52)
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
            ax.set_ylabel("Mean voxelwise $R^2$", labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        _heading(fig, x_pt - 28, 320, letter, person)
        _clean(ax)
    _text(fig, 255, 406, "Recorded training time (minutes)", ha="center")


def render_s01(data_dir, output_pdf, assets_dir=None):
    """Draw the seven supplementary panels from the bundled MEG and fMRI results."""
    folder = Path(data_dir) / "recording"
    examples = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    limits = json.loads((folder / "axis_limits.json").read_text(encoding="utf-8"))
    references = _references(assets_dir, examples)
    with plt.rc_context(
        {
            "font.family": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 7.8,
            "axes.labelsize": 7.8,
            "pdf.fonttype": 42,
            "text.color": "#213442",
        }
    ):
        fig = plt.figure(figsize=(S1_WIDTH / 72, S1_HEIGHT / 72))
        try:
            _examples(fig, examples, references)
            _sentence_errors(fig, folder)
            _heatmaps(fig, folder, limits["bertscore_difference"])
            _encoding(fig, folder, limits["encoding_r2"])
            fig.savefig(output_pdf)
        finally:
            plt.close(fig)
