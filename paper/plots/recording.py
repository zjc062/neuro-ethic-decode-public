"""Draw the MEG and fMRI recording comparisons in Figure 1 and Figure S1."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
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


def draw_main(fig, data_dir):
    """Replot A and B using the axes and encodings of the original MEG/fMRI panels."""
    folder = Path(data_dir) / "recording"
    # Final manuscript axis boxes, measured in PDF points from the top left.
    width, height = fig.get_size_inches() * 72
    ax = fig.add_axes(
        [35.51575 / width, 1 - 119.3222 / height, 257.95276 / width, 99.21260 / height]
    )
    values, means = _participant_values(
        folder,
        "meg",
        ("prior_on", "permuted_on", "aligned_on"),
        "meg_character_error_rate",
    )
    values, means = 100 * values, 100 * means
    pos = np.arange(3)
    offsets = np.linspace(-0.135, 0.135, values.shape[1])
    ax.bar(
        pos,
        means,
        width=0.62,
        color=CONDITION_COLORS,
        alpha=0.45,
        edgecolor="none",
        zorder=2,
    )
    for offset, person in zip(offsets, values.T, strict=True):
        ax.plot(pos + offset, person, color="#7d8c97", lw=0.45, alpha=0.40, zorder=3)
    for i, color in enumerate(CONDITION_COLORS):
        ax.scatter(
            i + offsets,
            values[i],
            s=12,
            facecolor="white",
            edgecolor=color,
            linewidth=0.55,
            zorder=4,
        )
        ax.plot([i - 0.24, i + 0.24], [means[i]] * 2, color=color, lw=1.3, zorder=5)
        ax.text(
            i,
            means[i] + 5,
            f"{means[i]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            color="#213442",
        )
    ax.set_xticks(pos, ["Language model only", "Mismatched", "Matched"])
    ax.set(
        xlim=(-0.48, 2.48),
        ylim=(0, 101),
        yticks=[0, 25, 50, 75, 100],
        ylabel="Character errors (%)",
    )
    _clean(ax)

    ax = fig.add_axes(
        [391.11984 / width, 1 - 90.97572 / height, 119.05512 / width, 65.19685 / height]
    )
    values, means = _participant_values(
        folder,
        "fmri",
        ("prior_train_timing", "shifted_train_timing", "aligned_train_timing"),
        "fmri_bertscore_recall",
    )
    offsets = np.linspace(-0.12, 0.12, values.shape[1])
    for offset, person in zip(offsets, values.T, strict=True):
        ax.plot(person, pos + offset, lw=0.7, color="#9ca9b1", zorder=2)
    for i, color in enumerate(CONDITION_COLORS):
        ax.scatter(
            values[i],
            i + offsets,
            s=17,
            color=color,
            edgecolors="white",
            lw=0.4,
            zorder=3,
        )
        ax.plot([means[i]] * 2, [i - 0.25, i + 0.25], color="#213442", lw=1.2)
        ax.annotate(
            f"{means[i]:.3f}",
            (means[i], i),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax.set_yticks(pos, ["Language model only", "Time-shifted", "Matched"])
    ax.set(
        xlim=(0.77, 0.82),
        ylim=(-0.5, 2.55),
        xticks=[0.77, 0.79, 0.81],
        xlabel="Text similarity (BERTScore recall)",
    )
    _clean(ax, "x")


def _story_excerpt(assets_dir, expected_digest):
    if assets_dir is not None:
        source = Path(assets_dir) / "recording/reference_texts.json"
        if source.is_file():
            excerpt = json.loads(source.read_text(encoding="utf-8")).get(
                "fmri_story_excerpt"
            )
            if excerpt is not None:
                if hashlib.sha256(excerpt.encode()).hexdigest() != expected_digest:
                    raise ValueError(
                        f"{source}: the story text differs from the saved example"
                    )
                return excerpt

    # The heard words are a selectable paragraph in the bundled S1 artwork.
    manuscript = Path(__file__).resolve().parents[2] / "results/figures/figure_S01.pdf"
    with pymupdf.open(manuscript) as document:
        for block in document[0].get_text("blocks"):
            excerpt = " ".join(block[4].split())
            if hashlib.sha256(excerpt.encode()).hexdigest() == expected_digest:
                return excerpt
    raise ValueError(f"No story excerpt matching the saved example in {manuscript}")


# Positions in points from the top left of the manuscript S1 page.
S1_WIDTH, S1_HEIGHT = 510.24, 416.49


def _text(fig, x, top, label, **style):
    fig.text(x / S1_WIDTH, 1 - top / S1_HEIGHT, label, va="top", **style)


def _heading(fig, x, top, letter, label):
    _text(fig, x, top, letter, fontsize=9, weight="bold")
    _text(fig, x + 12.76, top, label, fontsize=9)


def _axes(fig, x, top, width, height):
    return fig.add_axes(
        [
            x / S1_WIDTH,
            1 - (top + height) / S1_HEIGHT,
            width / S1_WIDTH,
            height / S1_HEIGHT,
        ]
    )


def _wrap_excerpt(fig, value):
    """Preserve the published word wrapping within each 52 mm excerpt column."""
    renderer = fig.canvas.get_renderer()
    font = FontProperties(size=7.8)
    width = 52 / 25.4 * fig.dpi
    lines = []
    line = ""
    for word in value.split():
        candidate = f"{line} {word}".strip()
        extent, _, _ = renderer.get_text_width_height_descent(
            candidate, font, ismath=False
        )
        if line and extent > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return "\n".join([*lines, line])


def _examples(fig, examples, excerpt):
    meg = examples["meg"]
    _heading(fig, 1.50, 3.10, "A", "MEG: one cued sentence and two actual outputs")
    _text(fig, 404.02, 3.10, "Character errors", color="#64717B")
    _text(fig, 7.17, 20.11, "Cued sentence")
    _text(fig, 117.72, 20.11, meg["cue"])
    _text(fig, 117.72, 31.45, f"English: {meg['cue_gloss']}", color="#64717B")
    for arm, label, color, y in (
        ("prior", "Language model only", PRIOR, 48.46),
        ("aligned", "Matched recording", MATCHED, 62.63),
    ):
        _text(fig, 7.17, y, label, color=color)
        _text(fig, 117.72, y, meg["outputs"][arm])
        rate = meg["character_error_rate"][arm]
        _text(fig, 440.87, y, f"{100 * rate:.2f}%", ha="center", color=color)
    _text(fig, 117.72, 73.97, f"English: {meg['aligned_gloss']}", color="#64717B")

    fmri = examples["fmri"]
    _heading(
        fig, 1.50, 90.90, "B", "fMRI: one heard-story excerpt and two actual outputs"
    )
    columns = [
        (7.17, "Heard story", excerpt, "#213442"),
        (171.58, "Language model only", fmri["outputs"]["prior"], PRIOR),
        (335.99, "Matched recording", fmri["outputs"]["aligned"], MATCHED),
    ]
    for x, label, value, color in columns:
        _text(fig, x, 107.91, label, color=color)
        _text(fig, x, 119.25, _wrap_excerpt(fig, value), linespacing=1.12)


def _sentence_errors(fig, folder):
    ax = _axes(fig, 38.35, 170.80, 127.56, 99.21)
    rows = _rows(folder, "meg_sentence_errors.csv")
    matched = [100 * float(row["aligned"]) for row in rows]
    handles = []
    for field, label, color, marker in (
        ("prior", "Language model", PRIOR, "o"),
        ("reassigned", "Mismatched", CONTROL, "^"),
    ):
        x = [100 * float(row[field]) for row in rows]
        ax.scatter(
            x, matched, marker=marker, s=6, lw=0, alpha=0.6, color=color, edgecolor="none"
        )
        handles.append(
            Line2D([], [], marker=marker, color=color, ls="", ms=3, label=label)
        )
    _clean(ax)
    ax.plot([0, 100], [0, 100], ls="--", color="#87949D", lw=0.6)
    ax.set(
        xlim=(0, 100),
        ylim=(0, 100),
        xticks=[0, 50, 100],
        yticks=[0, 50, 100],
        xlabel="Comparison errors (%)",
        ylabel="Matched errors (%)",
    )
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=7.1,
        handletextpad=0.25,
        labelspacing=0.15,
        borderpad=0,
    )
    _heading(fig, 1.50, 153.79, "C", f"{len(rows)} sentences")


def _heatmaps(fig, folder, limits):
    rows = _rows(folder, "fmri_window_differences.csv")
    people = list(dict.fromkeys(r["participant"] for r in rows))
    grouped = [[r for r in rows if r["participant"] == who] for who in people]
    times = [float(r["midpoint_seconds"]) for r in grouped[0]]
    colors = LinearSegmentedColormap.from_list(
        "bertscore_gain", ["#B47750", "#FAFAF8", MATCHED]
    )
    _heading(fig, 259.66, 153.79, "D", "Text-similarity change along the story")
    for i, (field, title) in enumerate(
        (
            ("aligned_minus_prior", "Matched minus language model"),
            ("aligned_minus_shifted", "Matched minus time-shifted"),
        )
    ):
        top = 179.30 + i * 36.85
        _text(fig, 290.84, top - 11.34, title, color="#222222")
        ax = _axes(fig, 290.84, top, 184.25, 22.68)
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
        ax.set_yticks(range(1, len(people) + 1), people)
        ax.set_xticks([100, 300, 500])
        ax.tick_params(length=1.5, pad=1.5, labelsize=7.4, labelbottom=i == 1)
        if i:
            ax.set_xlabel("Story time (s)", labelpad=1.7)
    cax = _axes(fig, 483.60, 179.30, 4.54, 59.53)
    colorbar = fig.colorbar(img, cax=cax)
    colorbar.set_ticks([-0.05, 0, 0.05], labels=["-0.05", "0", "+0.05"])
    cax.tick_params(labelsize=7.0, length=1.4, pad=1.5)


def _encoding(fig, folder, limits):
    rows = _rows(folder, "fmri_encoding.csv")
    people = list(dict.fromkeys(r["participant"] for r in rows))
    _text(fig, 4.84, 303.16, "Predict brain responses from story features", fontsize=9)
    fig.legend(
        handles=[
            Patch(facecolor=BASELINE, label="Sound + word timing"),
            Patch(facecolor=MATCHED, label="+ Contextual features"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.96725, 1 - 303.16 / S1_HEIGHT),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        borderpad=0,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    for i, (person, letter) in enumerate(zip(people, "EFG", strict=True)):
        x_pt = 38.86 + i * 157.32
        ax = _axes(fig, x_pt, 334.34, 130.39, 53.86)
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
        ax.set(xlim=(-0.6, len(records) - 0.4), ylim=limits)
        ax.set_yticks([0, 0.005, 0.010], ["0", "0.005", "0.010"])
        _clean(ax)
        if i == 0:
            ax.set_ylabel("Mean voxelwise $R^2$", labelpad=3)
        else:
            ax.tick_params(labelleft=False, length=0, axis="y")
        _heading(fig, x_pt - 28.35, 320.17, letter, person)
    _text(fig, 257.12, 408.05, "Recorded training time (minutes)", ha="center")


def render_s01(data_dir, output_pdf, assets_dir=None):
    """Draw the seven supplementary panels from the bundled MEG and fMRI results."""
    folder = Path(data_dir) / "recording"
    examples = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    limits = json.loads((folder / "axis_limits.json").read_text(encoding="utf-8"))
    excerpt = _story_excerpt(assets_dir, examples["fmri"]["reference_sha256"])
    with plt.rc_context(
        {
            "font.family": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 7.8,
            "axes.labelsize": 7.8,
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "axes.edgecolor": "#DFE6E9",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "text.color": "#213442",
        }
    ):
        fig = plt.figure(figsize=(S1_WIDTH / 72, S1_HEIGHT / 72))
        try:
            _examples(fig, examples, excerpt)
            _sentence_errors(fig, folder)
            _heatmaps(fig, folder, limits["bertscore_difference"])
            _encoding(fig, folder, limits["encoding_r2"])
            fig.savefig(output_pdf)
        finally:
            plt.close(fig)
