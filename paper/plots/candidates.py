"""Manuscript Figures S8 and S9, redrawn from their saved panel results."""

import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from .supplement_style import (
    GRAY,
    INK,
    ORANGE,
    PALE,
    PURPLE,
    TEAL,
    ax,
    figure,
    grid,
    save_pdf,
    text,
    title,
)


def _panels(data_dir, name):
    return json.loads((Path(data_dir) / "candidates" / f"{name}.json").read_text())


def render_s08(data_dir, output_pdf, assets_dir=None):
    """Plot paired Nieuwland participant scores for two candidate vocabularies."""
    panels = _panels(data_dir, "s08")
    fig = figure(137)
    axis_specs = [
        ("A", "Target in the list", 100, "Target coverage (%)"),
        ("B", "Correct retained predictions", 2.8, "Correct / all test words (%)"),
        ("C", "Retained with target absent", 43, "Retained / absent-target words (%)"),
        ("D", "Same targets; no cutoff", 24, "Top-1 accuracy (%)"),
    ]
    for index, (letter, heading, upper, ylabel) in enumerate(axis_specs):
        left = 19 if index % 2 == 0 else 106
        bottom = 85 if index < 2 else 24
        axes = ax(fig, left, bottom, 57, 35)
        title(fig, left, bottom + 39, f"{letter}  {heading}")
        values = []
        for system, scores in panels[letter].items():
            is_neural = system == "neural"
            color = GRAY if letter == "A" else (TEAL if is_neural else PURPLE)
            paired = np.asarray(scores["participant_percent"])
            values.extend(paired.ravel())
            for pair in paired:
                axes.plot([0, 1], pair, c=color, alpha=0.11, lw=0.4)
            means = scores["stored_means_percent"]
            axes.plot([0, 1], means, "D-", c=color, ms=4, lw=1.4)
            for position, value in enumerate(means):
                axes.annotate(
                    f"{value:.2f}",
                    (position, value),
                    xytext=(0, 7 if is_neural or letter == "D" else -12),
                    textcoords="offset points",
                    ha="center",
                    c=color,
                    fontsize=8,
                )
        axes.set_xticks([0, 1], ["Training\nvocabulary", "Evaluation\nvocabulary"])
        axes.set_xlim(-0.22, 1.22)
        pad = 0.04 * (max(upper, max(values)) - min(0, min(values)))
        lower_bound = -0.13 * upper if letter in ("B", "C") else 0
        axes.set_ylim(min(lower_bound, min(values) - pad), max(upper, max(values) + pad))
        axes.set_ylabel(ylabel, labelpad=4)
        grid(axes)
    handles = [
        Line2D([], [], c=GRAY, marker="D", ms=4, label="List coverage"),
        Line2D([], [], c=TEAL, marker="D", ms=4, label="EEG-derived score"),
        Line2D([], [], c=PURPLE, marker="D", ms=4, label="Word-frequency baseline"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.537),
        fontsize=8,
        columnspacing=1,
        handlelength=1.3,
    )
    text(
        fig,
        4,
        4,
        "B,C: the constant-score frequency baseline retains nothing by construction.",
        fontsize=8,
        color=GRAY,
    )
    save_pdf(fig, output_pdf)


def _meg_errors(fig, panel):
    title(fig, 4, 144, "A  MEG: 190 sentences, 19 participants")
    axes = ax(fig, 19, 91, 59, 45)
    errors = panel["saved_CER_fractions"]
    matched = 100 * np.asarray(errors["aligned"])
    for comparison, color, marker, label in [
        ("prior", ORANGE, "o", "Language only"),
        ("reassigned", GRAY, "^", "Mismatched"),
    ]:
        baseline = 100 * np.asarray(errors[comparison])
        axes.scatter(
            baseline,
            matched,
            s=8,
            c=color,
            marker=marker,
            alpha=0.5,
            linewidths=0,
            label=label,
        )
    axes.plot([0, 100], [0, 100], c=GRAY, lw=0.7, ls="--")
    all_errors = 100 * np.concatenate(list(errors.values()))
    lower, upper = min(0, all_errors.min()), max(100, all_errors.max())
    pad = 0.04 * (upper - lower)
    limits = (lower - pad, upper + pad)
    axes.set(
        xlim=limits,
        ylim=limits,
        xlabel="Comparison character errors (%)",
        ylabel="Matched character errors (%)",
    )
    axes.legend(frameon=False, fontsize=8, loc="upper left", handletextpad=0.4)
    grid(axes, "both")


def _story_windows(fig, panel):
    title(fig, 99, 144, "B  fMRI: change along one story")
    times = panel["time_seconds"]
    contrasts = panel["difference_arrays"]
    max_contrast = max(np.max(np.abs(values)) for values in contrasts.values())
    cmap = LinearSegmentedColormap.from_list("gain", [ORANGE, "#f7f8f7", TEAL])
    norm = TwoSlopeNorm(vmin=-max_contrast, vcenter=0, vmax=max_contrast)
    conditions = [
        ("aligned_minus_prior", "Matched minus language only"),
        ("aligned_minus_shifted", "Matched minus time-shifted"),
    ]
    for row, (key, heading) in enumerate(conditions):
        axes = ax(fig, 107, 120 - row * 29, 46, 15)
        axes.set_title(heading, loc="left", fontsize=8, pad=3)
        image = axes.imshow(
            contrasts[key],
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            extent=[times[0] - 0.5, times[-1] + 0.5, 3.5, 0.5],
        )
        axes.set_yticks([1, 2, 3], ["P1", "P2", "P3"])
        axes.tick_params(length=2, pad=2)
        axes.set_xticks([100, 300, 500])
        if row == 0:
            axes.tick_params(labelbottom=False)
        else:
            axes.set_xlabel("Story time (s)")
    colorbar = fig.colorbar(image, cax=ax(fig, 156, 91, 2, 44))
    colorbar.set_ticks([-0.05, 0, 0.05])
    colorbar.ax.tick_params(labelsize=8, length=2, pad=2)


def _mindeye_similarity(fig, panel):
    title(fig, 4, 66, "C  MindEye2: four participants")
    text(fig, 19, 61, "64 shared images; refinement on", fontsize=8, color=GRAY)
    axes = ax(fig, 19, 19, 59, 36)
    subjects = panel["participant_means"]
    for index, pair in enumerate(subjects.values()):
        axes.plot(pair, [index, index], c=PALE, lw=0.8)
        axes.scatter(pair, [index, index], c=[GRAY, TEAL], s=20, zorder=3)
    for value, color in zip(panel["means"], [GRAY, TEAL]):
        axes.plot([value, value], [3.8, 4.2], c=INK, lw=1.8)
        axes.text(value, 4.6, f"{value:.3f}", ha="center", va="center", color=color)
    axes.set(
        xlim=(0.32, 0.80),
        ylim=(5, -0.6),
        xlabel="Image-target CLIP similarity",
        ylabel="Participant",
    )
    axes.set_yticks(range(len(subjects) + 1), [*subjects, "Mean"])
    grid(axes, "x")


def _speech_errors(fig, panel):
    title(fig, 99, 66, "D  SpeechBCI: one participant")
    text(fig, 114, 61, "591 utterances; after rescoring", fontsize=8, color=GRAY)
    axes = ax(fig, 121, 19, 40, 36)
    values = panel["values_percent"]
    axes.barh([0, 1], values, height=0.48, color=[GRAY, TEAL])
    for row, value in enumerate(values):
        axes.text(value + 3, row, f"{value:.2f}", va="center", fontsize=8)
    axes.set(xlim=(0, 145), ylim=(1.6, -0.6), xlabel="Word error (%)")
    axes.set_xticks([0, 50, 100])
    axes.set_yticks([0, 1], ["Mismatched", "Matched"])
    grid(axes, "x")


def render_s09(data_dir, output_pdf, assets_dir=None):
    """Plot saved MEG, story-decoding, reconstruction and speech-decoding controls."""
    panels = _panels(data_dir, "s09")
    fig = figure(154)
    _meg_errors(fig, panels["A"])
    _story_windows(fig, panels["B"])
    _mindeye_similarity(fig, panels["C"])
    _speech_errors(fig, panels["D"])
    handles = [
        Line2D([], [], c=GRAY, marker="o", ls="", ms=4, label="Mismatched recording"),
        Line2D([], [], c=TEAL, marker="o", ls="", ms=4, label="Matched recording"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.007),
        fontsize=8,
    )
    save_pdf(fig, output_pdf)
