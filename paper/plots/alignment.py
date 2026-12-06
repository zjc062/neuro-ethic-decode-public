"""Recording alignment and output-model comparisons in Figures S10 and S11."""

import json

from matplotlib.lines import Line2D

from .supplement_style import (
    GRAY,
    INK,
    PALE,
    PURPLE,
    TEAL,
    ax,
    cloud,
    figure,
    grid,
    jitter,
    paired,
    save_pdf,
    text,
    title,
)


def render_s10(data_dir, output_pdf, assets_dir=None):
    """Draw recording-pairing controls from the saved participant-level scores."""
    panels = json.loads((data_dir / "alignment/figure_s10.json").read_text())
    f = figure(179)
    rows = panels["A"]["participant_scores_percent"]
    means = panels["A"]["means_percent"]
    a = ax(f, 21, 129, 58, 32)
    title(f, 4, 167, "A  MEG typing")
    paired(a, rows, means, ["Language\nmodel only", "Mismatched", "Matched"])
    a.set(ylim=(0, 105), ylabel="Character error (%)")
    a = ax(f, 121, 129, 39, 32)
    title(f, 102, 167, "B  MEG error reduction")
    for y, key in enumerate(["aligned_minus_permuted", "aligned_minus_prior"]):
        mean = panels["B"][key]["gain_pp"]
        interval = panels["B"][key]["ci95_pp"]
        a.plot(interval, [y, y], c=TEAL, lw=2.2)
        a.plot(mean, y, "D", c=TEAL, ms=4.2)
        a.annotate(
            f"{mean:.2f}",
            (mean, y),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            c=TEAL,
        )
    a.set(ylim=(1.6, -0.6), xlim=(0, 65), xlabel="Error reduction\n(percentage points)")
    a.set_yticks([0, 1], ["vs mismatched", "vs language only"])
    a.axvline(0, c=GRAY, ls="--", lw=0.7)
    grid(a, "x")
    rows = panels["C"]["participant_scores_percent"]
    means = panels["C"]["means_percent"]
    a = ax(f, 21, 77, 58, 31)
    title(f, 4, 111, "C  Imagined-movement EEG")
    paired(
        a,
        rows,
        means,
        ["Class-frequency\nbaseline", "Mismatched\nother class", "Matched"],
    )
    a.set(ylim=(0, 82), ylabel="Balanced accuracy (%)")
    a.axhline(25, c=GRAY, ls=":", lw=0.7)
    a = ax(f, 121, 77, 39, 31)
    title(f, 102, 111, "D  Participant gains")
    for y, (key, color) in enumerate(
        [
            ("within_record_different_class_derangement", GRAY),
            ("train_class_frequency_prior", TEAL),
        ]
    ):
        values = panels["D"][key]["participant_values_pp"]
        mean = panels["D"][key]["mean_pp"]
        cloud(a, values, y, mean, color)
        a.text(
            0.98,
            y - 0.35,
            f"{mean:.2f}",
            transform=a.get_yaxis_transform(),
            ha="right",
            color=color,
        )
    a.set(ylim=(1.6, -0.6), xlim=(0, 70), xlabel="Accuracy gain\n(percentage points)")
    a.set_yticks([0, 1], ["vs mismatched", "vs class-frequency\nbaseline"])
    grid(a, "x")

    title(f, 4, 57, "E  fMRI scores: 60-second blocks")
    a = ax(f, 21, 23, 58, 27)
    colors = {"prior": PURPLE, "shifted": GRAY, "aligned": TEAL}
    scores = panels["E"]["participant_values"]
    shapes = {"S1": "o", "S2": "s", "S3": "^"}
    for arm, color in colors.items():
        for subject, marker in shapes.items():
            values = [
                scores[f"{subject}/{arm}_{timing}_timing"]
                for timing in ("neural", "train")
            ]
            a.plot(
                [0, 1],
                values,
                c=color,
                marker=marker,
                ms=3,
                lw=0.7,
                alpha=0.75,
            )
    a.set_xticks([0, 1], ["fMRI-derived\ntiming", "Training-rate\ntiming"])
    a.set_xlim(-0.2, 1.2)
    a.set_ylabel("BERTScore recall")
    grid(a)
    title(f, 102, 57, "F  fMRI recording gains")
    a = ax(f, 121, 23, 39, 27)
    for control, color in [("shifted", GRAY), ("prior", PURPLE)]:
        rows = panels["F"][control]["participant_values"]
        means = panels["F"][control]["saved_means"]
        for j, values in enumerate(rows):
            a.plot(
                [0, 1],
                values,
                c=color,
                marker=["o", "s", "^"][j],
                ms=2.5,
                lw=0.5,
                alpha=0.5,
            )
        a.plot([0, 1], means, "D-", c=color, ms=4, lw=1.3)
        for x, y in enumerate(means):
            a.annotate(
                f"{y:.3f}",
                (x, y),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color=color,
            )
    a.set_xticks([0, 1], ["fMRI-derived\ntiming", "Training-rate\ntiming"])
    a.set(xlim=(-0.2, 1.2), ylim=(0, 0.047), ylabel="BERTScore recall gain")
    grid(a)
    handles = [
        Line2D([], [], c=PURPLE, lw=1.2, label="Language only / vs language only"),
        Line2D([], [], c=GRAY, lw=1.2, label="Time-shifted / vs time-shifted"),
        Line2D([], [], c=TEAL, lw=1.2, label="Matched"),
    ]
    f.legend(
        handles=handles,
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.015),
        fontsize=8,
        columnspacing=0.8,
        handlelength=1,
    )
    text(
        f,
        4,
        1,
        "E,F participant shapes: circle P1; square P2; triangle P3. Diamonds: saved means.",
        fontsize=8,
        color=GRAY,
    )
    save_pdf(f, output_pdf)


def render_s11(data_dir, output_pdf, assets_dir=None):
    """Draw the saved refinement and language-model interactions."""
    panels = json.loads((data_dir / "alignment/figure_s11.json").read_text())
    f = figure(157)
    title(f, 4, 147, "A  fMRI image reconstruction")
    a = ax(f, 21, 96, 59, 43)
    for x, key in zip(
        [0, 1, 3, 4], ["aligned_off", "mismatch_off", "aligned_on", "mismatch_on"]
    ):
        values = panels["A"]["saved_scores"][key]
        a.scatter(
            x + jitter(len(values), 0.17),
            values,
            s=7,
            alpha=0.38,
            c=TEAL if key.startswith("aligned") else GRAY,
            linewidths=0,
        )
    a.set_xticks([0.5, 3.5], ["Refinement off", "Refinement on"])
    a.set(xlim=(-0.6, 4.6), ylim=(0, 1), ylabel="Image-target CLIP similarity")
    grid(a)
    title(f, 104, 147, "B  Benefit of matched recording")
    a = ax(f, 113, 96, 35, 43)
    off = panels["B"]["off"]
    on = panels["B"]["on"]
    delta = panels["B"]["interaction"]
    for y, (left, right, change) in enumerate(zip(off, on, delta)):
        a.plot([left, right], [y, y], c=PALE, lw=1)
        a.scatter(left, y, s=20, marker="o", facecolors="white", edgecolors=INK, zorder=3)
        a.scatter(right, y, s=24, marker="D", c=INK, zorder=3)
        a.text(
            1.13,
            y,
            f"{change:+.3f}",
            transform=a.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=8,
        )
    a.text(
        1.13,
        -0.7,
        "On minus\noff",
        transform=a.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=8,
    )
    a.set_yticks(
        range(5), [str(subject) for subject in panels["B"]["participant_ids"]] + ["Mean"]
    )
    a.set(
        ylim=(4.7, -0.8),
        xlim=(0.225, 0.31),
        xlabel="Matched minus mismatched\nCLIP similarity",
        ylabel="Participant",
    )
    a.set_xticks([0.24, 0.27, 0.30])
    grid(a, "x")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            c=INK,
            ls="",
            ms=4,
            label="Refinement off",
        ),
        Line2D([], [], marker="D", c=INK, ls="", ms=4, label="Refinement on"),
    ]
    f.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.785, 0.518),
        fontsize=8,
        columnspacing=0.8,
        handletextpad=0.35,
    )

    title(f, 4, 72, "C  MEG typing")
    a = ax(f, 21, 24, 59, 40)
    for typ, color in [("permuted", GRAY), ("aligned", TEAL)]:
        means = panels["C"][typ]["saved_means_percent"]
        rows = panels["C"][typ]["participant_values_percent"]
        for row in rows:
            a.plot([0, 1], row, c=color, lw=0.5, alpha=0.27)
        a.plot([0, 1], means, "D-", c=color, ms=4, lw=1.4)
        for x, y in enumerate(means):
            a.annotate(
                f"{y:.2f}",
                (x, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                color=color,
            )
    a.set_xticks([0, 1], ["Language-model\nscore off", "Language-model\nscore on"])
    a.set(xlim=(-0.25, 1.25), ylim=(15, 90), ylabel="Character error (%)")
    grid(a)
    title(f, 104, 72, "D  Language-model score gain")
    a = ax(f, 125, 24, 34, 40)
    for y, (key, color) in enumerate(
        [("lm_gain_aligned", TEAL), ("lm_gain_permuted", GRAY), ("interaction", PURPLE)]
    ):
        values = panels["D"][key]["participant_values_pp"]
        mean = panels["D"][key]["mean_pp"]
        ci = panels["D"][key]["ci95_pp"]
        cloud(a, values, y, mean, color)
        a.plot(ci, [y, y], c=color, lw=2.1, zorder=4)
        a.scatter(mean, y, s=28, marker="D", c=color, zorder=5)
        a.text(
            1.02,
            y - 0.3,
            f"{mean:+.2f}",
            transform=a.get_yaxis_transform(),
            ha="left",
            va="center",
            color=color,
            fontsize=8,
        )
    a.set_yticks(range(3), ["Matched", "Mismatched", "Difference\nof gains"])
    a.set(ylim=(2.6, -0.6), xlim=(-7, 12), xlabel="Error reduction\n(percentage points)")
    a.axvline(0, c=GRAY, lw=0.7, ls="--")
    grid(a, "x")
    handles = [
        Line2D([], [], c=TEAL, marker="o", ls="", ms=4, label="Matched recording"),
        Line2D([], [], c=GRAY, marker="o", ls="", ms=4, label="Mismatched recording"),
    ]
    f.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        fontsize=8,
    )
    save_pdf(f, output_pdf)
