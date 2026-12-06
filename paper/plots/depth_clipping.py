"""Draw S21 (depth-electrode features) and S22 (EEG clipping) from saved results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK = "#253847"
TEAL = "#167c86"
PARTICIPANT_COLORS = [TEAL, "#db8c36", "#7c65a8", "#ba5a70", "#598c4d", "#659bb4"]
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
}
ARM_LABELS = {
    "full": "Full\nmagnitude",
    "magnitude": "Full\nmagnitude",
    "temporal_mean": "Time mean",
    "temporal_residual": "Time residual",
    "lower_half": "0-72 Hz",
    "upper_half": "76-148 Hz",
    "complex": "Real +\nimaginary",
    "joint": "Combined",
}
CLIPPING_ARMS = ("full", "retained", "residual")


def render_s21(data_dir: Path, output_pdf: Path, assets_dir: Path | None = None) -> None:
    """Plot AUROC for each participant and the saved equal-participant means."""
    panels = json.loads((data_dir / "depth_clipping/s21_depth_auroc.json").read_text())
    rows = [
        ("M03_temporal", "time"),
        ("M03_frequency", "frequency"),
        ("M03_phase", "input features"),
    ]
    tasks = [("word_part_speech", "Word class"), ("speech", "Speech")]
    # A participant has the same line color in both tasks and all three comparisons.
    subjects = panels["M03_temporal/word_part_speech"]["participant_order"]
    palette = dict(zip(subjects, PARTICIPANT_COLORS, strict=True))
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 2, figsize=(170 / 25.4, 176 / 25.4))
        fig.subplots_adjust(
            left=0.115, right=0.96, top=0.93, bottom=0.14, hspace=0.67, wspace=0.28
        )
        for row, (family, heading) in enumerate(rows):
            for column, (task, task_name) in enumerate(tasks):
                ax = axes[row, column]
                panel = panels[f"{family}/{task}"]
                observed = panel["participant_auroc"]
                means = panel["saved_equal_participant_mean_auroc"]
                xs = range(len(panel["arms"]))
                for subject, values in zip(
                    panel["participant_order"], observed, strict=True
                ):
                    ax.plot(
                        xs,
                        values,
                        color=palette[subject],
                        alpha=0.66,
                        lw=0.85,
                        marker="o",
                        ms=3,
                        zorder=2,
                    )
                ax.plot(xs, means, color=INK, lw=1.7, marker="D", ms=4.3, zorder=4)
                for x, mean in enumerate(means):
                    ax.text(
                        x,
                        max(values[x] for values in observed) + 0.022,
                        f"{mean:.3f}",
                        fontsize=8.1,
                        ha="center",
                        va="bottom",
                        color=INK,
                    )
                ax.axhline(0.5, color="#8b99a1", lw=0.7, ls=(0, (2, 2)), zorder=1)
                if (row, column) == (1, 1):
                    ax.text(
                        0.98,
                        0.505,
                        "Chance",
                        transform=ax.get_yaxis_transform(),
                        fontsize=8.1,
                        color="#687a86",
                        ha="right",
                        va="bottom",
                    )
                ax.set_xlim(-0.30, 2.30)
                ax.set_ylim(0.35, 1.065)
                ax.set_yticks([0.4, 0.6, 0.8, 1.0])
                ax.set_xticks(xs, [ARM_LABELS[arm] for arm in panel["arms"]])
                ax.tick_params(length=3, width=0.65, pad=3)
                ax.grid(axis="y", color="#e8edef", lw=0.65)
                ax.set_axisbelow(True)
                letter = "ABCDEF"[row * 2 + column]
                ax.set_title(
                    f"{letter}  {task_name}: {heading}",
                    loc="left",
                    fontsize=8.8,
                    weight="bold",
                    pad=10,
                )
        fig.text(
            0.025,
            0.55,
            "Area under the receiver operating characteristic curve",
            rotation=90,
            va="center",
            ha="center",
            fontsize=8.3,
        )
        handles = [
            Line2D([], [], color=c, marker="o", ms=3.5, lw=0.9, label=str(person))
            for person, c in palette.items()
        ]
        handles.append(
            Line2D([], [], color=INK, marker="D", lw=1.5, ms=4.2, label="Mean")
        )
        fig.legend(
            handles=handles,
            title="Participant",
            title_fontsize=8.3,
            fontsize=8.3,
            loc="lower center",
            bbox_to_anchor=(0.53, 0.019),
            ncol=len(handles),
            frameon=False,
            handlelength=1.5,
            columnspacing=1.0,
        )
        fig.savefig(output_pdf, dpi=300, facecolor="white")
        plt.close(fig)


def _draw_metric(fig, data, index, metric, scale, title, ylabel, limits):
    ax = fig.add_axes([[0.11, 0.61][index], 0.58, 0.345, 0.265])
    for person in data["participants"]:
        values = [person["metrics"][arm][metric] * scale for arm in CLIPPING_ARMS]
        ax.plot(
            range(3),
            values,
            color="#98adb5",
            alpha=0.6,
            lw=0.8,
            marker="o",
            ms=2.7,
            zorder=2,
        )
    means = [data["equal_person"][arm][metric] * scale for arm in CLIPPING_ARMS]
    ax.plot(range(3), means, color=TEAL, lw=1.8, marker="D", ms=4.5, zorder=4)
    for x, mean in enumerate(means):
        ax.annotate(
            f"{mean:.2f}" if metric == "top1" else f"{mean:.3f}",
            (x, mean),
            xytext=(0, 9),
            textcoords="offset points",
            fontsize=8.1,
            color=TEAL,
            ha="center",
            zorder=5,
        )
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(*limits)
    ax.set_xticks(range(3), ["Unclipped", "Clipped", "Zero input"])
    ax.set_ylabel(ylabel, labelpad=5)
    ax.set_title(title, loc="left", fontsize=8.8, weight="bold", pad=10)
    ax.grid(axis="y", color="#e7edef", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.65, pad=3)


def _draw_count_table(fig, people):
    fig.text(
        0.035,
        0.465,
        "C  Correct / total test windows for every participant",
        fontsize=8.8,
        weight="bold",
    )
    columns = [0.06, 0.37, 0.65, 0.93]
    rows_per_block = (len(people) + 1) // 2
    for block in range(2):
        ax = fig.add_axes([0.035 + block * 0.50, 0.085, 0.43, 0.335])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(rows_per_block + 0.7, -0.9)
        for x, label in zip(
            columns, ["Participant", "Unclipped", "Clipped", "Zero input"]
        ):
            ax.text(
                x, -0.45, label, ha="center", va="center", fontsize=8.1, weight="bold"
            )
        ax.axhline(0.12, color="#adbdc6", lw=0.7)
        start = block * rows_per_block
        for row, person in enumerate(people[start : start + rows_per_block]):
            y = row + 0.7
            ax.text(
                columns[0],
                y,
                str(start + row + 1),
                ha="center",
                va="center",
                fontsize=8.3,
            )
            for x, arm in zip(columns[1:], CLIPPING_ARMS):
                count = person["metrics"][arm]["correct_top1"]
                if count:
                    ax.add_patch(
                        Rectangle(
                            (x - 0.12, y - 0.37),
                            0.24,
                            0.74,
                            facecolor="#e3f0f1",
                            edgecolor="none",
                        )
                    )
                ax.text(
                    x,
                    y,
                    f"{count} / {person['queries']}",
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color=TEAL if count else INK,
                    weight="bold" if count else "normal",
                )
            ax.axhline(y + 0.48, color="#e8edef", lw=0.55)
    queries = sum(p["queries"] for p in people)
    correct = [
        sum(p["metrics"][arm]["correct_top1"] for p in people) for arm in CLIPPING_ARMS
    ]
    totals = ", ".join(f"{count}/{queries}" for count in correct)
    fig.text(
        0.035,
        0.041,
        f"Pooled totals (unclipped / clipped / zero input):  {totals}.",
        fontsize=8.3,
    )


def render_s22(data_dir: Path, output_pdf: Path, assets_dir: Path | None = None) -> None:
    """Draw the clipping comparisons, query counts and measured input identity."""
    data = json.loads((data_dir / "depth_clipping/s22_clipping.json").read_text())
    people = data["participants"]
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig = plt.figure(figsize=(170 / 25.4, 170 / 25.4))
        unchanged = all(p["full_retained_TEST_inputs_identical"] for p in people)
        heading = (
            "No test values were clipped" if unchanged else "Clipping of held-out inputs"
        )
        fig.text(0.035, 0.965, heading, fontsize=9, weight="bold")
        zero_count = sum(p["residual_TEST_tensor_zero"] for p in people)
        coverage = (
            f"all {zero_count}"
            if zero_count == len(people)
            else f"{zero_count} of {len(people)}"
        )
        fig.text(
            0.035,
            0.938,
            f"Removed-component test input is zero for {coverage} participants.",
            fontsize=8.3,
        )
        _draw_metric(
            fig,
            data,
            0,
            "top1",
            100,
            "A  Top-1 accuracy",
            "Top-1 accuracy (%)",
            (-0.6, 31),
        )
        _draw_metric(
            fig,
            data,
            1,
            "mrr",
            1,
            "B  Mean reciprocal rank",
            "Mean reciprocal rank",
            (-0.006, 0.33),
        )
        fig.text(
            0.11,
            0.515,
            "Thin lines: participants.  Diamonds: equal-participant means.",
            fontsize=8.3,
            color="#5f7380",
        )
        _draw_count_table(fig, people)
        fig.savefig(output_pdf, dpi=300, facecolor="white")
        plt.close(fig)
