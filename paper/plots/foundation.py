"""Draw the manuscript's EEG benchmark comparisons from the released task scores."""

import csv

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TEAL = "#117c88"
PURPLE = "#8a5d9c"
INK = "#243746"
GRAY = "#72808b"
MODEL_GROUPS = (
    (("bendr", "biot", "cbramod", "luna", "labram", "reve"), TEAL, "o", -0.14),
    (
        (
            "atcnet",
            "bdtcn",
            "ctnet",
            "deep4net",
            "eegconformer",
            "eegnet",
            "shallow_fbcsp_net",
            "simpleconv_time_agg",
        ),
        PURPLE,
        "s",
        0.14,
    ),
)
TASK_LABELS = {
    "audiovisual_stimulus": "Audiovisual stimulus",
    "cvep": "cVEP",
    "ern": "ERN",
    "lrp": "LRP",
    "n170": "N170",
    "n2pc": "N2pc",
    "n400": "N400",
    "p3": "P3",
    "ssvep": "SSVEP",
    "dementia_diagnosis": "Dementia",
    "depression_diagnosis": "Depression",
    "parkinsons_diagnosis": "Parkinson's",
    "schizophrenia_diagnosis": "Schizophrenia",
}


def _rows(data_dir, filename):
    with (data_dir / "foundation" / filename).open(
        encoding="utf-8", newline=""
    ) as stream:
        return list(csv.DictReader(stream))


def _task_label(row):
    task = row["task"]
    label = TASK_LABELS.get(task, task.replace("_", " ").capitalize())
    if row["heldout_participants"] == "true":
        label += " *"
    if task == "psychopathology":
        label += "\n(7 classic models)"
    return label


def _style(font_size, axis_size):
    mpl.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.labelsize": axis_size,
            "xtick.labelsize": axis_size,
            "ytick.labelsize": axis_size,
            "text.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
        }
    )


def _legend_handles(size, classic_label, dummy_label):
    return [
        Line2D([], [], ls="", marker=marker, color=color, ms=marker_size, label=label)
        for marker, color, marker_size, label in (
            ("o", TEAL, size, "Foundation mean (6 models)"),
            ("s", PURPLE, size, classic_label),
            ("x", INK, 5, dummy_label),
        )
    ]


def _plot_task(ax, row, y, detail=False):
    for models, color, marker, offset in MODEL_GROUPS:
        points = [float(row[model]) for model in models if row[model]]
        ax.scatter(
            points,
            [y + offset] * len(points),
            color=color,
            marker=marker,
            s=8 if detail else 7,
            alpha=0.55 if detail else 0.6,
            linewidths=0,
        )
    foundation = float(row["foundation_mean"])
    classic = float(row["classic_mean"])
    ax.plot(
        [classic, foundation],
        [y, y],
        color="#b9c5cc" if detail else "#bbc7ce",
        lw=1.1 if detail else 0.9,
        zorder=1,
    )
    size = 22 if detail else 20
    ax.scatter(foundation, y, color=TEAL, s=size, zorder=4)
    ax.scatter(classic, y, color=PURPLE, marker="s", s=size, zorder=4)
    if row["dummy"]:
        ax.scatter(
            float(row["dummy"]),
            y,
            color=INK,
            marker="x",
            s=25 if detail else 22,
            linewidths=0.9 if detail else 0.85,
            zorder=3 if detail else 1,
        )


def _contrast(ax, row, y, detail=False):
    difference = float(row["normalized_difference"])
    ax.plot(
        [0, difference],
        [y, y],
        color="#c7d0d6" if detail else "#c5d0d7",
        lw=1.0 if detail else 0.9,
    )
    ax.scatter(
        difference, y, s=24 if detail else 21, color=TEAL if difference >= 0 else PURPLE
    )


def _contrast_axis(ax, zero_color):
    ax.set_yticks([])
    ax.set_xlim(-0.18, 0.44)
    ax.set_xticks([-0.1, 0, 0.2, 0.4], ["-0.1", "0", "0.2", "0.4"])
    ax.axvline(0, lw=0.8, color=zero_color)


def _detail_axis(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#aebbc3")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK, length=3)
    ax.grid(axis="x", color="#e6ebee", linewidth=0.6)
    ax.set_axisbelow(True)


@mpl.rc_context()
def render_s23(data_dir, output_pdf, assets_dir=None):
    """Draw classification scores for all 26 tasks in manuscript order."""
    rows = _rows(data_dir, "s23_task_scores.csv")
    _style(8.2, 8.3)
    plt.rcParams.update({"xtick.labelsize": 8.1, "ytick.labelsize": 8.2})
    fig = plt.figure(figsize=(170 / 25.4, 178 / 25.4))
    fig.text(0.035, 0.965, "All 26 classification tasks", fontsize=9, weight="bold")
    fig.legend(
        handles=_legend_handles(4.8, "Classic mean (8 models)", "Dummy (ignores EEG)"),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.948),
        ncol=3,
        frameon=False,
        fontsize=8.1,
        handletextpad=0.3,
        columnspacing=0.8,
        handlelength=0.8,
    )
    fig.text(
        0.035,
        0.895,
        "Small marks: individual models.   * Held-out participants.",
        fontsize=8.1,
        color="#667984",
    )
    left = fig.add_axes([0.33, 0.115, 0.355, 0.745])
    right = fig.add_axes([0.775, 0.115, 0.20, 0.745])
    for y, row in enumerate(rows):
        _plot_task(left, row, y)
        _contrast(right, row, y)
    for ax in (left, right):
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.grid(axis="x", color="#e8edef", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, pad=4)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#aab9c2")
    left.set_yticks(range(len(rows)), [_task_label(row) for row in rows])
    left.set_xlim(0, 100)
    left.set_xticks([0, 50, 100])
    left.set_xlabel("Balanced accuracy (%)", labelpad=5)
    _contrast_axis(right, "#7b8c97")
    right.set_xlabel("Foundation minus\nclassic (normalized)", labelpad=5)
    fig.savefig(output_pdf, dpi=300, facecolor="white")
    plt.close(fig)


@mpl.rc_context()
def render_s24(data_dir, output_pdf, assets_dir=None):
    """Draw the ten native-metric comparisons and the four stored sensitivity summaries."""
    rows = _rows(data_dir, "s24_task_scores.csv")
    sensitivity = _rows(data_dir, "s24_sensitivity.csv")
    _style(8, 8)
    plt.rcParams.update({"ytick.color": "#233744", "axes.linewidth": 0.6})
    fig = plt.figure(figsize=(170 / 25.4, 191 / 25.4))
    fig.text(
        0.035,
        0.968,
        "A  Task-specific scores and model-group differences",
        fontsize=9,
        weight="bold",
    )
    fig.legend(
        handles=_legend_handles(5, "Classic mean (7-8 models)", "Dummy"),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.95),
        ncol=3,
        frameon=False,
        fontsize=7.7,
        handletextpad=0.35,
        columnspacing=1.0,
    )
    fig.text(
        0.035,
        0.901,
        "Small marks: individual models.   * Held-out participants.",
        fontsize=7.6,
        color=GRAY,
    )
    fig.text(
        0.8525, 0.884, "Foundation minus classic", fontsize=7.6, ha="center", color=INK
    )
    metrics = [
        (
            "test/full_retrieval/top5_acc_subject-agg",
            0.655,
            0.21,
            "Top-5 retrieval (%)",
            100,
        ),
        ("test/f1_score_macro", 0.490, 0.09, "Macro F1", 1),
        ("test/pearsonr", 0.305, 0.12, "Pearson correlation", 1),
    ]
    for metric, bottom, height, label, maximum in metrics:
        group = [row for row in rows if row["metric"] == metric]
        left = fig.add_axes([0.30, bottom, 0.34, height])
        right = (
            fig.add_axes([0.75, bottom, 0.205, height])
            if group[0]["normalized_difference"]
            else None
        )
        for y, row in enumerate(group):
            _plot_task(left, row, y, detail=True)
            if right is not None:
                _contrast(right, row, y, detail=True)
        left.set_yticks(range(len(group)), [_task_label(row) for row in group])
        left.set_ylim(len(group) - 0.5, -0.5)
        left.set_xlim(-0.02 * maximum, maximum)
        left.set_xticks([0, maximum / 2, maximum])
        left.set_xlabel(label, labelpad=4)
        _detail_axis(left)
        if right is not None:
            right.set_ylim(left.get_ylim())
            _contrast_axis(right, GRAY)
            right.set_xlabel("Normalized\ndifference", labelpad=4)
            _detail_axis(right)
    fig.text(0.755, 0.410, "No normalized score", fontsize=8, weight="bold", va="top")
    fig.text(
        0.755,
        0.388,
        "No published Dummy\nscore for these\nthree tasks.",
        fontsize=8,
        va="top",
        linespacing=1.5,
        color=GRAY,
    )
    fig.text(
        0.035,
        0.228,
        "B  Mean normalized difference across tasks",
        fontsize=9,
        weight="bold",
    )
    summary_ax = fig.add_axes([0.47, 0.065, 0.285, 0.125])
    for y, row in enumerate(sensitivity):
        mean = float(row["mean"])
        summary_ax.scatter(mean, y, s=25, c=TEAL)
        summary_ax.text(
            1.07,
            y,
            f"{mean:+.4f}   {row['n_tasks']} tasks",
            transform=summary_ax.get_yaxis_transform(),
            va="center",
            fontsize=8,
        )
    summary_ax.set_yticks(range(len(sensitivity)), [row["label"] for row in sensitivity])
    summary_ax.set_ylim(len(sensitivity) - 0.5, -0.5)
    summary_ax.set_xlim(0, 0.10)
    summary_ax.set_xticks([0, 0.05, 0.10])
    summary_ax.set_xlabel("Normalized difference", labelpad=4)
    _detail_axis(summary_ax)
    fig.savefig(output_pdf, dpi=220, facecolor="white")
    plt.close(fig)
