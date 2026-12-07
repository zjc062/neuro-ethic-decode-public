"""Render PNAS Figure S5 from saved MindEye2, EEG and intracortical results."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

# Distances in millimeters on the accepted single-page layout.
W, H = 180.0, 249.0
INK, TEAL, GRAY, RUST = "#263B48", "#187A83", "#82949F", "#C3836E"
LIGHT, BLUE = "#98B5C2", "#176F83"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.edgecolor": "#DFE6E9",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


def clean(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DFE6E9", lw=0.55)
    ax.tick_params(length=3, color=GRAY, pad=4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def axes(fig, x, top, width, height):
    return fig.add_axes([x / W, 1 - (top + height) / H, width / W, height / H])


def text(fig, x, y, value, **kwargs):
    return fig.text(
        x / W,
        1 - y / H,
        value,
        va="center",
        fontsize=kwargs.pop("fontsize", 7.5),
        color=kwargs.pop("color", INK),
        **kwargs,
    )


def title(fig, x, y, letter, value):
    text(fig, x, y, letter, fontsize=9, fontweight="bold")
    text(fig, x + 5, y, value, fontsize=9)


def example_scores(fig, x, y, row):
    text(
        fig,
        x,
        y + 5,
        f"P{row['subject']} · NSD {row['nsd_image_id']} · CLIP gain rank "
        f"{row['clip_gain_rank_descending']:,}/1,000",
        fontsize=7,
    )
    measures = [
        ("clip_cosine", "CLIP"),
        ("pixel_correlation", "Pixel correlation"),
        ("ssim", "SSIM"),
    ]
    ax = axes(fig, x + 23, y + 12, 31, 16)
    text(fig, x + 66, y + 9, "○ 1 → ● 40 sessions", fontsize=7, ha="center")
    for index, (key, _) in enumerate(measures):
        one, forty = row[f"one_{key}"], row[f"forty_{key}"]
        ax.plot([one, forty], [index, index], lw=1.3, color=LIGHT)
        ax.scatter(one, index, s=18, facecolor="white", edgecolor=BLUE, zorder=3)
        ax.scatter(forty, index, s=10, color=BLUE, zorder=4)
        ax.text(
            1.39,
            index,
            f"{one:.3f} → {forty:.3f}",
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=7,
        )
    ax.set(
        xlim=(0, 1),
        xticks=[0, 0.5, 1],
        ylim=(2.5, -0.5),
        yticks=range(3),
        yticklabels=[label for _, label in measures],
        xlabel="Score",
    )
    clean(ax, "x")
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", pad=1, labelsize=6.5)
    ax.xaxis.labelpad = 0


def example_panels(fig, values, asset_dir):
    """Show the four chosen examples using their released images or saved scores."""
    headings = [
        "Flowers",
        "Elephants",
        "Small CLIP change" if asset_dir is None else "Small score change",
        "Lower score at 40 sessions",
    ]
    for i, (letter, heading) in enumerate(zip("ABCD", headings, strict=True)):
        x, y = 6 + 88 * (i % 2), 5 + 38 * (i // 2)
        panel = values[letter]
        row = panel["saved_values"]
        title(fig, x, y, letter, heading)
        if asset_dir is None:
            example_scores(fig, x, y, row)
        else:
            for j, (asset, label) in enumerate(
                zip(panel["assets"], ["Viewed", "~1 h model", "~40 h model"], strict=True)
            ):
                column = x + 27 * j
                text(fig, column + 12, y + 5, label, ha="center")
                path = asset_dir / asset["filename"]
                ax = axes(fig, column, y + 8, 24, 24)
                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                    if hashlib.sha256(rgb.tobytes()).hexdigest() != asset["rgb_sha256"]:
                        raise ValueError(
                            f"Image differs from the saved Figure S5 input: {path}"
                        )
                    ax.imshow(np.asarray(rgb))
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(["#DCE3E7", LIGHT, BLUE][j])
                    spine.set_linewidth(0.65)
            text(
                fig,
                x + 39,
                y + 35,
                f"CLIP similarity: {row['one_clip_cosine']:.3f} → {row['forty_clip_cosine']:.3f}",
                ha="center",
            )


def grouped_bars(fig, metrics):
    title(fig, 6, 82, "E", "Reconstruction scores across the three models")
    definitions = [
        ("clip_cosine", "CLIP similarity", "#315F80"),
        ("pixel_correlation", "Pixel correlation", "#7D9EAB"),
        ("ssim", "Structural similarity", "#C0CAD0"),
    ]
    handles = [Patch(fc=color, label=label) for _, label, color in definitions]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.53, 1 - 87 / H),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.5,
        columnspacing=1.8,
        fontsize=7.3,
    )
    ax = axes(fig, 17, 92, 155, 26)
    groups = np.arange(3)
    person_offsets = np.array([-0.055, -0.018, 0.018, 0.055])
    for i, (key, label, color) in enumerate(definitions):
        values = np.array(metrics[key]["values"])
        assert values.shape == (4, 3)
        means = metrics[key]["equal_participant_mean"]
        centers = groups + (i - 1) * 0.24
        ax.bar(centers, means, width=0.205, color=color, edgecolor="none", zorder=2)
        for j in range(3):
            ax.scatter(
                centers[j] + person_offsets,
                values[:, j],
                s=11,
                fc="white",
                ec=INK,
                lw=0.5,
                zorder=3,
            )
    ax.set(
        xlim=(-0.55, 2.55),
        ylim=(0, 0.8),
        yticks=[0, 0.2, 0.4, 0.6, 0.8],
        xticks=groups,
        xticklabels=[
            "1 session\nrefined",
            "40 sessions\nunrefined",
            "40 sessions\nrefined",
        ],
        ylabel="Score",
    )
    clean(ax, "y")
    ax.tick_params(length=2, pad=2, labelsize=7)


def contrast_with_fee_plot(fig, panel, subjects):
    title(fig, 6, 130, "F", "One to forty sessions: image changes and fees")
    for i, subject in enumerate(subjects):
        record = panel["image_change_histograms"][str(subject)]
        bins, frequencies = np.array(record["bin_edges"]), np.array(record["bin_counts"])
        negative = np.where(bins[1:] <= 1e-10, frequencies, 0)
        assert frequencies.sum() == 1000 and negative.sum() == record["lower"]
        ax = axes(fig, 24, 137 + 7.2 * i, 77, 6.2)
        ax.stairs(negative, bins, fill=True, fc=RUST, ec=RUST, lw=0.6, alpha=0.8)
        ax.stairs(
            frequencies - negative, bins, fill=True, fc=TEAL, ec=TEAL, lw=0.6, alpha=0.8
        )
        ax.axvline(0, lw=0.55, color=INK)
        ax.set(
            xlim=(-0.3, 0.55),
            ylim=(0, 150),
            xticks=[-0.2, 0, 0.2, 0.4] if i == 3 else [],
            yticks=[0, 100] if i == 0 else [],
        )
        ax.tick_params(length=2, pad=1.5, labelsize=6.5)
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#D9E1E5")
        text(fig, 12, 140.1 + 7.2 * i, f"P{subject}", fontsize=7, ha="center")
    text(fig, 99, 134.5, "Images / bin", ha="right", fontsize=6.5, color=GRAY)
    text(fig, 62.5, 172.5, "CLIP change (40 vs 1 session)", ha="center", fontsize=7)
    text(fig, 7, 177.5, "Scanner fee scenarios (USD 1,000)", fontsize=7)
    handles = [
        Line2D([], [], ls="", marker="o", ms=3.5, mfc="white", mec=INK, label="1 h"),
        Line2D([], [], ls="", marker="o", ms=3.5, mfc=INK, mec=INK, label="40 h"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.48, 1 - 177.5 / H),
        ncol=2,
        frameon=False,
        handlelength=0.8,
        handletextpad=0.3,
        columnspacing=0.6,
        fontsize=6.5,
    )
    fees = {
        (r["rate_category"], int(r["assumed_billable_hours"])): int(
            r["hypothetical_scanner_fee_usd"]
        )
        for r in panel["fee_scenarios"]
    }
    ax = axes(fig, 24, 182, 77, 9)
    for i, category in enumerate(["CMRR internal", "CMRR external"]):
        amounts = np.array([fees[category, 1], fees[category, 40]])
        ax.plot(amounts / 1000, [i, i], lw=0.9, color="#B6BFC5", zorder=1)
        ax.scatter(amounts[0] / 1000, i, s=15, fc="white", ec=INK, lw=0.8, zorder=3)
        ax.scatter(amounts[1] / 1000, i, s=15, fc=INK, ec=INK, lw=0.6, zorder=3)
        for j, value in enumerate(amounts):
            ax.annotate(
                f"${value:,}",
                (value / 1000, i),
                xytext=(3 if j == 0 else 0, 3),
                textcoords="offset points",
                ha="left" if j == 0 else "center",
                va="bottom",
                color=INK,
                fontsize=6.5,
            )
    ax.set(
        xlim=(0, 48),
        ylim=(1.6, -0.7),
        xticks=[0, 20, 40],
        yticks=[0, 1],
        yticklabels=["Internal", "External"],
    )
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=6.5)
    ax.tick_params(axis="x", length=2, pad=1.5, labelsize=6.5)


def retained_composition(fig, panel):
    title(fig, 113, 130, "G", "EEG: retained answers")
    handles = [Patch(fc=TEAL, label="Correct"), Patch(fc=RUST, label="Incorrect")]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.795, 1 - 136 / H),
        ncol=2,
        frameon=False,
        handlelength=0.8,
        handletextpad=0.4,
        columnspacing=0.9,
        fontsize=7,
    )
    ax = axes(fig, 126, 142, 47, 38)
    correct = np.array(panel["correct"])
    wrong = np.array(panel["incorrect"])
    total = correct + wrong
    assert np.array_equal(total, panel["total"])
    ax.bar(range(3), correct, color=TEAL, width=0.56, zorder=2)
    ax.bar(range(3), wrong, bottom=correct, color=RUST, width=0.56, zorder=2)
    for i, (a, b) in enumerate(zip(correct, wrong)):
        ax.text(i, a + b / 2, str(b), color="white", ha="center", va="center", fontsize=7)
        ax.annotate(
            str(a),
            (i - 0.28, a / 2),
            xytext=(-3, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=TEAL,
            fontsize=7,
        )
    ax.set(
        xlim=(-0.6, 2.5),
        ylim=(0, 600),
        yticks=[0, 200, 400, 600],
        xticks=range(3),
        xticklabels=[f"{r}\n({n:,})" for r, n in zip(panel["repeats"], panel["queries"])],
        ylabel="Retained count",
    )
    clean(ax, "y")
    ax.tick_params(length=2, pad=2, labelsize=7)
    text(fig, 149.5, 193, "Recordings/query (queries)", ha="center", fontsize=7)


def window_detail(fig, detail):
    title(fig, 6, 200, "H", "Intracortical word identification")
    text(fig, 126, 200, "Correct (%)", fontsize=7, ha="right")
    ax = axes(fig, 16, 211, 45, 28)
    shades = [INK, "#536D7A", "#849DA9", "#B4C4CC"]
    markers = ["o", "s", "^", "D"]
    text(fig, 36, 206, "Overall", ha="center", fontsize=7.5)
    windows = np.array(detail["windows_ms"])
    values = np.array(
        [p["overall_accuracy_percent_by_window"] for p in detail["participants"]]
    )
    assert detail["words"] == ["ban", "choice", "day", "feel", "kite", "though", "were"]
    label_y = [68.0, values[1, -1], 83.0, values[3, -1]]
    for i, participant in enumerate(detail["participants"]):
        ax.plot(windows, values[i], color=shades[i], marker=markers[i], ms=3, lw=1)
        ax.plot([500, 530], [values[i, -1], label_y[i]], color=shades[i], lw=0.5)
        ax.text(
            540,
            label_y[i],
            participant["participant"],
            fontsize=6.5,
            ha="left",
            va="center",
            color=INK,
        )
    ax.set(
        xlim=(60, 690),
        ylim=(0, 100),
        xticks=[100, 200, 500],
        yticks=[0, 50, 100],
        ylabel="Correct (%)",
    )
    clean(ax, "y")
    ax.tick_params(length=2, pad=2, labelsize=7)
    cmap = LinearSegmentedColormap.from_list(
        "word_accuracy", ["#F2F5F6", "#A8CDD0", "#307D88", "#153E59"]
    )
    for i, row in enumerate(detail["participants"]):
        x = 83 + 23 * i
        text(fig, x + 9.5, 206, row["participant"], ha="center", fontsize=7.5)
        ax = axes(fig, x, 211, 19, 28)
        data = np.array(row["accuracy_percent_word_by_window"])
        counts = np.array(row["correct_counts_word_by_window"])
        n = np.array(row["word_counts"])
        assert data.shape == (7, 3) and np.allclose(data, 100 * counts / n[:, None])
        assert np.allclose(100 * counts.sum(axis=0) / n.sum(), values[i])
        im = ax.imshow(
            data, cmap=cmap, vmin=0, vmax=100, interpolation="nearest", aspect="auto"
        )
        ax.set(
            xticks=range(3),
            xticklabels=windows,
            yticks=range(7),
            yticklabels=detail["words"] if i == 0 else [],
        )
        ax.tick_params(length=0, pad=2, labelsize=7 if i == 0 else 6.5)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.6)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(
        im, cax=axes(fig, 137, 199, 34, 1.5), orientation="horizontal", ticks=[0, 50, 100]
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, pad=1, length=1.5)
    text(fig, 100, 245, "Feature window (ms)", ha="center", fontsize=7)


def render_s05(data_dir, output_pdf, assets_dir=None):
    """Plot Supplementary Figure S5; optional source PNGs live in assets_dir/resources."""
    values = json.loads((Path(data_dir) / "resources" / "panel_values.json").read_text())
    archive = Path(assets_dir) / "resources" if assets_dir is not None else None
    gallery = archive if archive is not None and archive.is_dir() else None
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        try:
            example_panels(fig, values, gallery)
            grouped_bars(fig, values["E"])
            contrast_with_fee_plot(
                fig, values["F"], values["E"]["clip_cosine"]["participant_ids"]
            )
            retained_composition(fig, values["G"])
            window_detail(fig, values["H"])
            fig.savefig(output_pdf, facecolor="white")
        finally:
            plt.close(fig)
