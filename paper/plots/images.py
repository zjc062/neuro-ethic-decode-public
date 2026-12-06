"""Draw the THINGS-EEG2 image panels in Figure 1 and Supplementary Figure S2."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from PIL import Image

BLUE = "#14658A"
STEEL = "#6F9BB1"
GRAY = "#66757E"
NEUTRAL = "#B6BEC0"
INK = "#263945"
ORANGE = "#BD6338"


def _load(data_dir, filename):
    return json.loads((Path(data_dir) / "images" / filename).read_text(encoding="utf-8"))


def _gallery_root(assets_dir):
    if assets_dir is None:
        return None
    assets_dir = Path(assets_dir)
    if (assets_dir / "data/images").is_dir():
        return assets_dir
    return assets_dir / "eeg_editbench"


def _files(stimuli):
    return {
        record[role]["path"]: record[role]["sha256"]
        for record in stimuli["records"]
        for role in ("original", "edited")
    }


def download_images(data_dir, assets_dir):
    """Fetch only the 21 selected gallery files, checking their recorded hashes."""
    stimuli = _load(data_dir, "stimuli.json")
    gallery = _gallery_root(assets_dir)
    base_url = f"https://huggingface.co/datasets/{stimuli['repository']}/resolve/{stimuli['revision']}"
    for relative, expected in _files(stimuli).items():
        path = gallery / relative
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        if path.exists():
            raise ValueError(f"Existing file differs from the recorded stimulus: {path}")
        with urlopen(f"{base_url}/{relative}", timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(
                f"Downloaded file differs from the recorded stimulus: {relative}"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(content)
            temporary = Path(stream.name)
        temporary.replace(path)
    return gallery


def _gallery(stimuli, assets_dir):
    """Use the complete verified stimulus set, or render the saved edit descriptions."""
    root = _gallery_root(assets_dir)
    if root is None or not (root / "data/images").is_dir():
        return None
    for relative, expected in _files(stimuli).items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing selected EEG-EditBench image: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Image differs from the recorded EEG-EditBench stimulus: {path}"
            )
    return root


def _records(stimuli, ids):
    by_id = {r["record_id"]: r for r in stimuli["records"]}
    return [by_id[key] for key in ids]


def _with_heading(fig, slot, title):
    rows = slot.subgridspec(2, 1, height_ratios=[0.13, 0.87], hspace=0.04)
    heading = fig.add_subplot(rows[0])
    heading.set_axis_off()
    heading.text(0, 0.5, title, va="center", weight="bold", fontsize=9, color=INK)
    return rows[1]


def _stimulus(ax, root, record, role, label=None):
    if root is None:
        text = (
            record["raw_concept"].replace("_", " ")
            if role == "original"
            else record["display_label"]
        )
        ax.text(0.5, 0.5, fill(text, 12), ha="center", va="center", fontsize=7, color=INK)
    else:
        with Image.open(root / record[role]["path"]) as image:
            ax.imshow(np.asarray(image.convert("RGB")))
    if label:
        ax.set_title(label, fontsize=7.5, pad=2)
    ax.set_axis_off()


def _carrier_panel(fig, slot, stimuli, gallery):
    records = _records(stimuli, stimuli["main_example_ids"])
    title = "C   Viewed image and four intended edits"
    if gallery is None:
        title += " (stimulus descriptions)"
    body = _with_heading(fig, slot, title)
    columns = body.subgridspec(1, 5, wspace=0.08)
    _stimulus(fig.add_subplot(columns[0]), gallery, records[0], "original", "Viewed")
    for column, record in enumerate(records, start=1):
        _stimulus(
            fig.add_subplot(columns[column]),
            gallery,
            record,
            "edited",
            record["edit_type"].capitalize(),
        )


def _preference_panel(ax, data):
    categories = data["categories"]
    x = np.arange(len(categories))
    offsets = np.linspace(-0.105, 0.105, len(data["participant_ids"]))
    for field, mean_key, dx, color, label in [
        ("mismatched_percent", "pairing_control", -0.19, NEUTRAL, "Mismatched EEG"),
        ("matched_percent", "aligned", 0.19, BLUE, "Matched EEG"),
    ]:
        mean = data["equal_participant_mean_percent"][mean_key]
        ax.bar(x + dx, mean, width=0.32, color=color, label=label, zorder=2)
        for xi, values in zip(x, np.asarray(data[field]).T):
            ax.scatter(
                xi + dx + offsets,
                values,
                s=11,
                facecolor="white",
                edgecolor=INK,
                linewidth=0.5,
                zorder=4,
            )
    ax.axhline(50, color=GRAY, ls=(0, (3, 3)), lw=0.8, zorder=3)
    ax.set(ylim=(0, 92), xlim=(-0.55, 3.55), ylabel="Original preferred (%)")
    ax.set_yticks([0, 25, 50, 75])
    ax.set_xticks(x, [c.capitalize() for c in categories], rotation=12)
    ax.tick_params(labelsize=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    return ax.get_legend_handles_labels()[0]


def _baseline_panel(ax, data):
    categories = list(data["mismatched_eeg"])
    no_eeg = {r["category"]: r for r in data["no_eeg"]["rows"]}
    for y, category in enumerate(categories):
        results = data["mismatched_eeg"][category]
        points = results["gain_percentage_points"]
        jitter = ((np.arange(len(points)) * 0.61803398875) % 1 - 0.5) * 0.32
        ax.scatter(points, y - 0.2 + jitter, s=5, c=STEEL, alpha=0.45, lw=0)
        ax.scatter(
            results["saved_mean_percentage_points"], y - 0.2, marker="D", c=BLUE, s=19
        )
        row = no_eeg[category]
        center = row["mean"] * 100
        lower, upper = np.asarray(row["ci95"]) * 100
        ax.errorbar(
            center,
            y + 0.23,
            xerr=[[center - lower], [upper - center]],
            fmt="s",
            color=INK,
            mfc="white",
            ms=4,
            lw=0.8,
            capsize=2,
        )
    ax.axvline(0, ls="--", lw=0.7, c=GRAY)
    ax.set(
        ylim=(3.65, -0.65),
        xlim=(-105, 105),
        xlabel="Matched EEG minus baseline (percentage points)",
    )
    ax.set_yticks(range(len(categories)), [c.capitalize() for c in categories])
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(7.5)
    handles = [
        Line2D([], [], marker="D", color=BLUE, ls="", ms=4, label="Mismatched EEG"),
        Line2D(
            [],
            [],
            marker="s",
            color=INK,
            mfc="white",
            ms=4,
            lw=0.8,
            label="No EEG (95% interval)",
        ),
    ]
    return handles


def draw_main(fig, slots, data_dir, assets_dir):
    """Draw Figure 1C–E into three SubplotSpecs on the supplied figure."""
    scores = _load(data_dir, "scores.json")
    stimuli = _load(data_dir, "stimuli.json")
    _carrier_panel(fig, slots[0], stimuli, _gallery(stimuli, assets_dir))
    for slot, title, plot, data in [
        (
            slots[1],
            "D   Original image scored above its edit",
            _preference_panel,
            scores["participant_preference"],
        ),
        (
            slots[2],
            "E   Matched EEG minus each baseline",
            _baseline_panel,
            scores["baseline_contrasts"],
        ),
    ]:
        body = _with_heading(fig, slot, title)
        layout = body.subgridspec(2, 1, height_ratios=[0.13, 0.87], hspace=0.05)
        legend = fig.add_subplot(layout[0])
        legend.set_axis_off()
        handles = plot(fig.add_subplot(layout[1]), data)
        legend.legend(
            handles=handles,
            loc="center",
            ncol=2,
            fontsize=6.8,
            frameon=False,
            handlelength=1,
        )


def _schematic(fig, slot, stimuli, gallery):
    row = _records(stimuli, [stimuli["schematic"]["example_record"]])[0]
    body = _with_heading(
        fig, slot, "A   Does the recording distinguish the viewed image from its edit?"
    )
    cols = body.subgridspec(
        1, 7, wspace=0.12, width_ratios=[1, 0.16, 1.2, 0.16, 1.55, 1, 1]
    )
    _stimulus(fig.add_subplot(cols[0]), gallery, row, "original", "Viewed")
    count = stimuli["schematic"]["recordings"]
    for col, text in [
        (2, f"Average {count} EEG\nrecordings"),
        (
            4,
            "Correct if the cosine score\nis higher for the original;\nties count as incorrect",
        ),
    ]:
        ax = fig.add_subplot(cols[col])
        ax.set_axis_off()
        ax.text(
            0.50,
            0.50,
            text,
            ha="center",
            va="center",
            fontsize=7.5,
            color=INK,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#EEF3F4",
                "edgecolor": "#BDC9CD",
            },
        )
    for col in [1, 3]:
        ax = fig.add_subplot(cols[col])
        ax.set_axis_off()
        ax.text(0.5, 0.5, "→", ha="center", va="center", fontsize=13, color=GRAY)
    _stimulus(fig.add_subplot(cols[5]), gallery, row, "original", "Original")
    _stimulus(fig.add_subplot(cols[6]), gallery, row, "edited", "Edited")


def _example_pairs(fig, slot, records, gallery):
    body = _with_heading(
        fig,
        slot,
        "B–E   Original and edited stimuli"
        + (" (descriptions)" if gallery is None else ""),
    )
    columns = body.subgridspec(1, 4, wspace=0.12)
    for i, category in enumerate(["attribute", "background", "removal", "replacement"]):
        pairs = [r for r in records if r["edit_type"] == category]
        panel = _with_heading(fig, columns[i], f"{'BCDE'[i]}   {category.capitalize()}")
        rows = panel.subgridspec(2, 1, hspace=0.12)
        for row_idx, record in enumerate(pairs):
            grid = rows[row_idx].subgridspec(
                2, 2, height_ratios=[0.8, 0.2], wspace=0.08, hspace=0.05
            )
            for col, role in enumerate(["original", "edited"]):
                name = role.capitalize() if row_idx == 0 else None
                _stimulus(fig.add_subplot(grid[0, col]), gallery, record, role, name)
            axis = fig.add_subplot(grid[1, :])
            axis.set_axis_off()
            text = (
                record["display_label"]
                if gallery is not None
                else f"Concept {record['concept_id']}"
            )
            axis.text(0.5, 0.5, text, va="center", ha="center", fontsize=7, color=INK)


def render_s02(data_dir, output_pdf, assets_dir):
    """Draw the comparison design, eight stimulus pairs and the 10 × 200 gain matrix."""
    scores = _load(data_dir, "scores.json")
    stimuli = _load(data_dir, "stimuli.json")
    gallery = _gallery(stimuli, assets_dir)
    fig = plt.figure(figsize=(8.0, 6.6), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12)
    try:
        layout = fig.add_gridspec(3, 1, height_ratios=[1.15, 2.8, 1.5])
        _schematic(fig, layout[0], stimuli, gallery)
        _example_pairs(
            fig, layout[1], _records(stimuli, stimuli["additional_example_ids"]), gallery
        )
        slot = _with_heading(
            fig,
            layout[2],
            "F   Matched minus mismatched EEG across participants and images",
        )
        grid = slot.subgridspec(1, 2, width_ratios=[1, 0.028], wspace=0.05)
        ax = fig.add_subplot(grid[0])
        data = scores["participant_image_gain"]
        gains = np.asarray(data["gain_percentage_points"])
        subjects = data["participant_ids"]
        images = [int(i) for i in data["concept_ids"]]
        cmap = LinearSegmentedColormap.from_list("eeg_gain", [ORANGE, "#FBFAF8", BLUE])
        matrix = ax.imshow(
            gains,
            interpolation="nearest",
            aspect="auto",
            cmap=cmap,
            norm=TwoSlopeNorm(vcenter=0, vmin=-100, vmax=100),
            extent=(
                images[0] - 0.5,
                images[-1] + 0.5,
                subjects[-1] + 0.5,
                subjects[0] - 0.5,
            ),
        )
        ax.set(
            xticks=[1, 50, 100, 150, 200],
            yticks=[1, 5, 10],
            xlabel="Source image",
            ylabel="Participant",
        )
        colorbar = fig.colorbar(
            matrix, cax=fig.add_subplot(grid[1]), ticks=[-100, 0, 100]
        )
        colorbar.set_label("Percentage points", fontsize=8)
        fig.savefig(output_pdf, format="pdf")
    finally:
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Download the 21 EEG-EditBench files used in manuscript figures."
    )
    cli.add_argument("--download-images", type=Path, metavar="ASSET_DIR", required=True)
    args = cli.parse_args()
    result_dir = Path(__file__).resolve().parents[2] / "results" / "figure_data"
    print(
        f"Selected EEG-EditBench files: {download_images(result_dir, args.download_images)}"
    )
