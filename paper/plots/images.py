"""Draw the THINGS-EEG2 image panels in Figure 1 and Supplementary Figure S2."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from PIL import Image

BLUE = "#315F80"
STEEL = "#6F91AA"
GRAY = "#87949D"
NEUTRAL = "#C4C7C9"
INK = "#213442"
ORANGE = "#B47750"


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


def _example_scores(data_dir):
    """Read the matched four-recording decisions in participant order."""
    scores = {}
    with (Path(data_dir) / "images/example_scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            scores.setdefault(row["record_id"], {})[int(row["subject"])] = int(
                row["original_preferred"]
            )
    return scores


def export_example_scores(data_dir, runs_dir, stream):
    """Extract the prespecified four-repeat matched queries from the run outputs."""
    wanted = {r["record_id"] for r in _load(data_dir, "stimuli.json")["records"]}
    participants = _load(data_dir, "scores.json")["participant_preference"][
        "participant_ids"
    ]
    rows = []
    for subject in participants:
        path = runs_dir / f"sub-{subject:02d}/contrastive/comparisons.csv"
        with path.open(newline="") as source:
            selected = [
                row
                for row in csv.DictReader(source)
                if row["model"] == "contrastive"
                and row["variant"] == "aligned"
                and row["repeats"] == "4"
                and row["record_id"] in wanted
            ]
        if len(selected) != len(wanted) or {r["record_id"] for r in selected} != wanted:
            raise ValueError(
                f"Expected one four-recording query per selected edit in {path}"
            )
        for row in selected:
            if int(row["subject"]) != subject or int(row["original_preferred"]) != (
                float(row["margin"]) > 0
            ):
                raise ValueError(
                    f"Inconsistent participant or preference for {row['record_id']} in {path}"
                )
        rows.extend(selected)
    writer = csv.DictWriter(
        stream,
        ["subject", "query_id", "record_id", "original_preferred", "margin"],
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)


def _with_heading(fig, slot, title):
    rows = slot.subgridspec(2, 1, height_ratios=[0.13, 0.87], hspace=0.04)
    heading = fig.add_subplot(rows[0])
    heading.set_axis_off()
    heading.text(0, 0.5, title, va="center", weight="bold", fontsize=9, color=INK)
    return rows[1]


def _stimulus(ax, root, record, role, label=None):
    with Image.open(root / record[role]["path"]) as image:
        ax.imshow(np.asarray(image.convert("RGB")))
    if label:
        ax.set_title(label, fontsize=7.5, pad=2)
    ax.set_axis_off()


def _carrier_panel(fig, slot, stimuli, gallery, data_dir):
    records = _records(stimuli, stimuli["main_example_ids"])
    if gallery is None:
        observed = _example_scores(data_dir)
        concept = records[0]["raw_concept"].replace("_", " ").capitalize()
        ax = fig.add_subplot(slot)
        ax.set(xlim=(0, len(records)), ylim=(0, 1))
        ax.set_axis_off()
        ax.text(
            0,
            0.88,
            f"C   {concept}: participants whose EEG decoder ranked the original higher",
            fontsize=9,
            weight="bold",
            color=INK,
            va="center",
        )
        for index, record in enumerate(records):
            decisions = observed[record["record_id"]].values()
            x = index + 0.5
            ax.text(
                x,
                0.60,
                record["edit_type"].capitalize(),
                fontsize=7.5,
                color=INK,
                ha="center",
                va="center",
                weight="bold",
            )
            ax.text(
                x,
                0.39,
                record["display_label"],
                fontsize=7,
                color=INK,
                ha="center",
                va="center",
            )
            ax.text(
                x,
                0.15,
                f"{sum(decisions)} / {len(decisions)}",
                fontsize=9,
                color=BLUE,
                ha="center",
                va="center",
                weight="bold",
            )
        return
    layout = slot.subgridspec(
        3, 5, height_ratios=[0.15, 0.13, 0.72], hspace=0, wspace=0.08
    )
    heading = fig.add_subplot(layout[0, :])
    heading.set_axis_off()
    heading.text(
        0,
        0.55,
        "C   One viewed image, four intended edits",
        va="center",
        fontsize=9,
        weight="bold",
        color=INK,
    )
    for col, record in enumerate([records[0], *records]):
        label = fig.add_subplot(layout[1, col])
        label.set_axis_off()
        label.text(
            0.5,
            0.5,
            "Viewed" if col == 0 else record["edit_type"].capitalize(),
            va="center",
            ha="center",
            fontsize=7.5,
            color=INK,
        )
        _stimulus(
            fig.add_subplot(layout[2, col]),
            gallery,
            record,
            "original" if col == 0 else "edited",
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
    ax.set_xticks(x, [c.capitalize() for c in categories])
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
        xlabel="Gain (percentage points)",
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


def draw_main(fig, slots, data_dir, gallery):
    """Draw Figure 1C–E with verified photos or recorded per-edit decisions."""
    scores = _load(data_dir, "scores.json")
    stimuli = _load(data_dir, "stimuli.json")
    _carrier_panel(fig, slots[0], stimuli, gallery, data_dir)
    for slot, title, plot, data, left in [
        (
            slots[1],
            "D   Original image scored above its edit",
            _preference_panel,
            scores["participant_preference"],
            0.17,
        ),
        (
            slots[2],
            "E   Matched EEG minus each baseline",
            _baseline_panel,
            scores["baseline_contrasts"],
            0.24,
        ),
    ]:
        body = _with_heading(fig, slot, title)
        layout = body.subgridspec(2, 1, height_ratios=[0.13, 0.87], hspace=0.05)
        legend = fig.add_subplot(layout[0])
        legend.set_axis_off()
        chart = layout[1].subgridspec(
            2,
            3,
            width_ratios=[left, 0.97 - left, 0.03],
            height_ratios=[0.78, 0.22],
            hspace=0,
            wspace=0,
        )
        ax = fig.add_subplot(chart[0, 1])
        handles = plot(ax, data)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(NEUTRAL)
        ax.yaxis.label.set_size(7.5)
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
    count = stimuli["schematic"]["recordings"]
    if gallery is None:
        ax = fig.add_subplot(slot)
        ax.set_axis_off()
        ax.text(
            0,
            0.83,
            "A   Can EEG distinguish the viewed image from an edit?",
            color=INK,
            fontsize=9,
            weight="bold",
            transform=ax.transAxes,
        )
        ax.text(
            0,
            0.28,
            f"Average {count} EEG recordings per viewed image. Score the original and its edit by cosine similarity.\n"
            "Count a win when the original scores higher; ties count as incorrect.",
            color=INK,
            fontsize=8,
            va="center",
            linespacing=1.4,
            transform=ax.transAxes,
        )
        return
    body = _with_heading(
        fig, slot, "A   Does the recording distinguish the viewed image from its edit?"
    )
    cols = body.subgridspec(
        1, 7, wspace=0.12, width_ratios=[1, 0.16, 1.2, 0.16, 1.55, 1, 1]
    )
    _stimulus(fig.add_subplot(cols[0]), gallery, row, "original", "Viewed")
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
    columns = slot.subgridspec(1, 4, wspace=0.12)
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
            axis.text(
                0.5,
                0.5,
                record["display_label"],
                va="center",
                ha="center",
                fontsize=7,
                color=INK,
            )


def _example_decisions(fig, slot, records, decisions, participants):
    """Show the actual matched EEG choice for each of the eight example edits."""
    ax = fig.add_subplot(slot)
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(len(records) + 0.55, -2.55))
    ax.text(
        0,
        -2.1,
        "B–E   Which participants’ EEG scores favored the viewed image?",
        fontsize=9,
        weight="bold",
        color=INK,
    )
    dot_x = np.linspace(0.63, 0.89, len(participants))
    for x, label in [
        (0, "Edit class"),
        (0.165, "Viewed"),
        (0.31, "Intended edit"),
        (dot_x[0], "Participant"),
        (0.93, "Wins"),
    ]:
        ax.text(x, -1.28, label, fontsize=7.5, weight="bold", color=INK)
    for x, participant in zip(dot_x, participants, strict=True):
        ax.text(x, -0.68, str(participant), color=INK, ha="center", fontsize=6.8)
    panel_ids = dict(
        zip(("attribute", "background", "removal", "replacement"), "BCDE", strict=True)
    )
    last_category = None
    for y, record in enumerate(records):
        category = record["edit_type"]
        if category != last_category:
            ax.axhline(y - 0.46, color="#D8E0E3", lw=0.6)
            ax.text(
                0,
                y,
                f"{panel_ids[category]}   {category.capitalize()}",
                fontsize=7.5,
                va="center",
                color=INK,
                weight="bold",
            )
        last_category = category
        ax.text(
            0.165,
            y,
            record["raw_concept"].replace("_", " ").capitalize(),
            fontsize=7.5,
            va="center",
            color=INK,
        )
        ax.text(0.31, y, record["display_label"], fontsize=7.5, va="center", color=INK)
        row = [decisions[record["record_id"]][p] for p in participants]
        ax.scatter(
            dot_x,
            np.full(len(row), y),
            facecolors=[BLUE if win else "white" for win in row],
            edgecolors=BLUE,
            linewidths=0.65,
            s=21,
        )
        ax.text(0.93, y, f"{sum(row)}/{len(row)}", fontsize=7.5, va="center", color=BLUE)
    ax.text(
        dot_x[0] - 0.01,
        len(records) + 0.10,
        "Filled = original scored higher",
        fontsize=7,
        color=INK,
    )


def render_s02(data_dir, output_pdf, assets_dir):
    """Draw the comparison design, eight stimulus pairs and the 10 × 200 gain matrix."""
    scores = _load(data_dir, "scores.json")
    stimuli = _load(data_dir, "stimuli.json")
    gallery = _gallery(stimuli, assets_dir)
    photos = gallery is not None
    fig = plt.figure(figsize=(8.0, 6.12 if photos else 5.35), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12)
    try:
        layout = fig.add_gridspec(
            3, 1, height_ratios=[1.15, 2.8, 1.5] if photos else [0.50, 2.2, 1.58]
        )
        _schematic(fig, layout[0], stimuli, gallery)
        records = _records(stimuli, stimuli["additional_example_ids"])
        if photos:
            _example_pairs(fig, layout[1], records, gallery)
        else:
            _example_decisions(
                fig,
                layout[1],
                records,
                _example_scores(data_dir),
                scores["participant_image_gain"]["participant_ids"],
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
    cli = argparse.ArgumentParser(description="Prepare EEG-EditBench figure inputs.")
    actions = cli.add_mutually_exclusive_group(required=True)
    actions.add_argument("--download-images", type=Path, metavar="ASSET_DIR")
    actions.add_argument(
        "--export-example-scores",
        type=Path,
        metavar="RUN_DIR",
        help="Write the selected edit-comparison CSV to standard output.",
    )
    args = cli.parse_args()
    result_dir = Path(__file__).resolve().parents[2] / "results" / "figure_data"
    if args.export_example_scores:
        export_example_scores(result_dir, args.export_example_scores, sys.stdout)
    else:
        print(
            f"Selected EEG-EditBench files: {download_images(result_dir, args.download_images)}"
        )
