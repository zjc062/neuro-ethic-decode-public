"""Draw the THINGS-EEG2 image panels in Figure 1 and Supplementary Figure S2."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image

if __package__:
    from .figure_sources import dataset_url, load_settings
else:
    from figure_sources import dataset_url, load_settings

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


def read_stimulus_image(source, image_name):
    """Decode the stimulus in the format specified by its dataset filename."""
    file_format = {".jpg": "JPEG", ".png": "PNG"}[Path(image_name).suffix.lower()]
    with Image.open(source, formats=[file_format]) as image:
        return image.convert("RGB")


def _image_paths(stimuli):
    return {
        record[role]["path"]
        for record in stimuli["records"]
        for role in ("original", "edited")
    }


def download_images(data_dir, assets_dir):
    """Fetch the 21 gallery images selected for the manuscript."""
    stimuli = _load(data_dir, "stimuli.json")
    gallery = _gallery_root(assets_dir)
    dataset = load_settings("things_eeg2/edited_images")["dataset"]
    base_url = dataset_url(dataset["repository"], dataset["revision"])
    for relative in sorted(_image_paths(stimuli)):
        path = gallery / relative
        if path.is_file():
            read_stimulus_image(path, relative)
            continue
        with urlopen(f"{base_url}/{relative}", timeout=60) as response:
            content = response.read()
        read_stimulus_image(io.BytesIO(content), relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(content)
            temporary = Path(stream.name)
        temporary.replace(path)
    return gallery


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


def _score_axes_style(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#D8DADD", lw=0.5)
    ax.tick_params(length=2.5, pad=2, colors=INK, labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#D8DADD")
        ax.spines[side].set_linewidth(0.65)


def _preference_panel(ax, data):
    categories = data["categories"]
    x = np.arange(len(categories))
    offsets = np.linspace(-0.105, 0.105, len(data["participant_ids"]))
    for field, mean_key, dx, color, outline in [
        ("mismatched_percent", "pairing_control", -0.19, NEUTRAL, GRAY),
        ("matched_percent", "aligned", 0.19, BLUE, INK),
    ]:
        mean = data["equal_participant_mean_percent"][mean_key]
        ax.bar(x + dx, mean, width=0.32, color=color, edgecolor="none", zorder=2)
        for xi, values in zip(x, np.asarray(data[field]).T, strict=True):
            ax.scatter(
                xi + dx + offsets,
                values,
                s=9,
                facecolor="white",
                edgecolor=outline,
                linewidth=0.55,
                zorder=4,
            )
    ax.axhline(50, color=GRAY, ls=(0, (3, 3)), lw=0.65, zorder=3)
    ax.set(
        ylim=(0, 90),
        xlim=(-0.55, 3.55),
        ylabel="Original preferred (%)",
        yticks=[0, 25, 50, 75],
        xticks=x,
        xticklabels=[c.capitalize() for c in categories],
    )
    _score_axes_style(ax, "y")
    ax.tick_params(axis="x", length=0, labelsize=6.7)


def _baseline_panel(ax, data):
    categories = list(data["mismatched_eeg"])
    no_eeg = {r["category"]: r for r in data["no_eeg"]["rows"]}
    for y, category in enumerate(categories):
        results = data["mismatched_eeg"][category]
        points = results["gain_percentage_points"]
        jitter = ((np.arange(len(points)) * 0.61803398875) % 1 - 0.5) * 0.32
        ax.scatter(points, y - 0.2 + jitter, s=4, c=STEEL, alpha=0.48, lw=0)
        ax.scatter(
            results["saved_mean_percentage_points"],
            y - 0.2,
            marker="D",
            facecolor=BLUE,
            edgecolor="white",
            lw=0.4,
            s=19,
            zorder=4,
        )
        row = no_eeg[category]
        center = row["mean"] * 100
        lower, upper = np.asarray(row["ci95"]) * 100
        ax.errorbar(
            center,
            y + 0.23,
            xerr=[[center - lower], [upper - center]],
            fmt="s",
            ms=3.6,
            mfc="white",
            mec=INK,
            mew=0.8,
            ecolor=INK,
            lw=0.8,
            capsize=2,
            capthick=0.7,
            zorder=5,
        )
    ax.axvline(0, ls=(0, (3, 3)), lw=0.65, c=GRAY)
    ax.set(
        ylim=(3.60, -0.60),
        xlim=(-105, 105),
        xlabel="Matched EEG - baseline\n(percentage points)",
        yticks=range(len(categories)),
        yticklabels=[c.capitalize() for c in categories],
        xticks=[-100, 0, 100],
    )
    _score_axes_style(ax, "x")


def draw_main_scores(fig, data_dir):
    """Draw D and E in the axes rectangles of the original manuscript, in PDF points."""
    scores = _load(data_dir, "scores.json")
    width, height = fig.get_size_inches() * 72
    with plt.rc_context(
        {"font.family": "Liberation Sans", "axes.labelcolor": INK, "axes.labelsize": 7.5}
    ):
        for left, right, draw, values in [
            (29.84646, 236.77559, _preference_panel, scores["participant_preference"]),
            (359.00906, 506.41064, _baseline_panel, scores["baseline_contrasts"]),
        ]:
            top, bottom = 283.91159, 391.62814
            ax = fig.add_axes(
                [
                    left / width,
                    1 - bottom / height,
                    (right - left) / width,
                    (bottom - top) / height,
                ]
            )
            draw(ax, values)


def render_s02(data_dir, output_pdf, assets_dir):
    """Use the manuscript artwork for A–E and plot F from the participant-by-image scores."""
    from .manuscript_artwork import save_with_manuscript_panels

    data = _load(data_dir, "scores.json")["participant_image_gain"]
    gains = np.asarray(data["gain_percentage_points"])
    subjects = data["participant_ids"]
    images = [int(i) for i in data["concept_ids"]]
    artwork = Path(__file__).resolve().parents[2] / "results/figures/figure_S02.pdf"
    with (
        pymupdf.open(artwork) as manuscript,
        plt.rc_context(
            {
                "font.family": "Liberation Sans",
                "font.size": 7.5,
                "xtick.labelsize": 7,
                "ytick.labelsize": 7,
                "axes.labelcolor": INK,
                "axes.edgecolor": "#DFE6E9",
                "axes.linewidth": 0.65,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "pdf.fonttype": 42,
                "savefig.dpi": 300,
            }
        ),
    ):
        page = manuscript[0].rect
        fig = plt.figure(figsize=(page.width / 72, page.height / 72))
        try:
            # Positions in points on the manuscript page (Matplotlib origin at bottom left).
            bottom = (page.height - 367.01) / page.height
            height = 79.20 / page.height
            ax = fig.add_axes([41.13 / page.width, bottom, 408.24 / page.width, height])
            cmap = LinearSegmentedColormap.from_list(
                "eeg_gain", [ORANGE, "#FBFAF8", BLUE]
            )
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
            ax.tick_params(length=2, pad=2)
            cax = fig.add_axes([457.77 / page.width, bottom, 5.10 / page.width, height])
            colorbar = fig.colorbar(matrix, cax=cax, ticks=[-100, 0, 100])
            colorbar.ax.tick_params(length=2, pad=2, labelsize=6.5)
            # A–E, the F heading and the units above the color bar are manuscript artwork.
            titles_and_examples = pymupdf.Rect(0, 0, page.width, 283)
            save_with_manuscript_panels(fig, output_pdf, manuscript, titles_and_examples)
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
