"""Plot the manuscript's speech-rescoring and EEG image-selection results."""

import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rc_context
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

from .history import GRAY, GRID, INK, STYLE, TEAL, Panel
from .manuscript_artwork import embedded_images

RUST = "#c46b50"


def _panels(data_dir):
    return json.loads((Path(data_dir) / "observed_outputs" / "panels.json").read_text())


def fetch_assets(data_dir, assets_dir):
    """Fetch and verify the seven figure photos from the official Gifford test set."""
    panels = _panels(data_dir)
    entries = {
        item["image_key"]: item["sha256"]
        for panel in (panels[key] for key in "EFGH")
        for item in [panel["target"], *panel["candidates"]]
    }
    archive_url = "https://osf.io/download/znu7b/"
    archive_sha = "57ed472cd88f68ccf88e9ecbadf3da91ac222d8548684d5680be95bcf47ec14a"
    root = Path(assets_dir)
    destination = root if (root / "test_images").is_dir() else root / "things_eeg2"
    pending = {}
    for key, expected in entries.items():
        local = destination / key
        if local.is_file():
            if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected THINGS image at {local}")
        else:
            pending[key] = expected
    if not pending:
        return
    with urlopen(archive_url, timeout=90) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != archive_sha:
        raise ValueError(
            f"Unexpected content for the Gifford test images at {archive_url}"
        )
    with zipfile.ZipFile(io.BytesIO(archive)) as package:
        for key, expected in pending.items():
            image = package.read(key)
            if hashlib.sha256(image).hexdigest() != expected:
                raise ValueError(f"Unexpected image checksum in {archive_url} for {key}")
            local = destination / key
            local.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=local.parent, delete=False) as temporary:
                temporary.write(image)
            Path(temporary.name).replace(local)


# Each (filename, PDF object ID) identifies one placement in the manuscript.
# Even repeated photos can have distinct display rasters in the original PDF.
MANUSCRIPT_PHOTOS = {
    "F": [("gopher_09s.jpg", 37), ("gopher_09s.jpg", 38)],
    "G": [("gopher_09s.jpg", 39), ("lamb_01b.jpg", 40)],
    "H": [("beaver_04s.jpg", 41), ("gopher_09s.jpg", 42)],
    "E": [
        ("aircraft_carrier_06s.jpg", 28),
        ("balance_beam_04s.jpg", 29),
        ("boat_01b.jpg", 30),
        ("submarine_09s.jpg", 31),
    ],
}


def _images(figure, panel, assets_dir, entries):
    roots = [Path(assets_dir) / "things_eeg2", Path(assets_dir)] if assets_dir else []
    photos = []
    for entry, (original, xref) in zip(entries, MANUSCRIPT_PHOTOS[panel], strict=True):
        key = Path(entry["image_key"])
        path = next((root / key for root in roots if (root / key).is_file()), None)
        if path is None:
            if key.name != original:
                raise FileNotFoundError(f"Supply the stimulus {key} through --assets-dir")
            photos.extend(embedded_images(figure, [xref]))
        else:
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Unexpected image for {entry['stimulus_id']} at {path}")
            with Image.open(path) as image:
                photos.append(image.convert("RGB"))
    return photos


# The manuscript placed panels from one 180 × 204 mm plate on two final pages.
# Offsets translate the original top-left coordinates into the printed page.
def _plate(fig, dx_pt, dy_pt):
    return Panel(fig, dx_pt * 25.4 / 72, dy_pt * 25.4 / 72)


def _text(panel, x, y, label, **kwargs):
    return panel.text(x, y, label, va="center", color=kwargs.pop("color", INK), **kwargs)


def _heading(panel, x, y, letter, heading):
    _text(panel, x, y, letter, fontsize=9, weight="bold")
    # The final manuscript replaced G's title starting immediately after its letter.
    offset = 3.355 if letter == "G" else 5
    _text(panel, x + offset, y, heading, fontsize=9)


def _grid(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=0.55)
    ax.tick_params(length=3, color=GRAY, pad=4)


def _photo(panel, image, x, y, size, border=None):
    ax = panel.axis(x, y, size, size)
    ax.imshow(image)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(border is not None)
        if border:
            spine.set_color(border)
            spine.set_linewidth(1)


def _arrow(panel, x1, x2, y):
    panel.fig.add_artist(
        FancyArrowPatch(
            panel.point(x1, y),
            panel.point(x2, y),
            transform=panel.fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=7,
            lw=0.7,
            color=GRAY,
        )
    )


def _speech_examples(panel, x, letter, heading, examples):
    _heading(panel, x, 4, letter, heading)
    for i, example in enumerate(examples):
        before, after = (
            [item[key] or "—" for item in example["aligned"]]
            for key in ("before", "after")
        )
        # One hypothesis in each illustration matches the saved reference verbatim.
        for key, words in (("before", before), ("after", after)):
            if (
                example["saved_transition_counts"][f"{key}_errors"] == 0
                and hashlib.sha256(" ".join(words).encode()).hexdigest()
                == example["reference_sha256"]
            ):
                reference = words
                break
        else:
            raise ValueError(
                f"No verified error-free hypothesis for {example['sample_id']}"
            )
        rows = (reference, before, after)
        widths = [1 + max(map(len, column)) for column in zip(*rows)]
        edges = x + 18 + 62 * np.r_[0, np.cumsum(widths)] / sum(widths)
        for j, (label, words) in enumerate(zip(("Reference", "Before", "After"), rows)):
            y = 9 + i * 14 + j * 4
            _text(panel, x, y, label, color=GRAY, fontsize=7)
            for k, word in enumerate(words):
                color = INK
                if j and before[k] != after[k]:
                    color = TEAL if word == reference[k] else RUST
                _text(
                    panel,
                    (edges[k] + edges[k + 1]) / 2,
                    y,
                    word,
                    ha="center",
                    color=color,
                )


def _word_changes(panel, data, utterances):
    _heading(panel, 6, 36, "C", f"Word errors removed and added, {utterances} utterances")
    ax = panel.axis(32, 42, 55, 18)
    for y, (removed, added) in enumerate(zip(data["removed"], data["introduced"])):
        ax.barh(y, -removed, height=0.43, color=TEAL)
        ax.barh(y, added, height=0.43, color=RUST)
        ax.annotate(
            f"−{removed}",
            (-removed, y),
            (-3, 0),
            textcoords="offset points",
            ha="right",
            va="center",
        )
        ax.annotate(
            f"+{added}", (added, y), (3, 0), textcoords="offset points", va="center"
        )
    ax.axvline(0, lw=0.7, color=GRAY)
    ax.set(
        yticks=[0, 1],
        yticklabels=["Reference\nwords", "Insertions"],
        xticks=[-100, -50, 0, 50],
        xlim=(-145, 50),
        ylim=(1.6, -0.6),
        xlabel="Change in word errors",
    )
    _grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _participant_ratios(panel, x, letter, title, record, xlabel, ylabel, color, yticks):
    _heading(panel, x - 11, 157, letter, title)
    ax = panel.axis(x, 163, 28, 30)
    values = record["values"]
    for j, row in enumerate(values):
        ratios = np.array(row["participant_ratios"])
        ax.bar(j, 100 * row["pooled_ratio"], width=0.66, color=color, alpha=0.57)
        ax.scatter(
            j + np.linspace(-0.21, 0.21, len(ratios)),
            100 * ratios,
            facecolor="white",
            edgecolor=INK,
            linewidth=0.5,
            s=10,
            zorder=3,
        )
    ax.set(
        xlim=(-0.55, len(values) - 0.45),
        xticks=range(len(values)),
        xticklabels=[row["repeats"] for row in values],
        xlabel=xlabel,
        ylabel=ylabel,
        ylim=(0, max(max(row["participant_ratios"]) for row in values) * 112),
    )
    ax.set_yticks(yticks)
    _grid(ax, "y")
    ax.tick_params(length=2, pad=2, labelsize=7.5)


def _retained_photos(panel, x, letter, title, example, photos):
    _heading(panel, x, 103, letter, title)
    target, chosen = example["target"], example["candidates"][0]
    for j, (kind, entry) in enumerate((("Viewed", target), ("Selected", chosen))):
        center = x + 12.5 + 27 * j
        _text(panel, center, 108, kind, color=GRAY, ha="center")
        border = (TEAL if example["correct"] else RUST) if j else None
        _photo(panel, photos[j], center - 11.5, 111, 23, border=border)
        _text(panel, center, 137, entry["label"].capitalize(), ha="center")
    _arrow(panel, x + 24.5, x + 27.5, 122.5)
    _text(
        panel,
        x + 26,
        142,
        f"Score {chosen['score']:.3f} > cutoff {example['threshold']:.3f}",
        ha="center",
        fontsize=7,
    )
    if example["condition"] == "absent":
        _text(
            panel,
            x + 26,
            146,
            "Same four recordings as F",
            color=GRAY,
            ha="center",
            fontsize=7,
        )


def render_03(data_dir, output_pdf, assets_dir=None):
    """Rebuild Figure 3 on its manuscript page from speech and EEG results."""
    panels = _panels(data_dir)
    with rc_context(STYLE):
        fig = plt.figure(figsize=(180 / 25.4, 364.957458 / 72), dpi=150)
        speech = _plate(fig, -15.50787, -4.013672)
        _speech_examples(speech, 6, "A", "Words corrected by rescoring", panels["A"])
        _speech_examples(
            speech, 94, "B", "Correct words changed by rescoring", panels["B"]
        )
        _word_changes(_plate(fig, -15.50787, -1.736002), panels["C"], panels["D"]["n"])
        metrics = _plate(fig, 16.84579, -344.728152)
        _participant_ratios(
            metrics,
            103,
            "D",
            "Correct among retained",
            panels["K"],
            "Recordings averaged",
            "Correct\n(% of retained predictions)",
            TEAL,
            [0, 10, 20],
        )
        _participant_ratios(
            metrics,
            146,
            "E",
            "Viewed image absent",
            panels["L"],
            "Recordings averaged",
            "Retained\n(% of absent predictions)",
            RUST,
            [0, 5, 10, 15],
        )
        examples = _plate(fig, -15.50784, -53.696352)
        titles = [
            "Retained and correct",
            "Retained, viewed image absent",
            "Retained but wrong",
        ]
        for i, (letter, title) in enumerate(zip("FGH", titles)):
            case = panels[letter]
            photos = _images(
                "3", letter, assets_dir, [case["target"], case["candidates"][0]]
            )
            _retained_photos(examples, 6 + 58 * i, letter, title, case, photos)
        fig.savefig(output_pdf, dpi=300)
        plt.close(fig)


def _wer(panel, data):
    _heading(panel, 97, 36, "A", "Recording control: word error (%)")
    ax = panel.axis(127, 44, 42, 17)
    for i, row in enumerate(data["word_error_percent"]):
        for j, value in enumerate(row):
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=("#edf4f4", "#f7ede9")[i],
                    edgecolor="white",
                    lw=1.2,
                )
            )
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    ax.set(
        xlim=(-0.5, 1.5),
        ylim=(1.5, -0.5),
        yticks=[0, 1],
        yticklabels=["Matched", "Mismatched"],
        xticks=[0, 1],
        xticklabels=["Before", "After"],
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _text(panel, 148, 66, "Language-model rescoring", ha="center")


def _rejected_example(panel, case, photos):
    _heading(
        panel, 6, 71, "D", "Image selection: rank candidates, then apply a fixed cutoff"
    )
    _text(panel, 16, 76, "Viewed", ha="center")
    _photo(panel, photos[0], 8, 79, 16)
    _text(panel, 16, 98, case["target"]["label"].capitalize(), ha="center", fontsize=7)
    _arrow(panel, 26, 33, 87)
    ax = panel.axis(35, 80, 24, 14)
    ax.add_patch(Rectangle((0.08, 0.12), 0.84, 0.76, fc="#edf2f4", ec=GRAY, lw=0.6))
    ax.text(
        0.5,
        0.5,
        f"{case['repeats']} EEG\nrecordings",
        ha="center",
        va="center",
        color=INK,
    )
    ax.set_axis_off()
    _arrow(panel, 61, 69, 87)
    _text(panel, 89, 76, "Top 3 of 199", ha="center")
    candidates = case["candidates"]
    for j, candidate in enumerate(candidates):
        x = 72 + j * 12
        _photo(panel, photos[j + 1], x, 81, 10, border=INK if j == 0 else None)
        _text(panel, x + 5, 95, f"{candidate['score']:.3f}", ha="center", fontsize=7)
    _arrow(panel, 108, 116, 87)
    score = candidates[0]["score"]
    sign = "<" if score < case["threshold"] else "≥"
    _text(panel, 132, 82, f"Score {sign} cutoff", ha="center")
    _text(panel, 132, 88, f"{score:.3f} {sign} {case['threshold']:.3f}", ha="center")
    _arrow(panel, 147, 154, 87)
    _text(
        panel,
        165,
        87,
        "Retained" if case["retained"] else "Withheld",
        ha="center",
        color=GRAY,
    )


def render_s04(data_dir, output_pdf, assets_dir=None):
    """Rebuild Supplementary Figure 4 with its saved rejected EEG query."""
    panels = _panels(data_dir)
    with rc_context(STYLE):
        fig = plt.figure(figsize=(180 / 25.4, 224.660934 / 72), dpi=150)
        _wer(_plate(fig, -273.46064, -94.722326), panels["D"])
        metrics = _plate(fig, 260.62535, -437.714486)
        _participant_ratios(
            metrics,
            17,
            "B",
            "Retrieval",
            panels["I"],
            "Recordings / prediction",
            "Correct\n(% of all predictions)",
            TEAL,
            [0, 5, 10],
        )
        _participant_ratios(
            metrics,
            60,
            "C",
            "Correct and retained",
            panels["J"],
            "Recordings / prediction",
            "Correct and retained\n(% of present predictions)",
            TEAL,
            [0, 0.5, 1, 1.5],
        )
        query = panels["E"]
        photos = _images("S04", "E", assets_dir, [query["target"], *query["candidates"]])
        _rejected_example(_plate(fig, -15.50783, -57.339116), query, photos)
        fig.savefig(output_pdf, dpi=300)
        plt.close(fig)
