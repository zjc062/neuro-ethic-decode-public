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
from PIL import Image

INK = "#263946"
GRAY = "#526775"
TEAL = "#087e83"
RUST = "#aa4931"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#a4b2b8",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
}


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


def _images(assets_dir, entries):
    if assets_dir is None:
        return []
    paths = []
    for entry in entries:
        roots = [Path(assets_dir) / "things_eeg2", Path(assets_dir)]
        path = next(
            (
                root / entry["image_key"]
                for root in roots
                if (root / entry["image_key"]).is_file()
            ),
            None,
        )
        if path is None:
            return []
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unexpected image for {entry['stimulus_id']} at {path}")
        paths.append(path)
    return paths


def _title(ax, letter, label, x=0):
    ax.set_title(f"{letter}   {label}", x=x, loc="left", fontweight="bold", pad=8)


def _photo(ax, path):
    with Image.open(path) as image:
        ax.imshow(image.convert("RGB"))
    ax.set_axis_off()


def _speech_examples(ax, letter, heading, examples):
    ax.set_axis_off()
    _title(ax, letter, heading)
    for top, example in zip((0.92, 0.41), examples):
        aligned = example["aligned"]
        rows = [
            (label, [item[key] or "—" for item in aligned], key)
            for label, key in (("5-gram", "before"), ("+ OPT", "after"))
        ]
        # One decoder hypothesis in each selected example matched every reference word.
        for _, words, key in rows:
            if example["saved_transition_counts"][f"{key}_errors"] == 0:
                phrase = " ".join(words)
                if (
                    hashlib.sha256(phrase.encode()).hexdigest()
                    == example["reference_sha256"]
                ):
                    reference_words = words
                    break
        else:
            raise ValueError(
                f"No verified error-free hypothesis for {example['sample_id']}"
            )
        rows.insert(0, ("Reference", reference_words, None))
        widths = [
            1 + max(len(word) for word in column)
            for column in zip(*(row[1] for row in rows))
        ]
        edges = 0.20 + 0.80 * np.r_[0, np.cumsum(widths)] / sum(widths)
        for index, (label, words, key) in enumerate(rows):
            y = top - index * 0.145
            ax.text(0, y, label, fontsize=7, va="center", color=GRAY)
            for i, (word, item) in enumerate(zip(words, aligned)):
                color = INK
                if key and item["before"] != item["after"]:
                    color = TEAL if item[f"{key}_op"] == "M" else RUST
                ax.text(
                    (edges[i] + edges[i + 1]) / 2,
                    y,
                    word,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=color,
                )


def _word_changes(ax, data):
    _title(ax, "C", "Word errors removed and added", x=-0.26)
    for y, (removed, added) in enumerate(zip(data["removed"], data["introduced"])):
        ax.barh(y, -removed, height=0.40, color=TEAL)
        ax.barh(y, added, height=0.40, color=RUST)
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
        xticks=[-100, -50, 0],
        xlim=(-165, 48),
        ylim=(1.65, -0.65),
        xlabel="Change in word errors",
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def _participant_ratios(ax, letter, title, record, ylabel, color, yticks):
    _title(ax, letter, title, x=-0.18)
    for x, row in enumerate(record["values"]):
        ratios = np.array(row["participant_ratios"])
        ax.bar(x, 100 * row["pooled_ratio"], width=0.66, color=color, alpha=0.58)
        ax.scatter(
            x + np.linspace(-0.21, 0.21, len(ratios)),
            100 * ratios,
            facecolor="white",
            edgecolor=INK,
            linewidth=0.55,
            s=11,
            zorder=3,
        )
    ax.set(
        xticks=range(len(record["values"])),
        xticklabels=[row["repeats"] for row in record["values"]],
        xlim=(-0.55, len(record["values"]) - 0.45),
        xlabel="Recordings averaged",
        ylabel=ylabel,
        yticks=yticks,
        ylim=(0, max(max(row["participant_ratios"]) for row in record["values"]) * 112),
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e6e8", lw=0.55)


def _retained_photos(ax, letter, title, example, photos):
    ax.set_axis_off()
    _title(ax, letter, title)
    target, choice = example["target"], example["candidates"][0]
    for i, (kind, entry) in enumerate((("Viewed", target), ("Selected", choice))):
        x = 0.22 + i * 0.55
        ax.text(x, 0.98, kind, color=GRAY, ha="center", va="top", fontsize=7.5)
        _photo(ax.inset_axes([x - 0.20, 0.33, 0.40, 0.50]), photos[i])
        ax.text(
            x,
            0.26,
            entry["label"].capitalize(),
            ha="center",
            va="center",
        )
    arrow_y = 0.58
    ax.annotate(
        "",
        xy=(0.585, arrow_y),
        xytext=(0.415, arrow_y),
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.8},
    )
    color = TEAL if example["correct"] else RUST
    ax.text(
        0.50,
        0.12,
        f"Score {choice['score']:.3f} > cutoff {example['threshold']:.3f}",
        color=color,
        ha="center",
        va="center",
        fontsize=7.5,
    )
    if example["condition"] == "absent":
        ax.text(
            0.50,
            0.01,
            "Same four recordings as F",
            color=GRAY,
            ha="center",
            fontsize=7,
        )


def _retained_table(ax, examples):
    ax.set_axis_off()
    ax.set_title("Retained EEG image predictions", loc="left", fontweight="bold", pad=6)
    columns = [0.0, 0.055, 0.24, 0.46, 0.62, 0.74, 0.88]
    for x, label in zip(
        columns,
        [
            "",
            "Viewed image",
            "In candidate list?",
            "Selected",
            "Score",
            "Cutoff",
            "Outcome",
        ],
    ):
        ax.text(x, 0.90, label, fontsize=7.3, color=GRAY, va="center")
    ax.axhline(0.80, color="#d9e2e4", lw=0.65)
    for y, (letter, example) in zip([0.65, 0.40, 0.15], examples.items()):
        top = example["candidates"][0]
        fields = [
            letter,
            example["target"]["label"].capitalize(),
            "Yes" if example["condition"] == "present" else "No",
            top["label"].capitalize(),
            f"{top['score']:.3f}",
            f"{example['threshold']:.3f}",
            "Correct" if example["correct"] else "Wrong",
        ]
        for x, value in zip(columns, fields):
            ax.text(x, y, value, va="center", fontweight="bold" if x == 0 else "normal")


def render_03(data_dir, output_pdf, assets_dir=None):
    """Draw both speech comparisons and the observed EEG retention outcomes."""
    panels = _panels(data_dir)
    examples = {letter: panels[letter] for letter in "FGH"}
    photos = {
        letter: _images(assets_dir, [example["target"], example["candidates"][0]])
        for letter, example in examples.items()
    }
    show_photos = all(photos.values())
    with rc_context(STYLE):
        fig = plt.figure(figsize=(7.35, 5.5 if show_photos else 4.95))
        top = fig.add_gridspec(
            1, 2, left=0.045, right=0.98, bottom=0.735, top=0.932, wspace=0.12
        )
        for i, (letter, heading) in enumerate(
            (
                ("A", "Words corrected by rescoring"),
                ("B", "Correct words changed by rescoring"),
            )
        ):
            _speech_examples(fig.add_subplot(top[i]), letter, heading, panels[letter])
        fig.text(
            0.045,
            0.69,
            "Among changed words, teal marks a match, rust an error and a dash an omitted word.",
            color=GRAY,
            fontsize=7.2,
        )
        middle = fig.add_gridspec(
            1,
            3,
            left=0.135,
            right=0.975,
            top=0.595,
            bottom=0.425,
            width_ratios=[1.5, 1, 1],
            wspace=0.65,
        )
        _word_changes(fig.add_subplot(middle[0]), panels["C"])
        _participant_ratios(
            fig.add_subplot(middle[1]),
            "D",
            "Correct among retained",
            panels["K"],
            "Correct (% of\nretained predictions)",
            TEAL,
            [0, 10, 20],
        )
        _participant_ratios(
            fig.add_subplot(middle[2]),
            "E",
            "Target absent",
            panels["L"],
            "Retained (% of\nabsent predictions)",
            RUST,
            [0, 5, 10, 15],
        )
        fig.text(
            0.045,
            0.301,
            f"Across {panels['D']['n']} utterances, errors fell from {panels['C']['before']} to {panels['C']['after']}. "
            "In D–E, bars pool ten participants and dots show individual results.",
            color=GRAY,
            fontsize=7.2,
        )
        if show_photos:
            bottom = fig.add_gridspec(
                1, 3, left=0.045, right=0.985, top=0.232, bottom=0.018, wspace=0.12
            )
            titles = ("Retained and correct", "Viewed image absent", "Retained but wrong")
            for slot, letter, title in zip(bottom, examples, titles):
                _retained_photos(
                    fig.add_subplot(slot), letter, title, examples[letter], photos[letter]
                )
        else:
            _retained_table(fig.add_axes((0.045, 0.071, 0.91, 0.155)), examples)
            fig.text(
                0.045,
                0.025,
                "F and G use the same four recordings from participant 1.",
                fontsize=7.2,
                color=GRAY,
            )
        fig.savefig(output_pdf)
        plt.close(fig)


def _wer(ax, data):
    _title(ax, "A", "Word error rate (%)")
    values = np.array(data["word_error_percent"])
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.add_patch(
                plt.Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=("#e2f0ee", "#f4e6df")[i],
                    edgecolor="white",
                )
            )
            ax.text(j, i, f"{value:.2f}", ha="center", va="center")
    ax.set(
        xlim=(-0.5, 1.5),
        ylim=(1.5, -0.5),
        yticks=[0, 1],
        yticklabels=["Matched", "Mismatched"],
        xticks=[0, 1],
        xticklabels=["Before", "After"],
        xlabel="Language-model rescoring",
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _rejected_example(ax, example, photos):
    ax.set_axis_off()
    _title(ax, "D", f"Image selection from {example['repeats']} averaged EEG recordings")
    target = example["target"]
    candidates = example["candidates"]

    def label(x, y, text, **kwargs):
        ax.text(x, y, text, ha="center", va="center", **kwargs)

    for x, heading in [
        (0.075, "Viewed"),
        (0.39, "Top 3 of 199 candidates"),
        (0.72, "Top score vs. cutoff"),
        (0.92, "Decision"),
    ]:
        label(x, 0.92, heading, color=GRAY, fontsize=7.5)
    if photos:
        _photo(ax.inset_axes((0.015, 0.28, 0.12, 0.51)), photos[0])
        label(0.075, 0.13, target["label"].capitalize(), fontsize=7)
        for x, candidate, photo in zip((0.23, 0.38, 0.53), candidates, photos[1:]):
            _photo(ax.inset_axes((x - 0.05, 0.34, 0.10, 0.45)), photo)
            label(x, 0.22, candidate["label"].capitalize(), fontsize=7)
            label(x, 0.06, f"{candidate['score']:.3f}", fontsize=7)
    else:
        label(0.075, 0.43, target["label"].capitalize())
        for y, candidate in zip((0.675, 0.425, 0.175), candidates):
            ax.text(
                0.255,
                y,
                f"{candidate['rank']}. {candidate['label'].capitalize()}",
                va="center",
            )
            label(0.53, y, f"{candidate['score']:.3f}")
    score = candidates[0]["score"]
    sign = "<" if score < example["threshold"] else "≥"
    label(0.72, 0.43, f"{score:.3f} {sign} {example['threshold']:.3f}")
    label(
        0.92, 0.43, "Retained" if example["retained"] else "Withheld", fontweight="bold"
    )
    ax.annotate(
        "",
        xy=(0.864, 0.43),
        xytext=(0.796, 0.43),
        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.8},
    )


def render_s04(data_dir, output_pdf, assets_dir=None):
    """Draw word error rates, retrieval and retention, and the rejected query."""
    panels = _panels(data_dir)
    with rc_context(STYLE):
        query = panels["E"]
        photos = _images(assets_dir, [query["target"], *query["candidates"]])
        fig = plt.figure(figsize=(7.35, 3.85 if photos else 3.65))
        top = fig.add_gridspec(
            1, 3, left=0.115, right=0.975, top=0.875, bottom=0.572, wspace=0.78
        )
        _wer(fig.add_subplot(top[0]), panels["D"])
        _participant_ratios(
            fig.add_subplot(top[1]),
            "B",
            "Unfiltered retrieval",
            panels["I"],
            "Correct (% of\nall predictions)",
            TEAL,
            [0, 5, 10],
        )
        _participant_ratios(
            fig.add_subplot(top[2]),
            "C",
            "Correct and retained",
            panels["J"],
            "Correct and retained (%\nof present predictions)",
            TEAL,
            [0, 0.5, 1, 1.5],
        )
        fig.text(
            0.045,
            0.371,
            f"A: {panels['D']['n']} utterances, {panels['D']['reference_words']:,} reference words.   "
            "B: 200 candidates.   C: 199 candidates.   Bars pool ten participants; dots show individuals.",
            color=GRAY,
            fontsize=7.1,
        )
        _rejected_example(fig.add_axes((0.045, 0.045, 0.915, 0.225)), query, photos)
        fig.savefig(output_pdf)
        plt.close(fig)
