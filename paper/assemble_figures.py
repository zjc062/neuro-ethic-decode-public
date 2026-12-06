"""Assemble the PNAS main and supplementary figures from their vector artwork.

Four accepted source figures provide the panels for main figures 1–3 and
supplementary figures S1–S4. The other twenty supplementary figures reuse
their source PDFs in publication order, including both pages of S12.
"""

import argparse
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

WIDTH = 510.2362204724  # 180 mm, the width of every source figure
MARGIN = 1.5  # white kept around the content of each panel, in points
ROW_GAP = 5.0  # space between rows, in addition to the margins
COL_GAP = 8.0  # smallest space allowed between panels in a row
LETTER_SIZE = 9.0
WHITE = (1.0, 1.0, 1.0)

SOURCES = {
    "recording": "fig02_prediction_uses.pdf",  # current Figure 1
    "images": "fig03_content.pdf",  # current Figure 2
    "history": "fig01_conditions.pdf",  # current Figure 3
    "outputs": "fig04_observed_outputs.pdf",  # current Figure 4
}

# PNAS supplementary figures S5 through S24, in publication order.
SUPPLEMENT_PDFS = (
    "fig05_resources.pdf",  # S5
    "supp_reader_history.pdf",  # S6
    "supp_fig02_context.pdf",  # S7
    "supp_fig05_history_candidates.pdf",  # S8
    "supp_reader_controls.pdf",  # S9
    "supp_fig03_alignment.pdf",  # S10
    "supp_fig04_output_interaction.pdf",  # S11
    "supp_fig12_examples.pdf",  # S12
    "supp_reader_selection.pdf",  # S13
    "supp_risk_coverage.pdf",  # S14
    "supp_fig16_pretraining_retrieval.pdf",  # S15
    "supp_fig06_timing.pdf",  # S16
    "supp_fig07_personal_data.pdf",  # S17
    "supp_fig07b_calibration_refresh.pdf",  # S18
    "supp_fig08_fmri_processing.pdf",  # S19
    "supp_fig09_eeg_processing.pdf",  # S20
    "supp_fig10_seeg_processing.pdf",  # S21
    "supp_fig09b_clipping.pdf",  # S22
    "supp_fig11_foundation.pdf",  # S23
    "supp_fig11b_foundation.pdf",  # S24
)

# Each figure is a list of rows, and each row a list of panels:
# (source, search box in source points (x0, y0, x1, y1), {old panel letter: new panel letter}).
# Letters not listed keep their old value.
FIGURES = {
    "fig1_recording": [
        [
            ("recording", (9.0, 90.0, 304.5, 233.0), {"B": "A"}),  # MEG character errors
            ("recording", (9.0, 311.0, 220.5, 434.0), {"E": "B"}),  # fMRI text similarity
        ],
        [
            ("images", (13.7, 97.5, 500.0, 208.0), {"B": "C"})
        ],  # one source image, four edits
        [
            (
                "images",
                (13.7, 372.0, 266.0, 536.0),
                {"G": "D"},
            ),  # preference for the original
            (
                "images",
                (268.0, 372.0, 505.0, 556.0),
                {"H": "E"},
            ),  # gain relative to baselines
        ],
    ],
    "fig2_supplied": [
        [("history", (16.5, 8.0, WIDTH, 103.0), {})],  # predictions under three histories
        [
            ("history", (16.5, 277.0, 212.0, 442.5), {"C": "B"}),  # current EEG added
            (
                "history",
                (282.0, 104.0, WIDTH, 278.0),
                {"B": "C"},
            ),  # accuracy across participants
        ],
        [
            (
                "history",
                (16.5, 442.5, WIDTH, 566.9),
                {"F": "D", "G": "E", "H": "F", "I": "G"},
            )
        ],
    ],
    "fig3_outputs": [
        [
            ("outputs", (13.7, 1.0, WIDTH, 92.0), {})
        ],  # speech: errors corrected and introduced
        [
            (
                "outputs",
                (13.7, 92.0, 266.0, 195.3),
                {},
            ),  # changes across 591 utterances (ends above the E heading)
            (
                "outputs",
                (254.0, 434.0, WIDTH, 578.2),
                {"K": "D", "L": "E"},
            ),  # retained, absent
        ],
        [
            ("outputs", (13.7, 282.0, WIDTH, 421.0), {})
        ],  # correct, absent and wrong retained
    ],
}

# SI Appendix Figures S1-S4: the panels of the current Figures 1-4 that the PNAS main figures do not use.
# A key "+A" adds the letter A to a panel that has none, on the baseline given in source points.
SI_FIGURES = {
    "figS1_recording": [
        [("recording", (9.0, 3.0, WIDTH, 92.5), {})],  # one typing example
        [("recording", (9.0, 245.5, WIDTH, 313.5), {"D": "B"})],  # story example
        [
            (
                "recording",
                (329.0, 92.5, WIDTH, 245.5),
                {},
            ),  # 190 sentences against two controls
            ("recording", (244.0, 313.5, WIDTH, 436.0), {"F": "D"}),  # story windows
        ],
        [
            ("recording", (6.5, 436.0, WIDTH, 552.7), {"G": "E", "H": "F", "I": "G"})
        ],  # encoding, with its heading and legend
    ],
    "figS2_content": [
        [("images", (10.0, 4.0, WIDTH, 97.3), {})],  # comparison design
        [
            (
                "images",
                (10.0, 208.5, WIDTH, 372.0),
                {"C": "B", "D": "C", "E": "D", "F": "E"},
            )
        ],  # eight more pairs
        [("images", (10.0, 556.0, WIDTH, 697.3), {"I": "F"})],  # per-image map
    ],
    "figS3_history": [
        [
            (
                "history",
                (10.0, 104.0, 282.0, 277.0),
                {"+A": 116.3},
            ),  # word-6 histories and predictions
            (
                "history",
                (213.0, 277.0, 369.0, 442.5),
                {"D": "B"},
            ),  # systems generating their own history
        ],
        [
            ("history", (369.0, 277.0, WIDTH, 442.5), {"E": "C"})
        ],  # log loss (axis title starts at x 369.3)
    ],
    "figS4_outputs": [
        [
            ("outputs", (268.0, 92.0, WIDTH, 195.3), {"D": "A"}),  # word error rates
            (
                "outputs",
                (10.0, 434.0, 254.0, 578.2),
                {"I": "B", "J": "C"},
            ),  # retrieval and correct retained yield
        ],
        [("outputs", (10.0, 195.3, WIDTH, 282.0), {"E": "D"})],  # one rejected prediction
    ],
}
LETTER_PAD = 12.0  # left space reserved for an added letter

# Exact source label, revised PNAS label and alignment for each main figure.
LABELS = {
    "fig1_recording": {
        "MEG character errors: 19 participants": (
            "Cued typing from MEG: character errors, 19 participants",
            "left",
        ),
        "fMRI text similarity: 3 participants": (
            "Story decoding from fMRI: 3 participants",
            "left",
        ),
        "Language model": ("Language model only", "right"),
        "One source image, four intended edits": (
            "Image comparisons from EEG: one viewed image and four edited versions",
            "left",
        ),
        "Preference for the original image": (
            "Original image scored above its edit",
            "left",
        ),
        "Gain relative to two baselines": ("Matched EEG minus each baseline", "left"),
        "No EEG (95% interval)": ("Mean-embedding baseline, no EEG", "left"),
    },
    "fig2_supplied": {
        "EEG word predictions under three histories": (
            "Word prediction from EEG under three word histories",
            "left",
        ),
        "Own generated history": ("Model-generated history", "left"),
        "Current EEG added; history fixed": ("Gain from adding the current EEG", "left"),
        "New lab (38)": ("Second lab (38)", "right"),
        "Accuracy across participants": ("Accuracy with each word history", "left"),
        "Own generated": ("Model-generated", "center"),
        "Intracortical word prediction: does training transfer across instructions?": (
            "Intracortical word decoding: trained under the same or the other instruction",
            "left",
        ),
        "Training vs test": ("Training instruction", "center"),
    },
    "fig3_outputs": {
        "Speech: errors corrected": ("Words corrected by rescoring", "left"),
        "Speech: errors introduced": ("Correct words changed by rescoring", "left"),
        "Changes across 591 utterances": (
            "Word errors removed and added, 591 utterances",
            "left",
        ),
        "Retained correctness": ("Correct among retained", "left"),
        "Target absent": ("Viewed image absent", "left"),
        "Correct, retained": ("Retained and correct", "left"),
        "Target absent from menu": ("Retained, viewed image absent", "left"),
        "Wrong, retained": ("Retained but wrong", "left"),
        "Recordings / prediction": ("Recordings averaged", "center"),
    },
}


def text_spans(page):
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"].strip():
                    yield dict(span, dir=line["dir"])


def label_edits(page, search, labels, font):
    """Reworded labels inside one panel's search box, in source points: (old text, old box, new text, start of
    the new baseline, box of the new text, span, rotation)."""
    import pymupdf as fitz

    box = fitz.Rect(search)
    edits = []
    for span in text_spans(page):
        old, rect = span["text"].strip(), fitz.Rect(span["bbox"])
        if old not in labels or not box.contains(rect):
            continue
        new, align = labels[old]
        raw = span[
            "text"
        ]  # keep the spaces around the old text, which set its gap from the panel letter
        new = raw[: len(raw) - len(raw.lstrip())] + new + raw[len(raw.rstrip()) :]
        length = font.text_length(new, fontsize=span["size"])
        x, y = span["origin"]
        if abs(span["dir"][1]) > 0.5:  # vertical text, running upwards from its origin
            start = fitz.Point(
                x,
                {
                    "left": rect.y1,
                    "right": rect.y0 + length,
                    "center": (rect.y0 + rect.y1 + length) / 2,
                }[align],
            )
            edits.append(
                (
                    old,
                    rect,
                    new,
                    start,
                    fitz.Rect(rect.x0, start.y - length, rect.x1, start.y),
                    span,
                    90,
                )
            )
        else:
            start = fitz.Point(
                {
                    "left": x,
                    "right": rect.x1 - length,
                    "center": (rect.x0 + rect.x1 - length) / 2,
                }[align],
                y,
            )
            edits.append(
                (
                    old,
                    rect,
                    new,
                    start,
                    fitz.Rect(start.x, rect.y0, start.x + length, rect.y1),
                    span,
                    0,
                )
            )
    return edits


def visible_boxes(page):
    """Boxes of everything that shows on the page: text, images, and drawn marks that are not white."""
    import pymupdf as fitz

    boxes = [("text", fitz.Rect(s["bbox"]), s["text"]) for s in text_spans(page)]
    boxes += [("image", fitz.Rect(info["bbox"]), "") for info in page.get_image_info()]
    page_area = page.rect.width * page.rect.height
    for d in page.get_drawings():
        rect = fitz.Rect(d["rect"])
        if rect.width * rect.height > 0.5 * page_area:
            continue  # the page background
        kind = d.get("type") or ""
        fill, color = d.get("fill"), d.get("color")
        filled = "f" in kind and fill is not None and tuple(fill[:3]) != WHITE
        stroked = (
            "s" in kind
            and color is not None
            and tuple(color[:3]) != WHITE
            and (d.get("width") or 0) > 0
        )
        if filled or stroked:
            boxes.append(("drawing", rect, ""))
    return boxes


def content_crop(boxes, search, label):
    """The box around the visible content inside the search box, plus MARGIN, kept within the search box."""
    import pymupdf as fitz

    box = fitz.Rect(search)
    union = None
    for kind, rect, text in boxes:
        if rect.x1 < box.x0 or rect.x0 > box.x1 or rect.y1 < box.y0 or rect.y0 > box.y1:
            continue
        if kind == "text" and not box.contains(rect):
            print(
                f"  warning, {label}: text {text!r} crosses the search box; a sliver of it would show"
            )
        part = fitz.Rect(
            max(rect.x0, box.x0),
            max(rect.y0, box.y0),
            min(rect.x1, box.x1),
            min(rect.y1, box.y1),
        )
        union = part if union is None else union | part
    if union is None:
        raise ValueError(
            f"{label}: the source artwork contains no panel in the expected area"
        )
    crop = fitz.Rect(
        union.x0 - MARGIN, union.y0 - MARGIN, union.x1 + MARGIN, union.y1 + MARGIN
    )
    return crop & box


def panel_letters(page):
    """Panel letters on a source page: single bold capitals set at the letter size."""
    return [
        s
        for s in text_spans(page)
        if len(s["text"].strip()) == 1
        and s["text"].strip().isupper()
        and "Bold" in s["font"]
        and abs(s["size"] - LETTER_SIZE) < 0.2
    ]


def rgb(color):
    return tuple(((color >> shift) & 255) / 255 for shift in (16, 8, 0))


def compose(name, rows, docs, boxes, letters, output_pdf, regular_font, bold_font):
    """Assemble the accepted panels at their original scale on a single PDF page."""
    import pymupdf as fitz

    placed = []  # (source, crop, x, y, relabel, pad, label edits)
    labels = LABELS.get(name, {})
    label_font = fitz.Font(fontfile=str(regular_font))
    y = 0.0
    for r, row in enumerate(rows):
        edits = [
            label_edits(docs[src][0], search, labels, label_font)
            for src, search, _ in row
        ]
        crops = []
        for (src, search, _), panel_edits in zip(row, edits):
            crop = content_crop(boxes[src], search, f"{name} row {r + 1}")
            for (
                edit
            ) in panel_edits:  # a longer label widens the crop within its search box
                new_box = edit[4]
                crop |= fitz.Rect(
                    new_box.x0 - MARGIN,
                    new_box.y0 - MARGIN,
                    new_box.x1 + MARGIN,
                    new_box.y1 + MARGIN,
                )
            crops.append(crop & fitz.Rect(search))
        pads = [
            LETTER_PAD if any(k.startswith("+") for k in relabel) else 0.0
            for _, _, relabel in row
        ]
        widths = [c.width + p for c, p in zip(crops, pads)]
        if len(row) == 1:
            xs = [0.0]
        else:
            gap = (WIDTH - sum(widths)) / (len(row) - 1)
            if gap < COL_GAP:
                raise ValueError(
                    f"{name} row {r + 1}: panels need {COL_GAP - gap:.1f} pt more than the width"
                )
            xs, x = [], 0.0
            for w in widths:
                xs.append(x)
                x += w + gap
        for (src, _, relabel), crop, x, pad, panel_edits in zip(
            row, crops, xs, pads, edits
        ):
            placed.append((src, crop, x, y, relabel, pad, panel_edits))
        y += max(c.height for c in crops) + ROW_GAP
    height = y - ROW_GAP

    out = fitz.open()
    page = out.new_page(width=WIDTH, height=height)
    page.insert_font(fontname="LetterBold", fontfile=str(bold_font))
    if labels:
        page.insert_font(fontname="LabelRegular", fontfile=str(regular_font))
    found = {old: 0 for old in labels}
    for src, crop, x, y, relabel, pad, panel_edits in placed:
        page.show_pdf_page(
            fitz.Rect(x + pad, y, x + pad + crop.width, y + crop.height),
            docs[src],
            0,
            clip=crop,
        )
        dx, dy = x + pad - crop.x0, y - crop.y0
        for span in letters[src]:
            old = span["text"].strip()
            box = fitz.Rect(span["bbox"])
            if not crop.contains(box) or relabel.get(old, old) == old:
                continue
            page.draw_rect(
                fitz.Rect(box.x0 - 0.4 + dx, box.y0 + dy, box.x1 + 0.4 + dx, box.y1 + dy),
                color=None,
                fill=WHITE,
                width=0,
                overlay=True,
            )
            page.insert_text(
                fitz.Point(span["origin"][0] + dx, span["origin"][1] + dy),
                relabel[old],
                fontsize=LETTER_SIZE,
                color=rgb(span["color"]),
                fontname="LetterBold",
            )
        for key, baseline in relabel.items():
            if key.startswith("+"):
                page.insert_text(
                    fitz.Point(x + MARGIN, baseline + dy),
                    key[1:],
                    fontsize=LETTER_SIZE,
                    color=rgb(letters[src][0]["color"]),
                    fontname="LetterBold",
                )
        for old, rect, new, start, _, span, rotate in panel_edits:
            px, py = (0.0, 0.4) if rotate else (0.4, 0.0)
            page.draw_rect(
                fitz.Rect(
                    rect.x0 - px + dx,
                    rect.y0 - py + dy,
                    rect.x1 + px + dx,
                    rect.y1 + py + dy,
                ),
                color=None,
                fill=WHITE,
                width=0,
                overlay=True,
            )
            page.insert_text(
                fitz.Point(start.x + dx, start.y + dy),
                new,
                fontsize=span["size"],
                color=rgb(span["color"]),
                fontname="LabelRegular",
                rotate=rotate,
            )
            found[old] += 1
    missing = [old for old, count in found.items() if count == 0]
    if missing:
        raise ValueError(f"{name}: labels not found in its panels: {missing}")
    out.save(output_pdf, garbage=4, deflate=True)
    out.close()


def find_fonts(directory):
    """Locate the two Liberation Sans faces used to reletter the original panels."""
    fonts = []
    for style in ("Regular", "Bold"):
        filename = f"LiberationSans-{style}.ttf"
        if directory is not None:
            path = directory / filename
        else:
            match = shutil.which("fc-match")
            if not match:
                raise ValueError(
                    "Pass --font-dir with the Liberation Sans Regular and Bold TTF files."
                )
            path = Path(
                subprocess.check_output(
                    [match, "-f", "%{file}", f"Liberation Sans:style={style}"], text=True
                ).strip()
            )
        if path.name != filename or not path.is_file():
            raise ValueError(
                f"Could not find {filename}. Pass its directory with --font-dir."
            )
        fonts.append(path)
    return fonts


def render_figures(source_dir, output_dir, font_dir):
    """Write one PDF per numbered figure, preserving all pages of the original artwork."""
    inputs = [*SOURCES.values(), *SUPPLEMENT_PDFS]
    missing = [name for name in inputs if not (source_dir / name).is_file()]
    if missing:
        raise ValueError(
            f"Missing source artwork in {source_dir}:\n  " + "\n  ".join(missing)
        )

    try:
        import pymupdf
    except ImportError as error:
        raise ValueError(
            "Install PyMuPDF to assemble the figures: python -m pip install PyMuPDF==1.26.5"
        ) from error
    regular, bold = find_fonts(font_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as work, ExitStack() as opened:
        stage = Path(work)
        docs = {
            key: opened.enter_context(pymupdf.open(source_dir / filename))
            for key, filename in SOURCES.items()
        }
        boxes = {key: visible_boxes(doc[0]) for key, doc in docs.items()}
        letters = {key: panel_letters(doc[0]) for key, doc in docs.items()}
        for number, (name, rows) in enumerate(FIGURES.items(), 1):
            compose(
                name,
                rows,
                docs,
                boxes,
                letters,
                stage / f"figure_{number}.pdf",
                regular,
                bold,
            )
        for number, (name, rows) in enumerate(SI_FIGURES.items(), 1):
            compose(
                name,
                rows,
                docs,
                boxes,
                letters,
                stage / f"figure_S{number:02d}.pdf",
                regular,
                bold,
            )
        for number, filename in enumerate(SUPPLEMENT_PDFS, 5):
            shutil.copyfile(source_dir / filename, stage / f"figure_S{number:02d}.pdf")

        output_dir.mkdir(parents=True, exist_ok=True)
        for pdf in stage.iterdir():
            pdf.replace(output_dir / pdf.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-inputs",
        action="store_true",
        help="List the required source PDF filenames and exit.",
    )
    parser.add_argument(
        "--source-dir", type=Path, help="Directory containing the accepted source PDFs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/manuscript_figures"),
        help="Destination for the 27 numbered PDFs (default: %(default)s).",
    )
    parser.add_argument(
        "--font-dir",
        type=Path,
        help="Directory containing LiberationSans-Regular.ttf and LiberationSans-Bold.ttf.",
    )
    args = parser.parse_args()
    if args.list_inputs:
        print(*SOURCES.values(), *SUPPLEMENT_PDFS, sep="\n")
        return
    if args.source_dir is None:
        parser.error("supply --source-dir or use --list-inputs to see the required files")
    try:
        render_figures(args.source_dir, args.output_dir, args.font_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote 3 main figures and 24 supplementary figures to {args.output_dir}")


if __name__ == "__main__":
    main()
