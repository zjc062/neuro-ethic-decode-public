"""Draw the two pages of Figure S12 from saved MindEye2 outputs and CLIP scores."""

import csv
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image

from .manuscript_artwork import embedded_images

_WIDTH, _HEIGHT = 170, 160  # millimetres in the manuscript
_CONDITIONS = [
    ("aligned", "off"),
    ("aligned", "on"),
    ("mismatch", "off"),
    ("mismatch", "on"),
]
_TARGETS = (7409, 38853)
# The same stimulus can use a different nearest-neighbour sampling at another
# page position. Each page maps its NSD image IDs to its own PDF image objects.
_REFERENCE_OBJECTS = ({7409: 13, 38853: 14}, {38853: 35, 10507: 36})
_SUBJECTS = (1, 2, 5, 7)
_INK, _MUTED = "#263746", "#536472"
_GALLERY_URL = (
    "https://huggingface.co/datasets/pscotti/mindeyev2/resolve/"
    "26421f100e4c6012a35ecadb272a0ec1d999202d/evals/all_images.pt"
)
# Layout of the uncompressed little-endian float32 tensor in the pinned release.
_GALLERY_OFFSET, _GALLERY_BYTES = 448, 602113195
_ROW_BYTES = 3 * 224 * 224 * 4


def _reference_records(folder):
    with (folder / "reference_images.csv").open(newline="", encoding="utf-8") as stream:
        return {int(r["image_id"]): r for r in csv.DictReader(stream)}


def prepare_assets(data_dir, assets_dir):
    """Fetch and verify the three native stimulus crops for a local NSD user."""
    cache = Path(assets_dir) / "reconstructions"
    cache.mkdir(parents=True, exist_ok=True)
    for image_id, ref in _reference_records(Path(data_dir) / "reconstructions").items():
        path = cache / f"{image_id}.f32"
        if (
            path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == ref["tensor_sha256"]
        ):
            continue
        if os.environ.get("MINDEYE2_NSD_TERMS_ACCEPTED") != "1":
            raise PermissionError(
                "For native stimulus pixels, accept the NSD data terms and set "
                "MINDEYE2_NSD_TERMS_ACCEPTED=1. The manuscript figure works offline."
            )
        row = int(ref["gallery_index"])
        start = _GALLERY_OFFSET + row * _ROW_BYTES
        end = start + _ROW_BYTES - 1
        request = Request(
            f"{_GALLERY_URL}?row={row}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        with urlopen(request, timeout=60) as response:
            expected = f"bytes {start}-{end}/{_GALLERY_BYTES}"
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected
            ):
                raise ValueError(
                    f"MindEye2 did not return the requested slice for image {image_id}"
                )
            data = response.read(_ROW_BYTES + 1)
        if (
            len(data) != _ROW_BYTES
            or hashlib.sha256(data).hexdigest() != ref["tensor_sha256"]
        ):
            raise ValueError(f"MindEye2 stimulus differs from the saved image {image_id}")
        with NamedTemporaryFile(dir=cache, delete=False) as handle:
            temp = Path(handle.name)
        try:
            temp.write_bytes(data)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _label(figure, x, y, value, **kwargs):
    figure.text(
        x / _WIDTH,
        1 - y / _HEIGHT,
        value,
        va="center",
        linespacing=1.15,
        **kwargs,
    )


def _image(figure, array, x, y, side):
    axes = figure.add_axes(
        [x / _WIDTH, 1 - (y + side) / _HEIGHT, side / _WIDTH, side / _HEIGHT]
    )
    axes.imshow(array, interpolation="nearest")
    axes.set_axis_off()


def _reference_pixels(ref, manuscript_image, assets_dir):
    if assets_dir is not None:
        path = Path(assets_dir) / "reconstructions" / f"{ref['image_id']}.f32"
        if path.is_file():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != ref["tensor_sha256"]:
                raise ValueError(f"Incorrect native stimulus bytes in {path}")
            return (
                np.frombuffer(data, dtype="<f4").reshape(3, 224, 224).transpose(1, 2, 0)
            )
    return np.asarray(manuscript_image)


def _draw_page(figure, block, target, rows, reference_pixels, folder):
    suffix = " (continued)" if block else ""
    _label(
        figure,
        4,
        6,
        f"{'AB'[block]}  Target image {target}{suffix}",
        size=9.5,
        weight="bold",
    )
    for start, end, color, title in (
        (52, 107, "#326480", "Matched recording"),
        (110, 165, "#788994", "Mismatched recording"),
    ):
        _label(
            figure, (start + end) / 2, 15, title, ha="center", color=color, weight="bold"
        )
        figure.add_artist(
            Line2D(
                [start / _WIDTH, end / _WIDTH],
                [1 - 18.3 / _HEIGHT] * 2,
                color=color,
                lw=0.8,
            )
        )

    for col, (_, stage) in enumerate(_CONDITIONS):
        _label(figure, 65 + 29 * col, 23, f"Refinement {stage}", ha="center")

    donor_ids = {
        int(rows[(target, person, "mismatch", stage)]["source_id"])
        for person in _SUBJECTS
        for stage in ("off", "on")
    }
    if len(donor_ids) != 1:
        raise ValueError(f"Expected one shared mismatch donor for target {target}")

    for role, image_id, label_y, top in (
        ("Target", target, 23, 29),
        ("Source of\nmismatched recording", donor_ids.pop(), 84, 92),
    ):
        _label(figure, 20, label_y, role, ha="center", weight="bold")
        _image(figure, reference_pixels[image_id], 4, top, 32)
        _label(figure, 20, top + 36, f"Image {image_id}", ha="center")

    for row, person in enumerate(_SUBJECTS):
        top = 29 + 31 * row
        _label(figure, 46, top + 13, f"P{person}", ha="center", weight="bold")
        for col, (pairing, stage) in enumerate(_CONDITIONS):
            case = rows[(target, person, pairing, stage)]
            x = 52 + 29 * col
            with Image.open(folder / case["preview"]) as image:
                _image(figure, np.array(image.convert("RGB")), x, top, 26)
            _label(
                figure,
                x + 13,
                top + 28.1,
                f"{float(case['clip_cosine']):.3f}",
                ha="center",
            )

    _label(
        figure,
        52,
        157,
        "Values: saved CLIP similarity to the target",
        size=7.8,
        color=_MUTED,
    )


def render_s12(data_dir, output_pdf, assets_dir=None):
    """Write the saved 4-participant × 4-condition reconstruction grid for each target."""
    folder = Path(data_dir) / "reconstructions"
    with (folder / "scores.csv").open(newline="", encoding="utf-8") as stream:
        rows = {
            (int(r["target_id"]), int(r["participant"]), r["pairing"], r["refinement"]): r
            for r in csv.DictReader(stream)
        }
    references = _reference_records(folder)

    photo_credits = "\n".join(
        f"{r['title']} by {r['creator']} ({r['photo_url']}). "
        f"{r['license']} ({r['license_url']}). Cropped and resized for display."
        for r in references.values()
    )
    with (
        mpl.rc_context(
            {
                "font.family": "DejaVu Sans",
                "font.size": 8,
                "pdf.fonttype": 42,
                "text.color": _INK,
            }
        ),
        PdfPages(
            output_pdf,
            metadata={
                "Title": "Figure S12. Matched recordings and refinement",
                "Subject": photo_credits,
            },
        ) as pdf,
    ):
        for block, target in enumerate(_TARGETS):
            objects = _REFERENCE_OBJECTS[block]
            images = embedded_images("S12", list(objects.values()))
            reference_pixels = {
                image_id: _reference_pixels(references[image_id], image, assets_dir)
                for image_id, image in zip(objects, images, strict=True)
            }
            figure = Figure(figsize=(_WIDTH / 25.4, _HEIGHT / 25.4))
            _draw_page(figure, block, target, rows, reference_pixels, folder)
            pdf.savefig(figure, dpi=300)
