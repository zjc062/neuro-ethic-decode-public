"""Extract the twelve Figure S5 images from the released MindEye2 results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

RELEASE = "https://huggingface.co/datasets/pscotti/mindeyev2/resolve/26421f100e4c6012a35ecadb272a0ec1d999202d"
NSD_TERMS = "https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions"


@dataclass(frozen=True)
class TensorFile:
    path: str
    side: int
    data_offset: int
    file_size: int


def _refined(sessions: int, size: int) -> TensorFile:
    model = f"final_subj01_pretrained_{sessions}sess_24bs"
    return TensorFile(f"evals/{model}/{model}_all_enhancedrecons.pt", 512, 576, size)


# The pinned PyTorch ZIPs store a contiguous little-endian float32 NCHW
# tensor. Offsets point to the first byte of their uncompressed data/0 member.
TENSORS = {
    "target": TensorFile("evals/all_images.pt", 224, 448, 602113195),
    "one_session_refined": _refined(1, 3145729538),
    "forty_sessions_refined": _refined(40, 3145729607),
}


def _read_row(tensor: TensorFile, row: int, package_dir: Path | None) -> bytes:
    length = 3 * tensor.side**2 * 4
    start = tensor.data_offset + row * length
    end = start + length - 1
    if package_dir is None:
        if os.environ.get("MINDEYE2_NSD_TERMS_ACCEPTED") != "1":
            raise ValueError(
                "MindEye2 requires prior agreement to the NSD terms. After accepting "
                f"{NSD_TERMS}, set MINDEYE2_NSD_TERMS_ACCEPTED=1."
            )
        # Give each range its own cache key so intermediaries cannot reuse a
        # signed Hugging Face redirect that was issued for a different range.
        request = urllib.request.Request(
            f"{RELEASE}/{tensor.path}?rowstart={start}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            expected = f"bytes {start}-{end}/{tensor.file_size}"
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected
                or response.headers.get("Content-Encoding", "identity") != "identity"
            ):
                raise ValueError(
                    f"The release server did not return {expected} for {tensor.path}"
                )
            data = response.read(length + 1)
    else:
        path = package_dir / tensor.path
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != tensor.file_size:
                raise ValueError(
                    f"Size of {path} differs from the pinned MindEye2 release"
                )
            stream.seek(start)
            data = stream.read(length)
    if len(data) != length:
        raise ValueError(f"Incomplete tensor row {row} in {tensor.path}")
    return data


def _has_pixels(path: Path, side: int, digest: str) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            return (
                image.format == "PNG"
                and image.size == (side, side)
                and hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() == digest
            )
    except OSError:
        return False


def prepare(data_dir: Path, assets_dir: Path, package_dir: Path | None = None) -> None:
    """Prepare the S5 triplets from the pinned release, reusing verified PNGs."""
    values = json.loads((Path(data_dir) / "resources/panel_values.json").read_text())
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    target_dir = assets_dir / "resources"
    package_dir = Path(package_dir) if package_dir is not None else None
    with TemporaryDirectory(dir=assets_dir) as staging:
        for letter in "ABCD":
            panel = values[letter]
            row = panel["saved_values"]["row"]
            image_id = panel["saved_values"]["nsd_image_id"]
            assets = panel["assets"]
            if (
                not 0 <= row < 1000
                or len(assets) != 3
                or {entry["condition"] for entry in assets} != TENSORS.keys()
            ):
                raise ValueError(f"Invalid MindEye2 gallery in S5 panel {letter}")
            for asset in assets:
                condition = asset["condition"]
                tensor = TENSORS[condition]
                filename = f"p1_nsd{image_id}_{condition}.png"
                if (
                    asset["row"] != row
                    or asset["nsd_image_id"] != image_id
                    or asset["filename"] != filename
                ):
                    raise ValueError(f"Image metadata disagree in S5 panel {letter}")
                digest = asset["rgb_sha256"]
                target = target_dir / filename
                if target.is_dir():
                    raise IsADirectoryError(target)
                if _has_pixels(target, tensor.side, digest):
                    continue
                data = _read_row(tensor, row, package_dir)
                values_chw = np.frombuffer(data, dtype="<f4").reshape(
                    3, tensor.side, tensor.side
                )
                if (
                    not np.isfinite(values_chw).all()
                    or values_chw.min() < 0
                    or values_chw.max() > 1
                ):
                    raise ValueError(f"Invalid released RGB values for {filename}")
                pixels = np.rint(255 * values_chw.transpose(1, 2, 0)).astype(np.uint8)
                if hashlib.sha256(pixels.tobytes()).hexdigest() != digest:
                    raise ValueError(
                        f"Decoded pixels differ from the manuscript example {filename}"
                    )
                Image.fromarray(pixels).save(Path(staging) / filename)
        target_dir.mkdir(exist_ok=True)
        for image_path in Path(staging).iterdir():
            image_path.replace(target_dir / image_path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets-dir", type=Path, required=True, help="Local figure asset directory."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results/figure_data",
        help="Directory containing the bundled figure data.",
    )
    parser.add_argument(
        "--package-dir",
        type=Path,
        help="Read the tensors from a previously downloaded MindEye2 dataset directory.",
    )
    args = parser.parse_args()
    try:
        prepare(args.data_dir, args.assets_dir, args.package_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Prepared 12 Figure S5 images in {args.assets_dir / 'resources'}")


if __name__ == "__main__":
    main()
