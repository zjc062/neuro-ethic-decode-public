"""Extract the twelve Figure S5 images from the released MindEye2 results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

if __package__:
    from .figure_sources import TensorFile, dataset_url, load_settings, read_tensor_row
else:
    from figure_sources import TensorFile, dataset_url, load_settings, read_tensor_row


def tensor_files(subject, experiment, geometry):
    dataset = experiment["dataset"]
    files = {"target": TensorFile(dataset["reference_images"], **geometry["target"])}
    for name in geometry.keys() - files.keys():
        condition = experiment["conditions"][name]
        path = dataset["reconstruction_path"].format(subject=subject, **condition)
        files[name] = TensorFile(path, **geometry[name])
    return files


def _has_image(path: Path, side: int) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            image.load()
            return image.format == "PNG" and image.size == (side, side)
    except OSError:
        return False


def prepare(data_dir: Path, assets_dir: Path, package_dir: Path | None = None) -> None:
    """Prepare the S5 triplets from the published release, reusing cached PNGs."""
    values = json.loads((Path(data_dir) / "resources/panel_values.json").read_text())
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    target_dir = assets_dir / "resources"
    package_dir = Path(package_dir) if package_dir is not None else None
    experiment = load_settings("nsd/session_budget")
    dataset = experiment["dataset"]
    release = dataset_url(dataset["repository"], dataset["ref"])
    source = load_settings("figure_assets")["nsd"]
    with TemporaryDirectory(dir=assets_dir) as staging:
        for letter in "ABCD":
            panel = values[letter]
            row = panel["saved_values"]["row"]
            image_id = panel["saved_values"]["nsd_image_id"]
            subject = panel["saved_values"]["subject"]
            tensors = tensor_files(subject, experiment, source["tensors"])
            assets = panel["assets"]
            if (
                not 0 <= row < dataset["gallery_size"]
                or len(assets) != 3
                or {entry["condition"] for entry in assets} != tensors.keys()
            ):
                raise ValueError(f"Invalid MindEye2 gallery in S5 panel {letter}")
            for asset in assets:
                condition = asset["condition"]
                tensor = tensors[condition]
                filename = f"p{subject}_nsd{image_id}_{condition}.png"
                if (
                    asset["row"] != row
                    or asset["nsd_image_id"] != image_id
                    or asset["filename"] != filename
                ):
                    raise ValueError(f"Image metadata disagree in S5 panel {letter}")
                target = target_dir / filename
                if target.is_dir():
                    raise IsADirectoryError(target)
                if _has_image(target, tensor.side):
                    continue
                data = read_tensor_row(
                    tensor, row, package_dir, release, source["terms_url"]
                )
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
