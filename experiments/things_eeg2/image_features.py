"""Build the shared THINGS-EEG2 image table and frozen CLIP targets."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from exca import MapInfra

from neuralbench.extractors import ThingsPaperCLIP
from neuralset.events.etypes import Image

from . import feature_images_path

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "settings/configs/things_eeg2/image_features.json"
)


def cached_revision_matches(repository, revision, recorded, repo_type="model"):
    """Compare a named release to the snapshot already present in the Hub cache."""
    if recorded == revision:
        return True
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = snapshot_download(
            repository, repo_type=repo_type, revision=revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        return False
    return Path(cached).name == recorded


def image_rows(dataset: Path, config: str | Path = DEFAULT_CONFIG) -> list[dict]:
    """Assign feature rows to the official Gifford2022Large stimuli.

    Parameters
    ----------
    dataset : Path
        Directory containing the trusted release's ``image_metadata.npy``.

    Returns
    -------
    list of dict
        The 16,540 training images followed by the 200 test images, in their
        official order. Rows are zero-based. Stimulus codes start at one in
        each split. Image paths are relative to the dataset directory.
    """
    settings = json.loads(Path(config).read_text())
    meta = np.load(dataset / settings["metadata_file"], allow_pickle=True).item()
    rows: list[dict[str, str | int]] = []
    for spec in settings["splits"]:
        split, folder, count = spec["name"], spec["folder"], spec["count"]
        concepts = meta[f"{split}_img_concepts"]
        names = meta[f"{split}_img_files"]
        if len(concepts) != count or len(names) != count:
            raise ValueError(f"Expected {count} images in the official {split} split")
        for code, (concept, name) in enumerate(zip(concepts, names, strict=True), 1):
            concept, name = str(concept), str(name)
            if any(
                not p or p in (".", "..") or Path(p).name != p for p in (concept, name)
            ):
                raise ValueError(f"Invalid THINGS image identity: {(concept, name)}")
            key = f"{folder}/{concept}/{name}"
            rows.append(
                dict(
                    row=len(rows),
                    split=split,
                    stimulus_code=code,
                    concept=concept,
                    image_key=key,
                    path=key,
                )
            )
    if len({row["image_key"] for row in rows}) != len(rows):
        raise ValueError("Each row of the image gallery needs a distinct image key")
    return rows


def prepare(
    dataset: str,
    output: str,
    device: Literal["auto", "cpu", "cuda"] = "cpu",
    batch_size: int = 32,
    config: str | Path = DEFAULT_CONFIG,
) -> None:
    """Encode the THINGS-EEG2 image gallery with the configured CLIP ViT-B/32.

    Parameters
    ----------
    dataset : str
        Directory with the official metadata and the two stimulus directories,
        ``training_images`` and ``test_images``.
    output : str
        Destination for ``feature_images.json``, model metadata and ``features.npy``.
        Each entry in the JSON table identifies the image encoded in that feature row.
        The matrix contains 16,740 unit-normalized float32 rows of 512 values.
        Interrupted runs reuse per-image features under ``output/cache``;
        an existing complete matrix is reused after verifying row identities.
    device : str
        Torch device for encoding, either ``cpu``, ``cuda`` or ``auto``.
        The model and processor must be available in the local Hugging Face cache.
    batch_size : int
        Maximum number of images per model call.
    """
    root, dest = Path(dataset), Path(output)
    rows = image_rows(root, config)
    settings = json.loads(Path(config).read_text())
    dest.mkdir(parents=True, exist_ok=True)
    target = ThingsPaperCLIP(
        **settings["encoder"],
        device=device,
        batch_size=batch_size,
        infra=MapInfra(folder=dest / "cache", cluster=None),
    )
    metadata = {
        "model": target.model_name,
        "revision": target.revision,
        "shape": [len(rows), 512],
        "dtype": "float32",
        "normalization": "L2 per image",
        "order": [spec["name"] for spec in settings["splits"]],
    }
    feature_path = dest / "features.npy"
    if feature_path.exists():
        recorded = json.loads(feature_images_path(dest).read_text())
        identities = ("row", "split", "stimulus_code", "concept", "image_key")
        if len(recorded) != len(rows) or any(
            any(old[k] != row[k] for k in identities) for old, row in zip(recorded, rows)
        ):
            raise ValueError("Existing CLIP targets use a different image table")
        stored = json.loads((dest / "metadata.json").read_text())
        if any(
            stored[k] != metadata[k] for k in ("model", "shape", "dtype")
        ) or not cached_revision_matches(
            target.model_name, target.revision, stored["revision"]
        ):
            raise ValueError("Existing CLIP targets use a different encoder or shape")
        existing = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        if existing.shape != (len(rows), 512) or existing.dtype != np.float32:
            raise ValueError(
                "Existing features.npy must contain one 512-D float32 vector per image"
            )
        return

    with TemporaryDirectory(dir=dest) as work:
        tmp = Path(work)
        features = np.lib.format.open_memmap(
            tmp / "features.npy", mode="w+", dtype=np.float32, shape=(len(rows), 512)
        )
        for start in range(0, len(rows), target.batch_size):
            part = rows[start : start + target.batch_size]
            events = [
                Image(
                    filepath=str(root / row["image_key"]),
                    timeline=row["split"],
                    start=0,
                    duration=0.1,
                )
                for row in part
            ]
            features[start : start + len(events)] = np.stack(
                list(target._get_data(events))
            )
        features.flush()
        del features
        (tmp / "feature_images.json").write_text(json.dumps(rows, indent=2) + "\n")
        (tmp / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for name in ("feature_images.json", "metadata.json", "features.npy"):
            (tmp / name).replace(dest / name)
