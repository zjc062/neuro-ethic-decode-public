"""Compare the one- and forty-session MindEye2 released reconstruction packages.

The shared target tensor, NSD image IDs and three reconstruction tensors per person
come from the MindEye2 release. CLIP ranks measure retrieval from generated pixels.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "settings/configs/nsd/session_budget.json"
)


def load_settings(config=DEFAULT_CONFIG):
    """Read the release, model, participants and comparisons used by this workflow."""
    return json.loads(Path(config).read_text())


def reconstruction_path(subject: int, condition: str, settings=None) -> str:
    """Locate a reconstruction tensor in the released package.

    Parameters
    ----------
    subject : int
        NSD participant 1, 2, 5 or 7.
    condition : str
        One of the three training-budget and refinement conditions in the settings.

    Returns
    -------
    str
        Release-relative path of the participant's tensor of 1,000 images.
    """
    settings = settings or load_settings()
    return settings["dataset"]["reconstruction_path"].format(
        subject=subject, **settings["conditions"][condition]
    )


def fetch(subject: int, data_dir: str, config=DEFAULT_CONFIG):
    """Download target images, NSD image IDs and three released reconstruction tensors.

    Parameters
    ----------
    subject : int
        NSD participant 1, 2, 5 or 7.
    data_dir : str
        Destination following the MindEye2 dataset release layout. Set
        ``MINDEYE2_NSD_TERMS_ACCEPTED=1`` after accepting the NSD terms.
    """
    settings = load_settings(config)
    dataset = settings["dataset"]
    if subject not in settings["subjects"]:
        raise ValueError(f"Release participants are {settings['subjects']}")
    if os.environ.get("MINDEYE2_NSD_TERMS_ACCEPTED") != "1":
        raise ValueError(
            "Accept the NSD data terms and set MINDEYE2_NSD_TERMS_ACCEPTED=1"
        )
    from huggingface_hub import hf_hub_download

    paths = [dataset["reference_images"], dataset["image_ids"]]
    paths.extend(
        reconstruction_path(subject, name, settings) for name in settings["conditions"]
    )
    for filename in paths:
        hf_hub_download(
            repo_type="dataset",
            repo_id=dataset["repository"],
            revision=dataset["ref"],
            filename=filename,
            local_dir=data_dir,
        )


def image_ids(data_dir: str | Path, settings=None) -> np.ndarray:
    """Read the held-out NSD gallery in release order.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Release directory containing ``test_73k_images.npy``.

    Returns
    -------
    numpy.ndarray
        The 1,000 unique integer NSD image IDs in the reconstruction tensor order.
    """
    dataset = (settings or load_settings())["dataset"]
    gallery_size = dataset["gallery_size"]
    ids = np.load(Path(data_dir) / dataset["image_ids"], allow_pickle=False)
    if (
        ids.shape != (gallery_size,)
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != gallery_size
    ):
        raise ValueError(
            f"Expected {gallery_size} unique integer image IDs in release order"
        )
    return ids


def _images(path, gallery_size=1000):
    import torch

    tensor = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 4
        or tensor.shape[:2] != (gallery_size, 3)
    ):
        raise ValueError(f"Expected {gallery_size} RGB images in NCHW order in {path}")
    return tensor


def resized(tensor):
    """Resize released RGB images for CLIP, SSIM and pixel correlation.

    Parameters
    ----------
    tensor : torch.Tensor
        (N, 3, height, width) image batch with pixel values in [0, 1].

    Returns
    -------
    torch.Tensor
        (N, 3, 224, 224) float32 RGB pixels, bicubically resampled with
        antialiasing and clamped to [0, 1].
    """
    import torch
    from torch.nn.functional import interpolate

    if tensor.ndim != 4 or tensor.shape[1] != 3:
        raise ValueError("Expected an NCHW batch of RGB images")
    if not torch.isfinite(tensor).all() or tensor.min() < -0.001 or tensor.max() > 1.001:
        raise ValueError("Expected finite RGB pixels in [0,1]")
    return interpolate(
        tensor.float(),
        size=(224, 224),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0, 1)


def embeddings(images, processor, model, device, batch_size=16):
    """Project the resized pixels of reconstructed or target images.

    Parameters
    ----------
    images : torch.Tensor
        (N, 3, 224, 224) RGB pixels in [0, 1].
    processor : transformers.CLIPProcessor
        Image processor matching the configured CLIP ViT-B/32 checkpoint.
    model : transformers.CLIPModel
        Evaluation-mode pretrained model on the requested device.
    device : str or torch.device
        Device used for CLIP inference.

    Returns
    -------
    numpy.ndarray
        (N, 512) row-normalized CLIP image projections in input order.
    """
    import torch
    from torch.nn.functional import normalize

    vectors = []
    with torch.inference_mode():
        for batch in images.split(batch_size):
            pixels = processor(images=list(batch), return_tensors="pt", do_rescale=False)[
                "pixel_values"
            ]
            projection = model.get_image_features(pixel_values=pixels.to(device))
            if not isinstance(projection, torch.Tensor):
                projection = projection.pooler_output
            vectors.append(normalize(projection, dim=-1).cpu().numpy())
    return np.concatenate(vectors)


def _metrics(
    reference, prediction, gallery, first_row, processor, model, device, batch_size
):
    from skimage.metrics import structural_similarity
    from torch.nn.functional import cosine_similarity

    x, y = reference.flatten(1), prediction.flatten(1)
    similarities = (
        embeddings(prediction, processor, model, device, batch_size) @ gallery.T
    )
    diagonal = similarities[np.arange(len(x)), np.arange(first_row, first_row + len(x))]
    tied = (np.abs(similarities - diagonal[:, None]) <= 1e-7).sum(1)
    rank = 1 + (similarities > diagonal[:, None] + 1e-7).sum(1) + 0.5 * (tied - 1)
    return {
        "mse": (x - y).square().mean(1).numpy(),
        "pixel_correlation": cosine_similarity(
            x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True), dim=1
        ).numpy(),
        "ssim": np.array(
            [
                structural_similarity(
                    a.permute(1, 2, 0).numpy(),
                    b.permute(1, 2, 0).numpy(),
                    data_range=1.0,
                    channel_axis=2,
                )
                for a, b in zip(reference, prediction, strict=True)
            ]
        ),
        "clip_cosine": diagonal,
        "reconstructed_image_clip_rank": rank,
    }


def score(
    subject: int,
    data_dir: str,
    scores_dir: str,
    device: str = "cpu",
    chunk_size: int = 100,
    clip_cache: str = "data/models/huggingface/hub",
    config=DEFAULT_CONFIG,
):
    """Score the three released reconstruction conditions against the held-out gallery.

    Parameters
    ----------
    subject : int
        NSD participant 1, 2, 5 or 7.
    data_dir : str
        Root of the downloaded target and reconstruction tensors.
    scores_dir : str
        Output directory for the shared CLIP gallery and subject-specific
        score chunks. Each chunk holds a vector per metric keyed by NSD image ID.
    device : str
        CLIP device, usually ``cpu`` or ``cuda``.
    chunk_size : int
        Number of images per saved score chunk. Existing complete chunks can
        be reused with identical release, scorer, image order and chunk size.
    clip_cache : path-like
        Hugging Face Hub cache for the configured B/32 processor and model. The
        paired reconstruction experiment reads the same cache.
    """
    settings = load_settings(config)
    subjects = settings["subjects"]
    dataset = settings["dataset"]
    clip = settings["clip"]
    if subject not in subjects or chunk_size < 1:
        raise ValueError(f"Expected a participant in {subjects} and positive chunk_size")
    data = Path(data_dir)
    ids = image_ids(data, settings)
    out = Path(scores_dir) / f"subj{subject:02d}"
    out.mkdir(parents=True, exist_ok=True)
    reference_path = data / dataset["reference_images"]
    work = {}
    for condition in settings["conditions"]:
        chunks = []
        for start in range(0, len(ids), chunk_size):
            stop = min(start + chunk_size, len(ids))
            path = out / f"{condition}_{start:04d}_{stop:04d}.npz"
            if not path.is_file():
                chunks.append((start, stop, path))
        if chunks:
            work[condition] = chunks
    if work:
        from transformers import AutoProcessor, CLIPModel

        options = dict(revision=clip["ref"], cache_dir=clip_cache)
        processor = AutoProcessor.from_pretrained(
            clip["repository"], use_fast=False, **options
        )
        model = (
            CLIPModel.from_pretrained(clip["repository"], **options)
            .float()
            .to(device)
            .eval()
        )
    contract = _gallery_contract(reference_path, device, settings, clip_cache=clip_cache)
    metadata = {
        "reference_gallery": contract,
        "dataset": dataset,
        "clip": clip,
        "conditions": settings["conditions"],
        "subject": subject,
        "chunk_size": chunk_size,
        "image_ids": ids.tolist(),
    }
    metadata_file = out / "scoring_metadata.json"
    if metadata_file.exists():
        saved = json.loads(metadata_file.read_text())
        if saved != metadata and not _matches_released_scores(
            saved, metadata, data, clip_cache
        ):
            raise ValueError(
                "Use a separate scores directory for a different release, ID order or chunk size"
            )
    elif any(out.glob("*.npz")):
        raise ValueError("Existing scores have no metadata for the gallery or scorer")
    else:
        with TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp) / "scoring_metadata.json"
            path.write_text(json.dumps(metadata) + "\n")
            path.replace(metadata_file)
    if not work:
        return
    reference = _images(reference_path, len(ids))
    gallery = _reference_gallery(
        Path(scores_dir) / "reference_clip_features.npz",
        ids,
        reference,
        processor,
        model,
        device,
        contract,
        publish=True,
    )
    for condition, chunks in work.items():
        reconstruction = _images(
            data / reconstruction_path(subject, condition, settings), len(ids)
        )
        for start, stop, path in chunks:
            metrics = _metrics(
                resized(reference[start:stop]),
                resized(reconstruction[start:stop]),
                gallery,
                start,
                processor,
                model,
                device,
                clip["batch_size"],
            )
            with TemporaryDirectory(dir=out) as tmp:
                part = Path(tmp) / path.name
                np.savez_compressed(part, image_id=ids[start:stop], **metrics)
                part.replace(path)


def _matches_released_scores(saved, current, data, clip_cache):
    """Recognize earlier score metadata with the Hub's locally recorded release IDs."""
    if "clip_revision" not in saved:
        return False
    dataset = current["dataset"]
    clip = current["clip"]
    defaults = load_settings()
    if (
        dataset != defaults["dataset"]
        or clip != defaults["clip"]
        or current["conditions"] != defaults["conditions"]
    ):
        return False
    for key in ("subject", "chunk_size", "image_ids"):
        if saved.get(key) != current[key]:
            return False
    previous = saved.get("reference_gallery", {})
    gallery = current["reference_gallery"]
    if any(
        previous.get(k) != value
        for k, value in gallery.items()
        if k not in ("reference", "dataset", "clip", "clip_files")
    ):
        return False
    if saved.get("clip_model") != clip["repository"]:
        return False

    # The Hub stores the revision used for each released file in its download metadata.
    # Archived scores can be extended only if the same release and scorer are present.
    ref_file = (
        data / ".cache/huggingface/download" / (dataset["reference_images"] + ".metadata")
    )
    model_dir = "models--" + clip["repository"].replace("/", "--")
    model_ref = Path(clip_cache) / model_dir / "refs" / clip["ref"]
    if not ref_file.is_file() or not model_ref.is_file():
        return False
    with ref_file.open() as stream:
        data_revision = stream.readline().strip()
    return (
        saved.get("release") == data_revision
        and saved["clip_revision"] == model_ref.read_text().strip()
    )


def _gallery_contract(reference_path, device, settings=None, *, clip_cache=None):
    """Identify the local RGB archive, model, preprocessing and numerical backend."""
    from importlib.metadata import version

    import torch

    settings = settings or load_settings()
    stat = Path(reference_path).stat()
    device = torch.device(device)
    contract = {
        "dataset": settings["dataset"]["repository"],
        "reference": {
            "file": settings["dataset"]["reference_images"],
            "bytes": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
        },
        "clip": settings["clip"],
        "precision": "float32",
        "output": "l2_normalized_image_projection_512",
        "pixels": "bicubic_antialias_224_clamp_0_1_slow_processor_no_rescale",
        "batch_size": settings["clip"]["batch_size"],
        "device": device.type,
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "pillow": version("Pillow"),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    if clip_cache is not None:
        clip = settings["clip"]
        directory = Path(clip["repository"])
        if not directory.is_dir():
            cached = Path(clip_cache) / (
                "models--" + clip["repository"].replace("/", "--")
            )
            ref = cached / "refs" / clip["ref"]
            if ref.is_file():
                directory = cached / "snapshots" / ref.read_text().strip()
        if directory.is_dir():
            contract["clip_files"] = {}
            for file in directory.iterdir():
                if file.suffix in {".bin", ".safetensors", ".json"} and file.is_file():
                    info = file.stat()
                    contract["clip_files"][file.name] = {
                        "bytes": info.st_size,
                        "modified_ns": info.st_mtime_ns,
                    }
    if device.type == "cpu":
        contract.update(
            cpu_capability=torch.backends.cpu.get_cpu_capability(),
            threads=torch.get_num_threads(),
            mkldnn=torch.backends.mkldnn.enabled,
        )
    if device.type == "cuda":
        contract.update(
            accelerator=torch.cuda.get_device_name(device),
            allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        )
    return contract


def _reference_gallery(
    path, ids, reference, processor, model, device, contract, *, publish
):
    """Reuse or encode the ordered, normalized FP32 gallery on the scorer backend."""
    from zipfile import BadZipFile

    import torch

    ids = np.asarray(ids)
    size = (len(ids), 512)

    def valid(features):
        return (
            features.dtype == np.float32
            and features.shape == size
            and np.isfinite(features).all()
            and np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-5, rtol=0)
        )

    if path is not None:
        path = Path(path)
        try:
            with np.load(path, allow_pickle=False) as archive:
                if (
                    json.loads(archive["contract"].item()) == contract
                    and archive["image_ids"].dtype.kind in "iu"
                    and np.array_equal(archive["image_ids"], ids)
                ):
                    features = archive["features"]
                    if valid(features):
                        return features
        except (FileNotFoundError, KeyError, TypeError, ValueError, BadZipFile, EOFError):
            pass

    if len(reference) != len(ids):
        raise ValueError(
            "Reference pixels and ordered gallery IDs have different lengths"
        )
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        features = np.concatenate(
            [
                embeddings(
                    resized(batch), processor, model, device, contract["batch_size"]
                )
                for batch in reference.split(contract["batch_size"])
            ]
        )
    if not valid(features):
        raise ValueError(
            "Expected one finite normalized 512-dimensional FP32 CLIP feature per image"
        )
    if publish and path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            with staged.open("wb") as stream:
                np.savez(
                    stream,
                    features=features,
                    image_ids=ids,
                    contract=json.dumps(contract),
                )
            staged.replace(path)
    return features
