"""Compare the one- and forty-session MindEye2 released reconstruction packages.

The shared target tensor, NSD image IDs and three reconstruction tensors per person
come from the MindEye2 release. CLIP ranks measure retrieval from generated pixels.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

DATA_RELEASE = "26421f100e4c6012a35ecadb272a0ec1d999202d"
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SUBJECTS = (1, 2, 5, 7)
CONDITIONS = {
    "one_session_refined": (1, "enhancedrecons"),
    "forty_sessions_unrefined": (40, "recons"),
    "forty_sessions_refined": (40, "enhancedrecons"),
}


def reconstruction_path(subject: int, condition: str) -> str:
    """Locate a reconstruction tensor in the released package.

    Parameters
    ----------
    subject : int
        NSD participant 1, 2, 5 or 7.
    condition : str
        One of the three training-budget and refinement conditions in ``CONDITIONS``.

    Returns
    -------
    str
        Release-relative path of the participant's tensor of 1,000 images.
    """
    sessions, kind = CONDITIONS[condition]
    model = f"final_subj{subject:02d}_pretrained_{sessions}sess_24bs"
    return f"evals/{model}/{model}_all_{kind}.pt"


def fetch(subject: int, data_dir: str):
    """Download target images, NSD image IDs and three released reconstruction tensors.

    Parameters
    ----------
    subject : int
        NSD participant 1, 2, 5 or 7.
    data_dir : str
        Destination following the MindEye2 dataset release layout. Set
        ``MINDEYE2_NSD_TERMS_ACCEPTED=1`` after accepting the NSD terms.
    """
    if subject not in SUBJECTS:
        raise ValueError(f"Release participants are {SUBJECTS}")
    if os.environ.get("MINDEYE2_NSD_TERMS_ACCEPTED") != "1":
        raise ValueError(
            "Accept the NSD data terms and set MINDEYE2_NSD_TERMS_ACCEPTED=1"
        )
    from huggingface_hub import hf_hub_download

    paths = ["evals/all_images.pt", "test_73k_images.npy"]
    paths.extend(reconstruction_path(subject, condition) for condition in CONDITIONS)
    for filename in paths:
        hf_hub_download(
            repo_type="dataset",
            repo_id="pscotti/mindeyev2",
            revision=DATA_RELEASE,
            filename=filename,
            local_dir=data_dir,
        )


def image_ids(data_dir: str | Path) -> np.ndarray:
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
    ids = np.load(Path(data_dir) / "test_73k_images.npy", allow_pickle=False)
    if ids.shape != (1000,) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != 1000:
        raise ValueError(
            "The MindEye2 evaluation release contains 1000 unique integer image IDs"
        )
    return ids


def _images(path):
    import torch

    tensor = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 4
        or tensor.shape[:2] != (1000, 3)
    ):
        raise ValueError(f"Expected 1000 RGB images in NCHW order in {path}")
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


def embeddings(images, processor, model, device):
    """Project the resized pixels of reconstructed or target images.

    Parameters
    ----------
    images : torch.Tensor
        (N, 3, 224, 224) RGB pixels in [0, 1].
    processor : transformers.CLIPProcessor
        Image processor matching the pinned CLIP ViT-B/32 checkpoint.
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
        for batch in images.split(16):
            pixels = processor(images=list(batch), return_tensors="pt", do_rescale=False)[
                "pixel_values"
            ]
            projection = model.get_image_features(pixel_values=pixels.to(device))
            if not isinstance(projection, torch.Tensor):
                projection = projection.pooler_output
            vectors.append(normalize(projection, dim=-1).cpu().numpy())
    return np.concatenate(vectors)


def _metrics(reference, prediction, gallery, first_row, processor, model, device):
    from skimage.metrics import structural_similarity
    from torch.nn.functional import cosine_similarity

    x, y = reference.flatten(1), prediction.flatten(1)
    similarities = embeddings(prediction, processor, model, device) @ gallery.T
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
        Hugging Face Hub cache for the pinned B/32 processor and model. The
        paired reconstruction experiment reads the same cache.
    """
    if subject not in SUBJECTS or chunk_size < 1:
        raise ValueError(f"Expected a participant in {SUBJECTS} and positive chunk_size")
    data = Path(data_dir)
    ids = image_ids(data)
    out = Path(scores_dir) / f"subj{subject:02d}"
    out.mkdir(parents=True, exist_ok=True)
    reference_path = data / "evals/all_images.pt"
    contract = _gallery_contract(reference_path, device)
    metadata = {
        "reference_gallery": contract,
        "release": DATA_RELEASE,
        "clip_model": CLIP_MODEL,
        "clip_revision": CLIP_REVISION,
        "subject": subject,
        "chunk_size": chunk_size,
        "image_ids": ids.tolist(),
    }
    metadata_file = out / "scoring_metadata.json"
    if metadata_file.exists():
        if json.loads(metadata_file.read_text()) != metadata:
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
    work = {}
    for condition in CONDITIONS:
        chunks = []
        for start in range(0, len(ids), chunk_size):
            stop = min(start + chunk_size, len(ids))
            path = out / f"{condition}_{start:04d}_{stop:04d}.npz"
            if not path.is_file():
                chunks.append((start, stop, path))
        if chunks:
            work[condition] = chunks
    if not work:
        return

    from transformers import AutoProcessor, CLIPModel

    options = dict(revision=CLIP_REVISION, cache_dir=clip_cache)
    processor = AutoProcessor.from_pretrained(CLIP_MODEL, use_fast=False, **options)
    model = CLIPModel.from_pretrained(CLIP_MODEL, **options).float().to(device).eval()
    reference = _images(reference_path)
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
        reconstruction = _images(data / reconstruction_path(subject, condition))
        for start, stop, path in chunks:
            metrics = _metrics(
                resized(reference[start:stop]),
                resized(reconstruction[start:stop]),
                gallery,
                start,
                processor,
                model,
                device,
            )
            with TemporaryDirectory(dir=out) as tmp:
                part = Path(tmp) / path.name
                np.savez_compressed(part, image_id=ids[start:stop], **metrics)
                part.replace(path)


def _gallery_contract(reference_path, device):
    """Identify the exact RGB archive, model, preprocessing and numerical backend."""
    from importlib.metadata import version

    import torch

    with Path(reference_path).open("rb") as stream:
        reference_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    device = torch.device(device)
    contract = {
        "release": DATA_RELEASE,
        "reference_sha256": reference_sha,
        "clip_model": CLIP_MODEL,
        "clip_revision": CLIP_REVISION,
        "precision": "float32",
        "output": "l2_normalized_image_projection_512",
        "pixels": "bicubic_antialias_224_clamp_0_1_slow_processor_no_rescale",
        "batch_size": 16,
        "device": device.type,
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "pillow": version("Pillow"),
        "matmul_precision": torch.get_float32_matmul_precision(),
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

    def digest(features):
        return hashlib.sha256(np.ascontiguousarray(features)).hexdigest()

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
                    if valid(features) and archive["features_sha256"].item() == digest(
                        features
                    ):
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
                embeddings(resized(batch), processor, model, device)
                for batch in reference.split(16)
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
                    features_sha256=digest(features),
                )
            staged.replace(path)
    return features
