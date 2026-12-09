"""The frozen B/32 target and three linear TRAIN/DEV processing arms for subject 1."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from .membership import read_image_splits, read_trial_rows, write_json


def native_row_identity(profile, candidate_rows):
    """Check profile rows against native candidate TRAIN identities.

    Parameters
    ----------
    profile : list of dict
        Each selected stimulus and its three distinct repeated beta rows.
    candidate_rows : list of dict
        Compact per-trial stimulus identity and candidate split for one subject.

    Returns
    -------
    list of int
        Flattened zero-based beta rows, grouped by profile stimulus.
    """
    by_row = {row["global_trial"]: row for row in candidate_rows}
    seen = set()
    for sample in profile:
        if len(sample["beta_rows"]) != 3 or len(set(sample["beta_rows"])) != 3:
            raise RuntimeError("Expected three distinct native repeated rows")
        for index in sample["beta_rows"]:
            if index in seen or index not in by_row:
                raise RuntimeError("Repeated or missing native beta row")
            source = by_row[index]
            if (
                source["stimulus"] != sample["image_id"]
                or source["split"] != "candidate_train_nonshared"
            ):
                raise RuntimeError("Beta-row/image identity is not native TRAIN")
            seen.add(index)
    return [index for row in profile for index in row["beta_rows"]]


def eigensystem(x):
    """Decompose the sample Gram matrix and account for numerical roundoff.

    Parameters
    ----------
    x : ndarray of shape (n_train, n_features)
        Centered or TRAIN-standardized feature rows in float64.

    Returns
    -------
    tuple of ndarray
        Nonnegative eigenvalues and corresponding eigenvectors of the sample Gram matrix.
    """
    import numpy as np

    values, vectors = np.linalg.eigh(x @ x.T)
    tolerance = max(1.0, float(values.max())) * 1e-10
    if values.min() < -tolerance:
        raise RuntimeError("Sample Gram has materially negative eigenvalues")
    return np.maximum(values, 0.0), vectors


def pca_train_basis(x, rank):
    """Recover the unwhitened TRAIN-fitted PCA directions in voxel space.

    Parameters
    ----------
    x : ndarray of shape (n_train, n_voxels)
        Centered and TRAIN-standardized beta values.
    rank : int
        Prespecified number of retained directions.

    Returns
    -------
    tuple of ndarray and dict
        Eigenbasis of shape (n_voxels, rank) and retained variance diagnostics.
    """
    import numpy as np

    values, vectors = eigensystem(x)
    chosen = np.argsort(values)[::-1][:rank]
    if len(chosen) != rank or values[chosen].min() <= values.max() * 1e-12:
        raise RuntimeError(
            "TRAIN data cannot support the prespecified PCA rank; do not choose a new rank from DEV"
        )
    basis = x.T @ (vectors[:, chosen] / np.sqrt(values[chosen])[None, :])
    error = float(np.max(np.abs(basis.T @ basis - np.eye(rank))))
    if error > 1e-7:
        raise RuntimeError("PCA basis is not orthonormal")
    retained = float(values[chosen].sum() / values.sum())
    approximation = (x @ basis) @ basis.T
    residual = x - approximation
    reconstruction_error = float(np.max(np.abs(approximation + residual - x)))
    energy_retained = float(np.square(approximation).sum() / np.square(x).sum())
    if abs(retained - energy_retained) > 1e-8 or reconstruction_error > 1e-10:
        raise RuntimeError("PCA retained/residual accounting failed")
    return basis, {
        "rank": rank,
        "orthogonality_max_error": error,
        "train_variance_retained_fraction": retained,
        "train_projected_energy_fraction": energy_retained,
        "retained_plus_residual_max_error": reconstruction_error,
        "all_train_gram_eigenvalues": values.tolist(),
    }


def ridge_predict(train_x, eval_x, target, alpha, eig=None):
    """Fit an intercept and dual ridge coefficients using TRAIN rows.

    Parameters
    ----------
    train_x : ndarray of shape (n_train, n_features)
        Training representation with training mean removed.
    eval_x : ndarray of shape (n_eval, n_features)
        Evaluation rows transformed using the same training statistics.
    target : ndarray of shape (n_train, n_targets)
        Training target vectors, repeated by image identity.
    alpha : float
        Ridge penalty in the mean-squared TRAIN objective.
    eig : tuple of ndarray, optional
        Precomputed TRAIN sample Gram eigensystem.

    Returns
    -------
    tuple of ndarray
        Predictions, dual coefficients and training target mean.
    """

    mean = target.mean(axis=0)
    values, vectors = eig if eig is not None else eigensystem(train_x)
    dual = vectors @ (
        (vectors.T @ (target - mean)) / (values + len(train_x) * alpha)[:, None]
    )
    return (eval_x @ train_x.T) @ dual + mean, dual, mean


def grouped_metrics(predictions, target_image_features, repeats):
    """Average repeat-level predictions and score each image once.

    Parameters
    ----------
    predictions : ndarray of shape (n_images * repeats, n_targets)
        Predicted feature rows grouped by image.
    target_image_features : ndarray of shape (n_images, n_targets)
        Unit-normalized target embedding for each image.
    repeats : int
        Number of consecutive beta rows per image.

    Returns
    -------
    tuple of dict and ndarray
        Image-level MSE and cosine metrics, plus averaged raw predicted vectors.
    """
    import numpy as np

    if len(predictions) != len(target_image_features) * repeats:
        raise RuntimeError("Prediction repetition/group coverage differs")
    mean_prediction = predictions.reshape(len(target_image_features), repeats, -1).mean(
        axis=1
    )
    norms = np.linalg.norm(mean_prediction, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(mean_prediction).all():
        raise RuntimeError("Invalid zero/nonfinite predicted image feature")
    cosine = ((mean_prediction / norms) * target_image_features).sum(axis=1)
    mse = np.square(mean_prediction - target_image_features).mean(axis=1)
    return {
        "mean_image_mse": float(mse.mean()),
        "mean_image_cosine": float(cosine.mean()),
        "per_image_mse": mse.tolist(),
        "per_image_cosine": cosine.tolist(),
    }, mean_prediction


def resized(tensor):
    """Convert native RGB tensors to the target encoder geometry.

    Parameters
    ----------
    tensor : torch.Tensor of shape (batch, 3, height, width)
        MindEye2 RGB values in the interval [0, 1].

    Returns
    -------
    torch.Tensor
        Float32 antialiased bicubic RGB tensor, shape (batch, 3, 224, 224).
    """
    import torch
    import torch.nn.functional as F

    if tensor.shape[1] != 3 or not torch.isfinite(tensor).all():
        raise ValueError("Expected finite RGB pixels before scoring")
    if tensor.min() < -0.001 or tensor.max() > 1.001:
        raise ValueError(
            "Released pixel range is not [0,1]; stop rather than silently renormalize"
        )
    return F.interpolate(
        tensor.float(),
        size=(224, 224),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(0, 1)


def embeddings(tensor, processor, model, device, batch_size=16):
    """Encode normalized MindEye2 RGB values with frozen projected CLIP.

    Parameters
    ----------
    tensor : torch.Tensor of shape (batch, 3, 224, 224)
        Resized unit-range RGB images.
    processor : transformers.CLIPProcessor
        Pinned image processor with slow preprocessing.
    model : transformers.CLIPModel
        Frozen B/32 model with projection head.
    device : str
        PyTorch device for encoding.

    Returns
    -------
    ndarray of shape (batch, 512)
        L2-normalized projected CLIP B/32 embeddings.
    """
    import torch
    import torch.nn.functional as F

    batches = []
    for begin in range(0, len(tensor), batch_size):
        pixels = processor(
            images=list(tensor[begin : begin + batch_size]),
            return_tensors="pt",
            do_rescale=False,
        )["pixel_values"].to(device)
        with torch.inference_mode():
            features = model.get_image_features(pixel_values=pixels)
            # Newer transformers may wrap projected features in ModelOutput.
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            features = F.normalize(features, dim=-1)
        batches.append(features.cpu().numpy())
    return np.concatenate(batches)


def fit_profile(
    release, output, clip_cache, config_path="settings/configs/nsd/input_processing.json"
):
    """Fit three linear processing arms on 128 TRAIN images and select alpha on 32 DEV images.

    Parameters
    ----------
    release : str or Path
        Root of the local MindEye2 release with wds/ and image and beta HDF5 assets.
    output : str or Path
        Directory containing the NSD membership artifacts and derived arrays.
    clip_cache : str or Path
        Local Hugging Face Hub cache containing the pinned CLIP B/32 model and processor.
    """
    import torch
    from transformers import AutoProcessor, CLIPModel

    from .data import load_config

    settings = load_config(config_path)
    sample = settings["development_profile"]
    subject = sample["subject"]
    train_images, dev_images = sample["train_images"], sample["development_images"]
    repeats = settings["trials_per_image"]
    batch_size = settings["encoder_batch_images"]
    total_images = train_images + dev_images
    path = Path(output)
    profile = json.loads((path / "frozen_pixel_profile.json").read_text())["selected"]
    if [r["role"] for r in profile] != ["train"] * train_images + [
        "dev"
    ] * dev_images or any(r["subject"] != subject for r in profile):
        raise ValueError(
            "Unexpected participant or sample counts in the development profile"
        )
    split = read_image_splits(path / "image_splits.json")["participants"][str(subject)]
    role_ids = {role: set(split[f"{role}_image_ids"]) for role in ("train", "dev")}
    if role_ids["train"] & role_ids["dev"] or any(
        r["image_id"] not in role_ids[r["role"]] for r in profile
    ):
        raise ValueError("Profile image roles disagree with the native split")
    candidate = read_trial_rows(path / "trial_rows.json")[str(subject)]
    flat = np.array(native_row_identity(profile, candidate))
    with np.load(path / "profile_pixels.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["image_ids"], [r["image_id"] for r in profile]):
            raise ValueError("Saved pixel order differs from the profile")
        pixels = archive["images"]
    if pixels.shape != (total_images, 3, 224, 224) or pixels.dtype != np.float16:
        raise ValueError("Expected the configured native pixel profile")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(settings["encoder_threads"])
    try:
        started = perf_counter()
        name = settings["encoder"]
        options = dict(
            cache_dir=clip_cache,
            revision=settings.get("revision"),
            local_files_only=True,
        )
        processor = AutoProcessor.from_pretrained(name, use_fast=False, **options)
        model = (
            CLIPModel.from_pretrained(name, **options).cpu().eval().requires_grad_(False)
        )
        targets = np.concatenate(
            [
                embeddings(
                    resized(torch.from_numpy(pixels[i : i + batch_size])),
                    processor,
                    model,
                    "cpu",
                    batch_size,
                )
                for i in range(0, len(pixels), batch_size)
            ]
        ).astype(np.float32)
        if (
            targets.shape != (total_images, 512)
            or not np.isfinite(targets).all()
            or not np.allclose(np.linalg.norm(targets, axis=1), 1, rtol=0, atol=1e-5)
        ):
            raise ValueError("Expected unit-length 512-dimensional CLIP targets")
        dest = path / "linear_profile"
        dest.mkdir(parents=True, exist_ok=True)
        np.save(dest / "targets.npy", targets)
        elapsed = perf_counter() - started
    finally:
        torch.set_num_threads(previous_threads)
    order = np.argsort(flat)
    spec = settings["beta_files"][str(subject)]
    with h5py.File(Path(release) / Path(spec["path"]).name) as handle:
        beta = handle[spec["dataset"]]
        if list(beta.shape) != spec["shape"]:
            raise ValueError("Unexpected participant beta matrix")
        values = beta[flat[order]][np.argsort(order)].astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Expected finite beta values")
    n_train = train_images * repeats
    train, dev = values[:n_train], values[n_train:]
    mean = train.mean(axis=0)
    train, dev = train - mean, dev - mean
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    standardized_train, standardized_dev = train / scale, dev / scale
    basis, pca = pca_train_basis(standardized_train, 64)
    np.savez(
        dest / "train_transform_parameters.npz", mean=mean, scale=scale, pca_basis=basis
    )
    targets_train = np.repeat(targets[:train_images].astype(np.float64), repeats, axis=0)
    arms = []
    for name, x, y in (
        ("centered_released_beta", train, dev),
        ("train_standardized", standardized_train, standardized_dev),
        (
            "train_standardized_pca64",
            standardized_train @ basis,
            standardized_dev @ basis,
        ),
    ):
        eigen = eigensystem(x)
        fits, parameters = [], {}
        for alpha in sample["ridge_penalties"]:
            pred, dual, intercept = ridge_predict(x, y, targets_train, alpha, eigen)
            dev_metrics, average = grouped_metrics(pred, targets[train_images:], repeats)
            train_metrics, _ = grouped_metrics(
                (x @ x.T) @ dual + intercept, targets[:train_images], repeats
            )
            fits.append(dict(alpha=alpha, dev=dev_metrics, train=train_metrics))
            prefix = f"alpha_{alpha:g}_"
            parameters[prefix + "dev_mean_prediction"] = average
            parameters[prefix + "dual_coefficients"] = dual
            parameters[prefix + "target_intercept"] = intercept
        minimum = min(fit["dev"]["mean_image_mse"] for fit in fits)
        chosen = max(
            (fit for fit in fits if fit["dev"]["mean_image_mse"] <= minimum + 1e-12),
            key=lambda fit: fit["alpha"],
        )
        arm = dict(
            name=name,
            feature_dimension=x.shape[1],
            alpha_fits=fits,
            selected_alpha=chosen["alpha"],
            selected_development_metrics=chosen["dev"],
            selection_is_development_only=True,
        )
        np.savez(dest / f"{name}_fits.npz", **parameters)
        write_json(dest / f"{name}.json", arm)
        arms.append(arm)
    write_json(
        dest / "summary.json",
        dict(
            status="complete_development_profile",
            arms=arms,
            pca=pca,
            target_cache_reused=False,
            target_features={"path": "targets.npy", "shape": list(targets.shape)},
            timings_seconds={"target_encoder_and_cache": elapsed},
            test_access=False,
        ),
    )
