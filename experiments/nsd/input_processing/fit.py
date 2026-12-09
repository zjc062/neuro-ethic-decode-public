"""Select exact CPU ridge probes on stimulus-disjoint NSD TRAIN and DEV sets."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import data, linear, spatial_linear

SPATIAL = "train_standardized_spatial_gaussian"
ALIGNMENTS = ("aligned", "group_misaligned")


def identity(path):
    """Locate a saved artifact and report its size without reading its contents."""
    path = Path(path)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size}


def folder(c, subject, spatial=False):
    """Locate the selected models for one participant.

    Parameters
    ----------
    c : dict
        CPU study configuration with baseline and spatial fit roots.
    subject : int
        NSD participant number.
    spatial : bool
        Select the spatial fit directory.

    Returns
    -------
    pathlib.Path
        Participant-specific fit directory.
    """
    return Path(c["spatial_output" if spatial else "output"]) / f"subj{subject:02d}"


def _selected_models(models, spatial, alphas):
    """Describe the fitted heads by their penalties and observed DEV scores."""
    expected_arms = (SPATIAL,) if spatial else linear.ARMS
    if set(models) != set(expected_arms):
        raise ValueError("Selected model has missing or unexpected processing arms")
    summary = {}
    for arm in expected_arms:
        heads = models[arm]
        if set(heads) != set(ALIGNMENTS):
            raise ValueError(
                "Selected model has missing or unexpected alignment conditions"
            )
        summary[arm] = {}
        for alignment, head in heads.items():
            if head["alpha"] != linear.select_alpha(head["dev_grid"], alphas):
                raise ValueError("Selected penalty differs from the saved DEV scores")
            summary[arm][alignment] = {
                "alpha": head["alpha"],
                "dev_grid": head["dev_grid"],
            }
    return summary


def frozen(c, subject, spatial=False):
    """Check the saved participant, split assignments and DEV-selected heads."""
    target = folder(c, subject, spatial)
    receipt = json.loads((target / "fit.json").read_text())
    if receipt["subject"] != subject or receipt["spatial"] != spatial:
        raise ValueError("Participant or processing arm differs from the fit")
    model = torch.load(
        target / "selected.pt", weights_only=True, map_location="cpu", mmap=True
    )
    if model["subject"] != subject or model["supports"] != data.subject_supports(
        c, subject
    ):
        raise ValueError(
            "Selected model belongs to a different participant or TRAIN/DEV split"
        )
    train = model["supports"]["train"]
    ids = train["image_ids"]
    features = data.training_targets(c, ids)
    target_mean = linear.join_targets(features, ids, train).mean(dim=0)
    if target_mean.shape != model["intercept"].shape or not torch.allclose(
        target_mean, model["intercept"], atol=1e-13, rtol=1e-12
    ):
        raise ValueError("Training targets differ from the fitted target mean")
    summary = _selected_models(model["models"], spatial, c["ridge_alphas"])
    if "selected_models" in receipt and receipt["selected_models"] != summary:
        raise ValueError("Stored fit differs from the recorded DEV selection")
    result = {"subject": subject, "spatial": spatial, "selected_models": summary}
    if spatial:
        smoothing = c["spatial_smoothing"]
        saved_smoothing = model.get("spatial_smoothing")
        if saved_smoothing is None:
            # Original checkpoints used the paper's published smoothing settings.
            saved_smoothing = json.loads(data.DEFAULT_CONFIG.read_text())[
                "spatial_smoothing"
            ]
        if (
            saved_smoothing != smoothing
            or receipt.get("spatial_smoothing", smoothing) != smoothing
        ):
            raise ValueError("Spatial smoothing settings differ from the fitted model")
        result["spatial_smoothing"] = smoothing
        if "baseline_models" in receipt:
            result["baseline_models"] = receipt["baseline_models"]
    return result


def _baseline_statistics(c, subject, train):
    ids = train["image_ids"]
    features = data.training_targets(c, ids)
    y, intercept, _ = linear.paired_targets(
        features, ids, train, subject, assignments_path=c["image_assignments"]
    )
    beta = data.load_beta_rows(c, subject, train["row_ids"])
    cov = linear.fit_covariance(beta, train, chunk_rows=c["chunk_rows"])
    basis, _ = linear.fit_pca64(linear.standardized_gram(cov))
    rhs = linear.fit_rhs(beta, cov, y, intercept, chunk_rows=c["chunk_rows"])
    return cov, rhs, intercept, basis


def _native_mixing(c, subject):
    mapping = c["ordered_voxels"][str(subject)]
    ijk = _ordered_coordinates(c, subject)
    return spatial_linear.operator(
        ijk, mapping["volume_shape"], **c["spatial_smoothing"]
    )[0]


def _select(gram, rhs, intercept, dev_design, dev, dev_targets, temp, alphas):
    metrics = {name: [] for name in ALIGNMENTS}
    for alpha in alphas:
        weights, _ = linear.solve_ridge(gram, rhs, alpha)
        predicted = dev_design @ weights + intercept
        for j, name in enumerate(ALIGNMENTS):
            report, _ = linear.grouped_metrics(
                predicted[:, j * 512 : (j + 1) * 512], dev, dev_targets, dev["image_ids"]
            )
            metrics[name].append(
                {"alpha": alpha, "mean_image_mse": report["mean_image_mse"]}
            )
        torch.save(weights, temp / f"{alpha:g}.pt")
        del weights
    result = {}
    for j, name in enumerate(ALIGNMENTS):
        alpha = linear.select_alpha(metrics[name], alphas)
        weights = torch.load(
            temp / f"{alpha:g}.pt", weights_only=True, map_location="cpu"
        )
        result[name] = {
            "alpha": alpha,
            "weights": weights[:, j * 512 : (j + 1) * 512].clone(),
            "dev_grid": metrics[name],
        }
    return result


def _fit(c, subject, spatial):
    if subject not in c["subjects"]:
        raise ValueError(f"Participant {subject} is absent from the study settings")
    torch.set_num_threads(c["fit_threads"])
    targets_at_start = data.target_identity(c)
    supports = data.subject_supports(c, subject)
    train, dev = supports["train"], supports["dev"]
    dest = folder(c, subject, spatial)
    if dest.exists():
        raise FileExistsError(f"Fit already exists at {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        out = root / "subject"
        out.mkdir()
        if spatial:
            ref = frozen(c, subject)
            baseline = folder(c, subject)
            stats = torch.load(
                baseline / "statistics.pt", weights_only=True, map_location="cpu"
            )
            cov, rhs, intercept = stats["covariance"], stats["rhs"], stats["intercept"]
            if cov["fit_support"] != train:
                raise ValueError("Spatial transform belongs to different TRAIN trials")
            basis = None
            mixing = _native_mixing(c, subject)
            arms = (SPATIAL,)
        else:
            cov, rhs, intercept, basis = _baseline_statistics(c, subject, train)
            torch.save(
                {"covariance": cov, "rhs": rhs, "intercept": intercept},
                out / "statistics.pt",
            )
            mixing = None
            arms = linear.ARMS
        beta = data.load_beta_rows(c, subject, dev["row_ids"])
        targets = data.training_targets(c, dev["image_ids"])
        models = {}
        for arm in arms:
            base_arm = linear.ARMS[1] if spatial else arm
            gram, cross = linear.arm_statistics(cov, rhs, base_arm, pca_basis=basis)
            design = linear.transform(beta, cov, base_arm, basis)
            if spatial:
                gram, cross = spatial_linear.sufficient_statistics(gram, cross, mixing)
                design = spatial_linear.mix_rows(design, mixing)
            models[arm] = _select(
                gram, cross, intercept, design, dev, targets, root, c["ridge_alphas"]
            )
            del gram, cross, design
        transform = {key: cov[key] for key in ("mean", "scale", "voxels")}
        torch.save(
            {
                "subject": subject,
                "supports": supports,
                "transform": transform,
                "basis": basis,
                "intercept": intercept[:512],
                "models": models,
                "mixing": mixing,
                **({"spatial_smoothing": c["spatial_smoothing"]} if spatial else {}),
            },
            out / "selected.pt",
        )
        if data.target_identity(c) != targets_at_start:
            raise ValueError("TRAIN/DEV targets changed during fitting")
        receipt = {
            "subject": subject,
            "spatial": spatial,
            "selected_models": _selected_models(models, spatial, c["ridge_alphas"]),
        }
        if spatial:
            receipt["baseline_models"] = ref["selected_models"]
            receipt["spatial_smoothing"] = c["spatial_smoothing"]
        (out / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")
        os.rename(out, dest)
    return receipt


def fit(config_path, subject):
    """Fit three processing arms with aligned and image-group-misaligned training targets.

    Parameters
    ----------
    config_path : path-like
        CPU study configuration with beta files, train/dev image assignments and CLIP B/32 targets.
    subject : int
        NSD subject 1, 2, 5 or 7.

    Returns
    -------
    dict
        Identities of the six DEV-selected models and their shared TRAIN statistics.
    """
    return _fit(data.load_config(config_path), int(subject), False)


def fit_spatial(config_path, subject):
    """Fit the fixed mask-normalized Gaussian after the baseline TRAIN standardization.

    Parameters
    ----------
    config_path : path-like
        CPU study configuration with verified voxel coordinates and baseline fit paths.
    subject : int
        Participant whose coordinates, frozen covariance and training targets are paired.

    Returns
    -------
    dict
        Identities of the fitted aligned and mismatched heads and their baseline fit.
    """
    return _fit(data.load_config(config_path), int(subject), True)


def _ordered_coordinates(c, subject):
    """Read the saved coordinate array in the native ROI's row-major ordering."""
    mapping = c["ordered_voxels"][str(subject)]
    coords = np.load(mapping["path"], allow_pickle=False)
    if coords.dtype.kind not in "iu" or coords.shape != (
        c["beta_files"][str(subject)]["shape"][1],
        3,
    ):
        raise ValueError(
            "Coordinates must cover the released voxel columns in native order"
        )
    flat = np.ravel_multi_index(coords.T, mapping["volume_shape"])
    if np.any(flat[1:] <= flat[:-1]):
        raise ValueError("Coordinates must be unique and in native ROI order")
    return coords


def prepare_coordinates(config_path):
    """Reproduce the NSD voxel-column order from the native ROI masks.

    Parameters
    ----------
    config_path : path-like
        Study settings with each subject's nsdgeneral NIfTI mask, coordinate
        destination, expected geometry and voxel count.

    Returns
    -------
    list of pathlib.Path
        Four checked integer voxel-coordinate arrays in the released beta column order.
    """
    c = data.load_config(config_path)
    paths = []
    for subject in c["subjects"]:
        mapping = c["ordered_voxels"][str(subject)]
        path = Path(mapping["path"])
        saved = _ordered_coordinates(c, subject) if path.exists() else None
        if saved is None or Path(mapping["mask"]).exists():
            import nibabel as nib

            mask = nib.load(mapping["mask"])
            if list(mask.shape) != mapping["volume_shape"] or not np.allclose(
                mask.affine, mapping["affine"], atol=1e-6, rtol=0
            ):
                raise ValueError("Unexpected NSD mask geometry")
            coords = np.ascontiguousarray(
                np.argwhere(mask.get_fdata() == 1), dtype=np.int32
            )
            if len(coords) != c["beta_files"][str(subject)]["shape"][1]:
                raise ValueError(
                    "ROI and released beta matrix have different voxel counts"
                )
            if saved is not None:
                if not np.array_equal(saved, coords):
                    raise ValueError("Supplied coordinates differ from the native ROI")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as temp:
                    staged = Path(temp) / path.name
                    np.save(staged, coords, allow_pickle=False)
                    os.link(staged, path)
        paths.append(path)
    return paths
