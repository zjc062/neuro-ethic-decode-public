"""Select exact CPU ridge probes on stimulus-disjoint NSD TRAIN and DEV sets."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..full import linear, spatial_linear
from . import data

SPATIAL = "train_standardized_spatial_gaussian"
ALIGNMENTS = ("aligned", "group_misaligned")


def identity(path):
    """Identify a file by its complete byte contents.

    Parameters
    ----------
    path : path-like
        File to identify by its contents.

    Returns
    -------
    dict
        Absolute path, size in bytes and SHA256 digest.
    """
    path = Path(path)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha}


def _check_file(path, digest):
    if identity(path)["sha256"] != digest:
        raise ValueError(f"Input no longer matches its frozen identity: {path}")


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


def frozen(c, subject, spatial=False):
    """Validate a published fit against its target bank and selected-model digest.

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
    dict
        Participant identity and checksums for the frozen artifacts.
    """
    target = folder(c, subject, spatial)
    receipt = json.loads((target / "fit.json").read_text())
    if receipt["subject"] != subject or receipt["spatial"] != spatial:
        raise ValueError("Participant or processing arm differs from the fit")
    if receipt["targets_sha256"] != data.target_identity(c):
        raise ValueError("Fit belongs to a different TRAIN/DEV target bank")
    _check_file(target / "selected.pt", receipt["selected_sha256"])
    return receipt


def _baseline_statistics(c, subject, train):
    ids = train["image_ids"]
    features = data.training_targets(c, ids)
    y, intercept, _ = linear.paired_targets(features, ids, train, subject)
    beta = data.load_beta_rows(c, subject, train["row_ids"])
    cov = linear.fit_covariance(beta, train, chunk_rows=c["chunk_rows"])
    basis, _ = linear.fit_pca64(linear.standardized_gram(cov))
    rhs = linear.fit_rhs(beta, cov, y, intercept, chunk_rows=c["chunk_rows"])
    return cov, rhs, intercept, basis


def _native_mixing(c, subject):
    mapping = c["ordered_voxels"][str(subject)]
    _check_file(mapping["path"], mapping["sha256"])
    ijk = np.load(mapping["path"], allow_pickle=False)
    if ijk.shape != (c["beta_files"][str(subject)]["shape"][1], 3):
        raise ValueError(
            "Coordinate array must cover every released voxel column in order"
        )
    return spatial_linear.operator(ijk, mapping["volume_shape"])[0]


def _select(gram, rhs, intercept, dev_design, dev, dev_targets, temp):
    metrics = {name: [] for name in ALIGNMENTS}
    for alpha in linear.ALPHAS:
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
        alpha = linear.select_alpha(metrics[name])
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
        raise ValueError("Expected NSD participant 1, 2, 5 or 7")
    torch.set_num_threads(2)
    spec = c["beta_files"][str(subject)]
    _check_file(spec["path"], spec["sha256"])
    targets_sha = data.target_identity(c)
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
            _check_file(baseline / "statistics.pt", ref["statistics_sha256"])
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
            models[arm] = _select(gram, cross, intercept, design, dev, targets, root)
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
            },
            out / "selected.pt",
        )
        if data.target_identity(c) != targets_sha:
            raise ValueError("TRAIN/DEV targets changed during fitting")
        receipt = {
            "subject": subject,
            "spatial": spatial,
            "targets_sha256": targets_sha,
            "selected_sha256": identity(out / "selected.pt")["sha256"],
        }
        if spatial:
            receipt["baseline_selected_sha256"] = ref["selected_sha256"]
        else:
            receipt["statistics_sha256"] = identity(out / "statistics.pt")["sha256"]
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


def prepare_coordinates(config_path):
    """Reproduce the verified NSD voxel-column order from the native ROI masks.

    Parameters
    ----------
    config_path : path-like
        Study settings with each subject's nsdgeneral NIfTI mask, coordinate
        destination and pinned SHA256 established by the 16-TRAIN-trial audit.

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
        if path.exists():
            _check_file(path, mapping["sha256"])
        else:
            import nibabel as nib

            mask = nib.load(mapping["mask"])
            if list(mask.shape) != mapping["volume_shape"] or not np.allclose(
                mask.affine, mapping["affine"], atol=1e-6, rtol=0
            ):
                raise ValueError("Unexpected NSD mask geometry")
            coords = np.argwhere(mask.get_fdata(dtype=np.float64) == 1).astype(np.int32)
            # The audited format is a C-contiguous int32 array in native index order.
            coords = np.ascontiguousarray(coords)
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                staged = Path(temp) / path.name
                np.save(staged, coords, allow_pickle=False)
                _check_file(staged, mapping["sha256"])
                os.link(staged, path)
        paths.append(path)
    return paths
