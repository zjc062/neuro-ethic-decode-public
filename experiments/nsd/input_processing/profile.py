"""Measure the full-size NSD FP64 ridge primitives on the configured participant's training trials."""

import json
import os
import platform
import resource
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic


@contextmanager
def _measure(timings, name):
    start = monotonic()
    yield
    timings[name] = monotonic() - start


def _reconstruction(beta, covariance, basis, retained_fraction, chunk_rows):
    from . import linear

    inverse_error = reconstruction_error = retained_energy = total_energy = 0.0
    for begin in range(0, len(beta), chunk_rows):
        block = beta[begin : begin + chunk_rows]
        z = linear.transform(block, covariance, linear.ARMS[1])
        kept = (z @ basis) @ basis.T
        residual = z - kept
        inverse_error = max(
            inverse_error,
            float((z * covariance["scale"] + covariance["mean"] - block).abs().max()),
        )
        reconstruction_error = max(
            reconstruction_error, float((kept + residual - z).abs().max())
        )
        retained_energy += float(kept.square().sum())
        total_energy += float(z.square().sum())

    variance_error = abs(retained_energy / total_energy - retained_fraction)
    if inverse_error > 1e-10 or reconstruction_error > 1e-10 or variance_error > 1e-8:
        raise ArithmeticError(
            "Training-row scaling or PCA reconstruction exceeds FP64 tolerance"
        )
    return {
        "inverse_error": inverse_error,
        "reconstruction_error": reconstruction_error,
        "variance_error": variance_error,
    }


def _checkpoint(name, payload, timings, directory):
    """Time serialization, content verification and a fresh CPU checkpoint read."""
    import torch

    def same_value(expected, actual):
        if type(expected) is not type(actual):
            return False
        if isinstance(expected, torch.Tensor):
            return expected.dtype == actual.dtype and torch.equal(expected, actual)
        if isinstance(expected, dict):
            return expected.keys() == actual.keys() and all(
                same_value(expected[key], actual[key]) for key in expected
            )
        if isinstance(expected, (tuple, list)):
            return len(expected) == len(actual) and all(map(same_value, expected, actual))
        return expected == actual

    path = directory / f"{name}.pt"
    with _measure(timings, name + "_checkpoint_IO"):
        torch.save(payload, path)
    with _measure(timings, name + "_checkpoint_reload"):
        loaded = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not same_value(payload, loaded):
            raise OSError(f"Reloaded checkpoint values differ at {path}")
    path.unlink()


def _profile_solver(
    beta,
    train_support,
    prediction_rows,
    chunk_rows,
    timings,
    checkpoints,
    target_dimensions,
    alphas,
):
    import torch

    from . import linear

    with _measure(timings, "TRAIN_covariance"):
        covariance = linear.fit_covariance(beta, train_support, chunk_rows=chunk_rows)
    _checkpoint("TRAIN_covariance", covariance, timings, checkpoints)
    with _measure(timings, "TRAIN_PCA64"):
        basis, pca = linear.fit_pca64(linear.standardized_gram(covariance))
    _checkpoint(
        "TRAIN_PCA64",
        dict(
            mean=covariance["mean"],
            scale=covariance["scale"],
            pca_basis=basis,
            voxels=covariance["voxels"],
            fit_support=train_support,
            pca_report=pca,
        ),
        timings,
        checkpoints,
    )
    with _measure(timings, "all_TRAIN_reconstruction"):
        reconstruction = _reconstruction(
            beta, covariance, basis, pca["train_variance_retained_fraction"], chunk_rows
        )
    _checkpoint("all_TRAIN_reconstruction", reconstruction, timings, checkpoints)
    rhs_label = f"synthetic_{target_dimensions}_target_RHS"
    with _measure(timings, rhs_label):
        rows = torch.arange(len(beta), dtype=torch.float64)[:, None]
        columns = torch.arange(target_dimensions, dtype=torch.float64)[None, :]
        y = torch.sin((rows + 1) * (columns + 1) * 0.000173) / target_dimensions**0.5
        rhs = linear.fit_rhs(beta, covariance, y, y.mean(0), chunk_rows=chunk_rows)
        del y

    _checkpoint(rhs_label, rhs, timings, checkpoints)
    solves, predictions = [], []
    for arm in linear.ARMS:
        gram, arm_rhs = linear.arm_statistics(covariance, rhs, arm, pca_basis=basis)
        for alpha in alphas:
            with _measure(timings, f"solve_{arm}_{alpha:g}"):
                weights, measurement = linear.solve_ridge(gram, arm_rhs, alpha)
                solves.append({**measurement, "arm": arm})
            _checkpoint(
                f"solve_{arm}_{alpha:g}",
                {"weights": weights, "measurement": solves[-1]},
                timings,
                checkpoints,
            )
            name = f"predict_{arm}_{alpha:g}"
            with _measure(timings, name):
                prediction = linear.predict(
                    beta[:prediction_rows],
                    covariance,
                    arm,
                    weights,
                    torch.zeros(target_dimensions, dtype=torch.float64),
                    basis,
                    chunk_rows=chunk_rows,
                )
                if not torch.isfinite(prediction).all():
                    raise ArithmeticError(
                        f"Nonfinite predictions for {arm} at alpha {alpha}"
                    )
                del prediction, weights
            predictions.append(
                dict(arm=arm, alpha=alpha, rows=prediction_rows, seconds=timings[name])
            )
            _checkpoint(name, predictions[-1], timings, checkpoints)
        del gram, arm_rhs
    return dict(
        pca=pca, reconstruction=reconstruction, solves=solves, predictions=predictions
    )


def profile(study_config: str, target_profile: str, output: str) -> dict:
    """Time the three full-size ridge solver arms on the training beta rows.

    Parameters
    ----------
    study_config : str
        Path to the baseline training JSON. Its participant split and candidate
        mapping identify the physical HDF5 rows and voxel order. Paths resolve
        from the project root.
    target_profile : str
        Path to the CPU development profile's JSON summary. Its measured CLIP
        encoding time is extrapolated to the configured target bank.
    output : str
        Destination JSON file for the completed timing report.

    Returns
    -------
    dict
        Phase durations in seconds, PCA reconstruction errors and measurements
        for the configured ridge penalties. All solves use a deterministic
        sinusoidal right-hand side and FP64 CPU arithmetic.
        Prediction timings use a prefix of training rows of the same length
        as the development split. Checkpoint I/O times serialization. Reload timing includes a value comparison.
    """
    import torch

    from . import data

    cfg = data.load_config(study_config)
    profile_settings = cfg["cpu_profile"]
    subject = cfg["development_profile"]["subject"]
    sample_images = cfg["profile_target_count"]
    projected_images = cfg["training_target_count"] + cfg["test_target_count"]
    prior = json.loads(Path(target_profile).read_text())
    target_seconds = prior["timings_seconds"]["target_encoder_and_cache"]
    if (
        prior["target_features"]["shape"]
        != [sample_images, profile_settings["feature_dimensions"]]
        or prior["target_cache_reused"] is not False
        or not 0 < target_seconds < profile_settings["max_encoding_seconds"]
    ):
        raise ValueError(
            "The target encoding profile must use the configured sample size and time limit without reusing a cache"
        )

    torch.set_num_threads(cfg["fit_threads"])
    if torch.get_num_interop_threads() != profile_settings["interop_threads"]:
        torch.set_num_interop_threads(profile_settings["interop_threads"])
    start = monotonic()
    timings: dict[str, float] = {}
    supports = data.subject_supports(cfg, subject)
    with _measure(timings, "TRAIN_beta_loading"):
        beta = data.load_beta_rows(cfg, subject, supports["train"]["row_ids"])
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        report = _profile_solver(
            beta,
            supports["train"],
            supports["dev"]["rows"],
            cfg["chunk_rows"],
            timings,
            Path(tmp),
            profile_settings["synthetic_target_dimensions"],
            cfg["ridge_alphas"],
        )
    report.update(
        status="passed_complete_CPU_engineering_profile",
        subject=subject,
        support=supports["train"],
        voxels=beta.shape[1],
        runtime=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            device="cpu",
            dtype="float64",
            intraop=cfg["fit_threads"],
            interop=profile_settings["interop_threads"],
        ),
        CPU_target_encoding_evidence={
            "images": sample_images,
            "cpus": cfg["encoder_threads"],
            "seconds": target_seconds,
            "cache_reused": False,
            f"unbuffered_{projected_images}_image_CPU_seconds": target_seconds
            * projected_images
            / sample_images,
            f"twice_{projected_images}_image_CPU_seconds": 2
            * target_seconds
            * projected_images
            / sample_images,
        },
        real_target_head_fits=0,
        DEV_outcomes=False,
        TEST_access=False,
        timings_seconds=timings,
        elapsed_seconds=monotonic() - start,
        peak_process_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_process_RSS_unit="bytes" if platform.system() == "Darwin" else "KiB",
    )
    with NamedTemporaryFile("w", dir=destination.parent, delete=False) as stream:
        report_file = Path(stream.name)
    try:
        report_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.replace(report_file, destination)
    finally:
        report_file.unlink(missing_ok=True)
    return report
