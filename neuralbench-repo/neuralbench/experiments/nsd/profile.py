"""Measure the full-size NSD FP64 ridge primitives on subject 1's training trials."""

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
    from .full import linear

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

    from .training.fit import identity

    path = directory / f"{name}.pt"
    seal_path = path.with_suffix(".json")
    with _measure(timings, name + "_checkpoint_IO"):
        torch.save(payload, path)
        seal_path.write_text(json.dumps(identity(path)))
    with _measure(timings, name + "_checkpoint_reload"):
        if json.loads(seal_path.read_text()) != identity(path):
            raise OSError(f"Profile checkpoint digest changed at {path}")
        torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    path.unlink()
    seal_path.unlink()


def _profile_solver(
    beta, train_support, prediction_rows, chunk_rows, timings, checkpoints
):
    import torch

    from .full import linear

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
    with _measure(timings, "synthetic_1024_target_RHS"):
        rows = torch.arange(len(beta), dtype=torch.float64)[:, None]
        columns = torch.arange(1024, dtype=torch.float64)[None, :]
        y = torch.sin((rows + 1) * (columns + 1) * 0.000173) / 1024**0.5
        rhs = linear.fit_rhs(beta, covariance, y, y.mean(0), chunk_rows=chunk_rows)
        del y

    _checkpoint("synthetic_1024_target_RHS", rhs, timings, checkpoints)
    solves, predictions = [], []
    for arm in linear.ARMS:
        gram, arm_rhs = linear.arm_statistics(covariance, rhs, arm, pca_basis=basis)
        for alpha in linear.ALPHAS:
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
                    torch.zeros(1024, dtype=torch.float64),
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
        Path to the baseline training JSON. Its subject 1 split and candidate
        mapping identify the physical HDF5 rows and voxel order. Paths resolve
        from the project root.
    target_profile : str
        Path to the 160-image CPU development profile's JSON summary. Its
        measured CLIP encoding time supplies the 37,000-image extrapolation.
    output : str
        Destination JSON file for the completed timing report.

    Returns
    -------
    dict
        Phase durations in seconds, PCA reconstruction errors and measurements
        for three ridge penalties per arm. All solves use a deterministic
        1,024-column sinusoidal right-hand side and FP64 CPU arithmetic.
        Prediction timings use a prefix of training rows of the same length
        as the development split. Checkpoint I/O includes serialization and a
        full-file hash. Reload time is measured separately on the output filesystem.
    """
    import torch

    from .training import data

    cfg = data.load_config(study_config)
    prior = json.loads(Path(target_profile).read_text())
    target_seconds = prior["timings_seconds"]["target_encoder_and_cache"]
    if (
        prior["target_features"]["shape"] != [160, 512]
        or prior["target_cache_reused"] is not False
        or not 0 < target_seconds < 600
    ):
        raise ValueError(
            "Expected a fresh 160-image CPU encoding profile under 600 seconds"
        )

    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    start = monotonic()
    timings: dict[str, float] = {}
    supports = data.subject_supports(cfg, 1)
    with _measure(timings, "TRAIN_beta_loading"):
        beta = data.load_beta_rows(cfg, 1, supports["train"]["row_ids"])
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
        )
    report.update(
        status="passed_complete_CPU_engineering_profile",
        subject=1,
        support=supports["train"],
        voxels=beta.shape[1],
        runtime=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            device="cpu",
            dtype="float64",
            intraop=2,
            interop=1,
        ),
        CPU_target_encoding_evidence=dict(
            images=160,
            cpus=1,
            seconds=target_seconds,
            cache_reused=False,
            unbuffered_37000_image_CPU_seconds=target_seconds * 37000 / 160,
            twice_37000_image_CPU_seconds=2 * target_seconds * 37000 / 160,
        ),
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
