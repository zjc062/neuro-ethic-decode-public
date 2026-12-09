"""CPU latency of a development-selected CBraMod retrieval model."""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from ..artifact_paths import renamed_keyword, renamed_path

_REPOSITORY = Path(__file__).resolve().parents[2]
_PROFILE_SETTINGS = _REPOSITORY / "settings/configs/things_eeg2/inference_time.json"
_TRAINING_SETTINGS = _REPOSITORY / "settings/configs/things_eeg2/cbramod_pretraining.json"


def _model_protocol(training_config):
    training = json.loads(Path(training_config).read_text())
    retrieval = json.loads((_REPOSITORY / training["base_config"]).read_text())
    return {
        "epochs": training["epochs"],
        "dropout": training["dropout"],
        "seed": retrieval["seed"],
    }


def load_frozen_model(
    checkpoint: str | Path,
    completion: str | Path,
    device: str = "cpu",
    *,
    subject: int | None = None,
    training_config: str | Path = _TRAINING_SETTINGS,
):
    """Restore the development-selected pretrained CBraMod checkpoint.

    Parameters
    ----------
    checkpoint : str or pathlib.Path
        Best-epoch PyTorch checkpoint from a 50-epoch fine-tuning run.
    completion : str or pathlib.Path
        Training report identifying the selected epoch and model configuration.
    device : str
        Device on which to evaluate the restored model.
    subject : int, optional
        When specified, require a checkpoint trained for this participant.
    training_config : str or pathlib.Path
        CBraMod fitting settings providing the expected epochs, dropout and seed.

    Returns
    -------
    torch.nn.Module
        Frozen encoder and retrieval head in evaluation mode. Input has shape
        (batch, 63 channels, 200 samples); output has shape (batch, 512).
    """
    import torch

    from .cbramod_pretraining import RetrievalModel
    from .retrieval import same_retrieval_config

    protocol = _model_protocol(training_config)
    completed = json.loads(Path(completion).read_text())
    if (
        completed["arm"] != "pretrained"
        or completed["epochs_completed"] != protocol["epochs"]
    ):
        raise ValueError(
            "Expected a completed pretrained-arm fit matching the training settings"
        )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if (
        not same_retrieval_config(config, completed["config"])
        or saved["epoch"] != completed["best_epoch"]
        or saved["arm"] != completed["arm"]
        or config["seed"] != protocol["seed"]
        or config["dropout"] != protocol["dropout"]
        or (subject is not None and config.get("subject") != subject)
    ):
        raise ValueError(
            "Expected the development-selected checkpoint for the completed fit"
        )
    model = RetrievalModel(seed=config["seed"], dropout=config["dropout"])
    model.load_state_dict(saved["model"], strict=True)
    return model.requires_grad_(False).to(device).eval()


def _first_fit_trial(trials_file: Path, epochs: Path, subject: int):
    """Read the first eligible FIT row in the trial table and its cached EEG window."""
    import numpy as np
    import torch

    with trials_file.open(newline="") as stream:
        trial = next(
            (
                row
                for row in csv.DictReader(stream)
                if row["fit_eligible"].lower() in {"true", "1"}
            ),
            None,
        )
    if trial is None or trial["partition"] != "fit" or int(trial["subject"]) != subject:
        raise ValueError(
            f"Expected the first eligible fitting trial for participant {subject}"
        )
    windows = np.load(epochs, mmap_mode="r", allow_pickle=False)
    row = int(trial["epoch_row"])
    if (
        windows.shape[1:] != (63, 200)
        or windows.dtype != np.float32
        or not 0 <= row < len(windows)
    ):
        raise ValueError("Expected a trial row in the cached float32 63 x 200 epochs")
    values = torch.from_numpy(windows[row : row + 1].copy())
    if not torch.isfinite(values).all():
        raise ValueError("The selected fitting trial contains nonfinite values")
    return trial, values


def _measure(model, values, warmup_forwards, timed_forwards):
    """Time the configured number of forwards on one resident batch."""
    import numpy as np
    import torch

    if warmup_forwards < 0 or timed_forwards < 1:
        raise ValueError(
            "Timing requires a nonnegative warmup and at least one measured forward"
        )
    with torch.inference_mode():
        start = time.perf_counter()
        for _ in range(warmup_forwards):
            model(values)
        warmup = time.perf_counter() - start
        latencies = []
        for _ in range(timed_forwards):
            tick = time.perf_counter_ns()
            embedding = model(values)
            latencies.append((time.perf_counter_ns() - tick) / 1e6)
    if embedding.shape != (1, 512) or not torch.isfinite(embedding).all():
        raise ValueError("Expected a finite 512-dimensional image embedding")
    return {
        "warmup_forwards": warmup_forwards,
        "warmup_seconds": warmup,
        "timed_forwards": len(latencies),
        "latency_ms": latencies,
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.quantile(latencies, 0.95)),
        "mean_latency_ms": float(np.mean(latencies)),
    }


@renamed_keyword("manifest", "trials_file")
def run(
    trials_file: str,
    epochs: str,
    checkpoint: str,
    completion: str,
    output: str,
    config: str | Path = _PROFILE_SETTINGS,
) -> dict:
    """Measure frozen embedding latency on a participant's first eligible fitting trial.

    Parameters
    ----------
    trials_file : str
        Trial CSV from EEG preparation. The selected row has a true
        ``fit_eligible`` field, ``partition="fit"``, and the configured participant number.
    epochs : str
        Float32 NumPy array of baseline-corrected EEG in microvolts divided by
        100. Shape (trials, 63 channels, 200 samples) at 200 Hz. Its first axis
        is indexed by ``epoch_row`` from the trial table.
    checkpoint, completion : str
        The participant's development-selected pretrained-arm checkpoint and
        its completed training report.
    output : str
        New JSON file for the timing and memory measurements.
    config : str or pathlib.Path
        Timing protocol, including participant, training settings, CPU threads and repetitions.

    Returns
    -------
    dict
        Profile including all warmed latency measurements in milliseconds
        and their median, mean and 95th percentile. Each interval covers one
        batch-one forward pass to a 512-dimensional embedding on the configured CPU
        threads. Process peak RSS in MiB includes startup and checkpoint loading.
    """
    # Other experiment stages can already have initialized Torch's thread pool.
    # A fresh process also gives the profile its own peak-RSS measurement.
    trials_path = renamed_path(trials_file, "trials.csv", "trial_manifest.csv")
    settings = json.loads(Path(config).read_text())
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        return pool.submit(
            _profile_process,
            trials_path,
            epochs,
            checkpoint,
            completion,
            output,
            settings,
        ).result()


def _profile_process(trials_file, epochs, checkpoint, completion, output, settings):
    """Measure a single model in an isolated process with its own PyTorch thread pool."""
    # The original profile imported NeuralBench while the worker unpickled this
    # function. Include its startup in peak RSS and keep it outside the timer.
    import neuralbench  # noqa: F401

    started = time.perf_counter()
    import resource

    import torch

    destination = Path(output)
    if destination.exists():
        raise FileExistsError(destination)
    affinity = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    threads = settings["cpu_threads"]
    interop = settings["interop_threads"]
    if threads < 1 or interop < 1 or (affinity is not None and len(affinity) < threads):
        raise ValueError(
            f"The profile requires {threads} available CPU threads and positive thread counts"
        )
    measured_cpus = affinity[:threads] if affinity is not None else None
    subject = settings["participant"]
    training = _REPOSITORY / settings["training_config"]
    try:
        if measured_cpus is not None:
            os.sched_setaffinity(0, measured_cpus)
        torch.set_num_threads(threads)
        if torch.get_num_interop_threads() != interop:
            torch.set_num_interop_threads(interop)
        tick = time.perf_counter()
        model = load_frozen_model(
            checkpoint, completion, subject=subject, training_config=training
        )
        load_seconds = time.perf_counter() - tick
        trial, values = _first_fit_trial(trials_file, Path(epochs), subject)
        timing = _measure(
            model, values, settings["warmup_forwards"], settings["timed_forwards"]
        )
    finally:
        if affinity is not None:
            os.sched_setaffinity(0, affinity)

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    peak_mib = peak_rss / (1024**2 if sys.platform == "darwin" else 1024)
    cpu_model = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu_model = next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu_model,
        )
    report = {
        "status": "complete_engineering_profile",
        "scope": f"Participant {subject}, one fitting trial, frozen CBraMod forward to image embedding",
        "subject": subject,
        "seed": _model_protocol(training)["seed"],
        "batch_size": 1,
        "input_shape": list(values.shape),
        "trial_identity": {
            key: trial[key] for key in ("subject", "epoch_row", "query_id", "partition")
        },
        "device": "cpu",
        "precision": "float32, eval, inference_mode",
        "input_units": "200 Hz baseline-corrected EEG in microvolts divided by 100",
        "model_load_seconds": load_seconds,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "cpu_affinity": measured_cpus,
        "cpu_model": cpu_model,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("numpy", "torch", "braindecode")},
        "whole_process_peak_rss_mib": peak_mib,
        "gpu_memory_bytes": None,
        "memory_scope": "Whole-process peak, including model loading and input preparation",
        **timing,
        "total_seconds": time.perf_counter() - started,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / "profile.json"
        pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.link(pending, destination)
    return report
