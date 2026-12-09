"""TRAIN/VAL-only GPU timing and persistence checks for the ZuCo clipping learner."""

import copy
import math
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .calibration import fit as access_fit
from .clipping import (
    BATCH,
    EPOCHS,
    SEED,
    ClippingFold,
    configure_cuda,
    learner,
    update,
    validate,
)
from .clipping_data import ALIASES, ARMS, PARTICIPANTS, read_report, save_report


def _rng():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )


def _restore(state):
    python_state, numpy_state, cpu_state, cuda_state = state
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state_all(cuda_state)


def _state(net, optimizer, schedule):
    return (
        copy.deepcopy(net.state_dict()),
        copy.deepcopy(optimizer.state_dict()),
        copy.deepcopy(schedule.state_dict()),
        _rng(),
    )


def _equal(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(v, b[k]) for k, v in a.items())
    return a == b


def _check_continuation(fold, arm, net, optimizer, schedule, order, path):
    state = _state(net, optimizer, schedule)
    torch.save(state, path)
    restored = torch.load(path, weights_only=False)
    if not _equal(state, restored):
        raise ValueError("Checkpoint round trip changed the learner")
    branches = []
    for saved in (state, restored):
        probe, opt, sch = learner(fold)
        probe.load_state_dict(copy.deepcopy(saved[0]))
        opt.load_state_dict(copy.deepcopy(saved[1]))
        sch.load_state_dict(copy.deepcopy(saved[2]))
        _restore(saved[3])
        losses = [
            update(probe, opt, sch, fold, order[k * BATCH : (k + 1) * BATCH], arm)
            for k in (10, 11)
        ]
        branches.append((losses, _state(probe, opt, sch)))
    _restore(state[3])
    if not _equal(branches[0], branches[1]):
        raise ValueError("Restored learner differs on the two continuation updates")


def profile(folds_dir, output_dir):
    """Measure ten source updates per arm and replay the saved CPU reference on GPU.

    Parameters
    ----------
    folds_dir : str or pathlib.Path
        Directory of participant folds from the ZuCo target-access experiment. The
        first fold, ZAB, supplies the source-TRAIN scaler and selected CPU model.
    output_dir : str or pathlib.Path
        Directory for profile.json and temporary model states. Each arm uses the
        same initial parameters and trial order; the profile uses no TEST targets.

    Returns
    -------
    None
        Writes per-arm timing, CPU/GPU agreement and the projected GPU seconds.
    """
    configure_cuda()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fold = ClippingFold(folds_dir, PARTICIPANTS[0])
    net = access_fit.model(SEED)
    net.load_state_dict(
        torch.load(fold.root / "source_best.pt", map_location="cpu", weights_only=True)
    )
    cpu, cpu_scores, cpu_ranks = validate(net, fold, "retained", "cpu", True)
    gpu, gpu_scores, gpu_ranks = validate(net.cuda(), fold, "retained", "cuda", True)
    max_error = 0.0
    for a, b, ar, br in zip(cpu_scores, gpu_scores, cpu_ranks, gpu_ranks, strict=True):
        if not np.allclose(a, b, rtol=1e-5, atol=2e-5) or not np.array_equal(ar, br):
            raise ValueError("Native retained CPU/GPU validation ranks or scores differ")
        max_error = max(max_error, float(np.abs(a - b).max()))
    if any(abs(cpu[key] - gpu[key]) > 1e-7 for key in ("top1", "top5")):
        raise ValueError("CPU/GPU source validation retrieval decisions differ")
    order = fold.epoch_rows(0)
    if len(order) < BATCH * 12:
        raise ValueError("The profile requires 12 full batches of source trials")
    timings = {}
    initial_model = None
    with TemporaryDirectory(dir=output) as tmp:
        for arm in ARMS:
            net, opt, sch = learner(fold)
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if initial_model is None:
                initial_model = state
            elif not _equal(initial_model, state):
                raise ValueError("Arms have different initial models")
            durations = []
            for k in range(10):
                torch.cuda.synchronize()
                start = time.monotonic()
                update(net, opt, sch, fold, order[k * BATCH : (k + 1) * BATCH], arm)
                torch.cuda.synchronize()
                durations.append(time.monotonic() - start)
            _check_continuation(fold, arm, net, opt, sch, order, Path(tmp) / f"{arm}.pt")
            torch.cuda.synchronize()
            start = time.monotonic()
            metrics, _, _ = validate(net, fold, arm)
            torch.cuda.synchronize()
            timings[arm] = {
                "training_step_seconds": durations,
                "validation_seconds": time.monotonic() - start,
                "engineering_validation": metrics,
            }
    steps, max_val = 0, 0
    for label in PARTICIPANTS:
        rows = read_report(Path(folds_dir) / label / "fold.json")["access"]
        unique = 2 if label in ALIASES else 3
        steps += unique * math.ceil(len(rows["source_train_rows"]) / BATCH) * EPOCHS
        max_val = max(max_val, len(rows["source_val_rows"]))
    max_step = max(max(t["training_step_seconds"]) for t in timings.values())
    val_time = max(t["validation_seconds"] for t in timings.values())
    projection = 2 * (
        max_step * steps
        + val_time * max_val / len(fold.rows["source_validation"]) * 40 * 32
        + 600
    )
    save_report(
        output / "profile.json",
        {
            "arms": timings,
            "cpu_metrics": cpu,
            "gpu_metrics": gpu,
            "max_score_abs_error": max_error,
            "profile_training_updates": 30,
            "disposable_continuation_updates": 12,
            "projected_full_GPU_seconds_2x": projection,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
    )
