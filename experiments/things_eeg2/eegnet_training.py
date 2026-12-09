"""Equal-update EEGNet fits for the THINGS-EEG2 source-training comparisons."""

import copy
import random
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from .contrastive_retrieval import multi_positive_infonce
from .eegnet import EEGNetEmbedding, channel_moments, predict
from .retrieval import closed_metrics, read_json, unit


class FullBatchStream:
    """Draw full batches from seeded random permutations, dropping each final tail.

    Parameters
    ----------
    rows : int
        Number of FIT trials available to the current arm.
    batch_size : int
        Number of trial indices returned per optimization step.
    seed : int
        Seed for the independent NumPy permutation generator.

    Attributes
    ----------
    presented : numpy.ndarray
        Number of presentations of each FIT row since initialization.
    """

    def __init__(self, rows, batch_size, seed):
        if not 0 < batch_size <= rows:
            raise ValueError("Fitting requires at least one full batch of trials")
        self.rows = rows
        self.batch_size = batch_size
        self.usable = rows // batch_size * batch_size
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = self.usable
        self.presented = np.zeros(rows, dtype=np.int64)

    def next(self):
        """Advance the presentation stream.

        Returns
        -------
        numpy.ndarray
            A one-dimensional array of `batch_size` distinct FIT row indices.
        """
        if self.cursor == self.usable:
            self.order = self.rng.permutation(self.rows)
            self.cursor = 0
        indices = self.order[self.cursor : self.cursor + self.batch_size]
        self.cursor += self.batch_size
        self.presented[indices] += 1
        return indices


def update(model, optimizer, indices, values, targets, identities, mean, scale, settings):
    """Apply one symmetric multi-positive InfoNCE update to the EEG embedding model.

    Parameters
    ----------
    model : EEGNetEmbedding
        CPU network in training mode.
    optimizer : torch.optim.Optimizer
        Optimizer for the network weights.
    indices : numpy.ndarray
        FIT row indices for the current batch.
    values : numpy.ndarray
        Baseline-corrected FIT EEG in microvolts, shaped (trials, 63, 100).
    targets : numpy.ndarray
        FIT image embeddings, shaped (trials, 512).
    identities : numpy.ndarray
        Integer image-row IDs aligned with trials. Matching IDs are positive pairs.
    mean, scale : torch.Tensor
        FIT channel means and standard deviations in microvolts, shaped (1, 63, 1).
    settings : dict
        Contrastive temperature and maximum gradient norm under ``temperature``
        and ``gradient_clip``.

    Returns
    -------
    dict
        Batch loss, number of correct brain-to-image matches, positive mask
        count, and gradient norm before clipping.
    """
    x = (torch.from_numpy(values[indices]) - mean) / scale
    y = torch.from_numpy(targets[indices])
    ids = torch.from_numpy(identities[indices])
    optimizer.zero_grad(set_to_none=True)
    loss, logits, positive = multi_positive_infonce(
        model(x), y, ids, settings["temperature"]
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite EEGNet contrastive loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), settings["gradient_clip"], error_if_nonfinite=True
    )
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "correct": int((ids[logits.argmax(dim=1)] == ids).sum()),
        "positives": int(positive.sum()),
        "gradient_norm": float(norm),
    }


def train_fixed_updates(
    x,
    y,
    ids,
    dev_metrics_callable,
    *,
    seed=33,
    batch_size=256,
    updates=8150,
    interval=163,
    profile_checkpoint=None,
    profile_only=False,
    fit_trials=None,
    input_files=None,
    training_settings=None,
):
    """Select the earliest checkpoint maximizing development R4 top-1 and then top-5.

    Parameters
    ----------
    x : numpy.ndarray
        Baseline-corrected FIT EEG in microvolts, shaped (trials, 63, 100).
    y : numpy.ndarray
        Corresponding CLIP image targets, shaped (trials, 512).
    ids : numpy.ndarray
        Canonical integer image-row IDs, one per FIT trial.
    dev_metrics_callable : callable
        Takes the model and FIT channel moments, returns a dictionary with
        ``top1`` and ``top5`` on four-repeat development queries. The caller
        averages retrieval rates equally over development people.
    seed : int
        Shared initialization and batch-shuffling seed for the compared arms.
    batch_size : int
        Number of FIT trials per update.
    updates : int
        Total number of optimizer steps.
    interval : int
        Optimizer steps between successive development evaluations.
    profile_checkpoint : pathlib.Path, optional
        Path to the first interval checkpoint for the designated profiling arm.
        A full fit resumes the saved weights, optimizer, permutation and random state.
    profile_only : bool
        Time the first official TRAIN/DEV interval and save its checkpoint.
    fit_trials : sequence of str, optional
        Ordered EEG trial identifiers used to verify the profiled sample.
    input_files : sequence of paths, optional
        Prepared EEG and image feature files used by the profiled fit. Reusing a
        checkpoint requires the source versions and the ordered trial identifiers.
    training_settings : dict, optional
        AdamW learning rate and weight decay, temperature and gradient clipping.

    Returns
    -------
    model : EEGNetEmbedding
        Network with the selected weights in evaluation mode.
    norm : tuple of torch.Tensor
        FIT channel means and standard deviations, each shaped (1, 63, 1).
    prior : numpy.ndarray
        Unit-normalized FIT mean CLIP target, shaped (512,).
    history : list of dict
        Loss, presentations, distinct FIT rows, and development metrics by step.
    best_step : int
        The selected optimizer step.
    """
    if profile_only and profile_checkpoint is None:
        raise ValueError("Profiling requires a checkpoint path")
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    ids = np.asarray(ids)
    if x.ndim != 3 or x.shape[1:] != (63, 100):
        raise ValueError("Expected THINGS EEG epochs of shape (trials, 63, 100)")
    if y.shape != (len(x), 512) or ids.shape != (len(x),) or ids.dtype.kind not in "iu":
        raise ValueError("FIT targets and integer image IDs must align with EEG epochs")
    if interval <= 0 or updates <= 0 or updates % interval:
        raise ValueError(
            "Update budget must be a positive multiple of the development interval"
        )

    stream = FullBatchStream(len(x), batch_size, seed)
    norm = tuple(
        torch.as_tensor(moment[None, :, None], dtype=torch.float32)
        for moment in channel_moments(x)
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = EEGNetEmbedding().float()
    if training_settings is None:
        training_settings = read_json(
            Path(__file__).resolve().parents[2]
            / "settings/configs/things_eeg2/contrastive_retrieval.json"
        )
    settings = {
        key: training_settings[key]
        for key in ("learning_rate", "weight_decay", "temperature", "gradient_clip")
    }
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    history = []
    best_rank = (-1.0, -1.0)
    best_state = None
    best_step = None
    start_step = 0
    if profile_checkpoint is not None:
        path = Path(profile_checkpoint)
        design = None
        if fit_trials is not None and input_files:
            if len(fit_trials) != len(ids):
                raise ValueError("Each fit row requires its original EEG trial ID")
            sources = []
            for source in input_files:
                stat = Path(source).stat()
                sources.append(
                    {
                        "path": str(source),
                        "bytes": stat.st_size,
                        "modified_ns": stat.st_mtime_ns,
                    }
                )
            design = {
                "seed": seed,
                "batch_size": batch_size,
                "development_interval": interval,
                "updates": updates,
                "optimizer": settings,
                "trial_ids": list(fit_trials),
                "image_rows": ids.tolist(),
                "source_files": sources,
                "channel_mean": norm[0].flatten().tolist(),
                "channel_scale": norm[1].flatten().tolist(),
            }
        saved = None
        if not profile_only and path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if design is None or not isinstance(saved.get("design"), dict):
                warnings.warn(
                    "The profile lacks comparable trial and source records. Repeating its "
                    "first interval from the configured seed.",
                    stacklevel=2,
                )
                saved = None
        if saved is not None:
            if saved["design"] != design:
                raise ValueError("Profiled FIT trials or optimizer schedule changed")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            stream.order = saved["order"].numpy()
            stream.cursor = saved["cursor"]
            stream.presented = saved["presented"].numpy()
            stream.rng.bit_generator.state = saved["permutation_rng"]
            start_step = best_step = interval
            best_state = copy.deepcopy(model.state_dict())
            history = saved["history"]
            model.eval()
            with torch.no_grad():
                dev = dev_metrics_callable(model, norm)
            if dev != history[0]["development"]:
                raise ValueError(
                    "Profiled development results changed before continuation"
                )
            best_rank = (dev["top1"], dev["top5"])
            torch.set_rng_state(saved["torch_rng"])
    end_step = interval if profile_only else updates
    for step in range(start_step + interval, end_step + 1, interval):
        started = perf_counter()
        model.train()
        losses = []
        for _ in range(interval):
            measured = update(model, optimizer, stream.next(), x, y, ids, *norm, settings)
            losses.append(measured["loss"])
        model.eval()
        with torch.no_grad():
            metrics = dev_metrics_callable(model, norm)
        rank = (metrics["top1"], metrics["top5"])
        if not np.isfinite(rank).all():
            raise FloatingPointError("Nonfinite development retrieval metric")
        history.append(
            {
                "step": step,
                "presentations": step * batch_size,
                "distinct_trials_seen": int(np.count_nonzero(stream.presented)),
                "mean_loss": float(np.mean(losses)),
                "development": metrics,
            }
        )
        if rank > best_rank:
            best_rank, best_step = rank, step
            best_state = copy.deepcopy(model.state_dict())
        if profile_only:
            history[-1]["interval_seconds"] = perf_counter() - started
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream_out:
                partial = Path(stream_out.name)
            try:
                torch.save(
                    {
                        "design": design,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "history": history,
                        "order": torch.from_numpy(stream.order),
                        "cursor": stream.cursor,
                        "presented": torch.from_numpy(stream.presented),
                        "permutation_rng": stream.rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                    },
                    partial,
                )
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)

    model.load_state_dict(best_state)
    model.eval()
    prior = unit(y.mean(axis=0)[None])[0]
    return model, norm, prior, history, best_step


def check_personal_reference(reference, split, repeat, epochs, gallery, targets):
    """Reproduce the personal EEGNet reference for a fixed query list and gallery.

    Parameters
    ----------
    reference : pathlib.Path
        Participant directory containing the contrastive model and score arrays.
    split : str
        Development, calibration or test partition in lowercase.
    repeat : int
        Number of trials averaged within each query.
    epochs, gallery, targets : numpy.ndarray
        Query epochs, CLIP gallery vectors and correct image column per query.

    Returns
    -------
    dict
        Closed-gallery metrics after checking every score and target rank.
    """
    model = EEGNetEmbedding().float()
    model.load_state_dict(
        torch.load(reference / "best.pt", map_location="cpu", weights_only=True)
    )
    with np.load(reference / "normalization.npz") as scales:
        moments = [
            torch.as_tensor(scales[key][None, :, None], dtype=torch.float32)
            for key in ("mean", "scale")
        ]
    scores = unit(predict(model.eval(), epochs, *moments, 256)) @ gallery.T
    development = split == "development"
    path = (
        reference / "development_predictions.npz"
        if development
        else reference / "contrastive" / f"{split}_R{repeat}_aligned.npz"
    )
    with np.load(path) as arrays:
        expected = arrays["scores" if development else "full_scores"]
    np.testing.assert_allclose(scores, expected, rtol=0, atol=2e-6)
    rows = np.arange(len(targets))
    rank = (scores >= scores[rows, targets, None]).sum(axis=1)
    old_rank = (expected >= expected[rows, targets, None]).sum(axis=1)
    np.testing.assert_array_equal(rank, old_rank)
    return closed_metrics(scores, targets)
