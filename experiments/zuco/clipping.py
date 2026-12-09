"""Matched source-trained sentence decoders for retained, full and residual EEG."""

import csv
import fcntl
import math
import os
from pathlib import Path

import numpy as np
import torch

from neuraltrain.metrics.metrics import Rank, TopkAcc

from . import sentence_windows_path
from .calibration import fit as access_fit
from .clipping_data import (
    ARMS,
    DEFAULT_CONFIG,
    Waveforms,
    atomic_file,
    check_settings,
    decompose,
    read_report,
    save_report,
)


def configure_cuda():
    """Select deterministic native FP32 CUDA operations and single-threaded Torch."""
    if (
        torch.cuda.is_initialized()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before initializing CUDA")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        raise RuntimeError("The clipping learner requires a CUDA device")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)


class ClippingFold(Waveforms):
    """Pair the fold's EEG windows with source-standardized sentence embeddings.

    Parameters
    ----------
    folds_dir : str or pathlib.Path
        Root of target-access participant folds.
    label : str
        Short ZuCo participant identifier.
    evaluation : bool
        Allow fixed held-out EEG and gallery targets after cohort fitting.

    Attributes
    ----------
    training_rows : numpy.ndarray
        Ordered integer array indices of source participant training rows.
    y : numpy.memmap
        Sentence embedding array shaped (trials, 768 features).
    """

    def __init__(self, folds_dir, label, evaluation=False, settings=None):
        self.settings = read_report(DEFAULT_CONFIG) if settings is None else settings
        super().__init__(folds_dir, label)
        self.y = np.load(self.fold["prepared"]["Y"], mmap_mode="r", allow_pickle=False)
        with np.load(self.root / "target_scaler.npz", allow_pickle=False) as scaler:
            self.check_source(scaler)
            self.mean = torch.from_numpy(scaler["mean"])
            self.scale_y = torch.from_numpy(scaler["scale"])
        self.training_rows = np.asarray(self.rows["source_train"])
        self.allowed = set(self.rows["source_train"]) | set(
            self.rows["source_validation"]
        )
        self.target_allowed = self.allowed.copy()
        if evaluation:
            self.allowed.update(self.rows["fixed_test_queries"])
            self.target_allowed.update(self.rows["fixed_test_queries"])
            self.target_allowed.update(self.fold["gallery_rows"])

    def targets(self, rows):
        """Return source-standardized sentence targets for the permitted row indices."""
        if not set(rows) <= self.target_allowed:
            raise ValueError("Requested targets outside this phase's allowed rows")
        targets = torch.from_numpy(np.array(self.y[rows], dtype=np.float32, copy=True))
        return (targets - self.mean) / self.scale_y

    def batch(self, rows, arm, device):
        """Return EEG (batch, 128, 360) and standardized targets (batch, 768)."""
        if not set(rows) <= self.allowed:
            raise ValueError("Requested waveforms outside this phase's allowed rows")
        full = self.normalized(rows)
        kept, residual = decompose(full, self.settings["clip_limit"])
        value = {"retained": kept, "full": full, "residual": residual}[arm]
        return torch.from_numpy(value).to(device), self.targets(rows).to(device)

    def epoch_rows(self, epoch):
        """Return the source TRAIN permutation for the zero-based epoch index."""
        generator = torch.Generator().manual_seed(self.settings["seed"] + epoch)
        return self.training_rows[
            torch.randperm(len(self.training_rows), generator=generator).numpy()
        ]


def learner(fold):
    """Build the seeded EEGNet and its source-training optimizer.

    Parameters
    ----------
    fold : ClippingFold
        Source training windows and the settings shared by all three clipping conditions.

    Returns
    -------
    net, optimizer, scheduler : tuple
        CUDA EEGNet, AdamW optimizer and one-cycle learning-rate schedule.
    """
    net = access_fit.model(fold.settings["seed"]).cuda()
    batches = math.ceil(len(fold.training_rows) / fold.settings["batch_size"])
    optimizer, scheduler = access_fit.optimizer(
        net, batches * fold.settings["max_epochs"], fold.settings["optimizer"]
    )
    return net, optimizer, scheduler


def update(net, optimizer, scheduler, data, rows, arm):
    """Apply one source-only contrastive update for a clipping condition.

    Parameters
    ----------
    net : torch.nn.Module
        EEGNet mapping 128-channel, 360-sample EEG windows to 768 features.
    optimizer, scheduler : object
        AdamW optimizer and learning-rate scheduler for this model.
    data : ClippingFold
        Source-standardized EEG and sentence embeddings.
    rows : array-like of int
        Source TRAIN rows for the minibatch, in query order.
    arm : str
        Retained, full or residual source-normalized EEG.

    Returns
    -------
    float
        Target-normalized contrastive loss before the optimizer step.
    """
    if not np.isin(rows, data.training_rows).all():
        raise ValueError("Updates may use only source TRAIN rows")
    net.train()
    x, y = data.batch(rows, arm, "cuda")
    optimizer.zero_grad(set_to_none=True)
    loss = access_fit.loss_function().cuda()(net(x), y)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        net.parameters(), data.settings["gradient_clip_norm"], error_if_nonfinite=True
    )
    optimizer.step()
    scheduler.step()
    return float(loss.detach().cpu())


@torch.no_grad()
def validate(net, data, arm, device="cuda", keep_scores=False):
    """Compute source-VAL loss and retrieval within each validation minibatch.

    Parameters
    ----------
    net : torch.nn.Module
        EEGNet mapping a (batch, 128, 360) EEG tensor to 768 features.
    data : ClippingFold
        Participant fold with fixed source validation rows.
    arm : str
        One of retained, full or residual.
    device : str
        Device on which net resides.
    keep_scores : bool
        Retain each square minibatch score matrix and its target midranks.

    Returns
    -------
    metrics, scores, ranks : tuple
        Validation top-1, top-5, query-weighted loss and n, followed by the
        requested per-batch scores and ranks (empty lists by default).
    """
    net.eval()
    one, five = TopkAcc(1).to(device), TopkAcc(5).to(device)
    criterion = access_fit.loss_function().to(device)
    batch_size = data.settings["batch_size"]
    rows = data.rows["source_validation"]
    total, scores, ranks = 0.0, [], []
    for i in range(0, len(rows), batch_size):
        x, y = data.batch(rows[i : i + batch_size], arm, device)
        prediction = net(x)
        loss = criterion(prediction, y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite validation loss")
        total += float(loss.cpu()) * len(x)
        one.update(prediction, y)
        five.update(prediction, y)
        if keep_scores:
            s = criterion.get_scores(prediction, y)
            scores.append(s.cpu().numpy())
            ranks.append(
                Rank._compute_ranks_from_scores(s, torch.diag(s)[:, None], None)
                .cpu()
                .numpy()
            )
    return (
        {
            "top1": float(one.compute()),
            "top5": float(five.compute()),
            "loss": total / len(rows),
            "n": len(rows),
        },
        scores,
        ranks,
    )


def _fit(data, arm, folder):
    net, optimizer, scheduler = learner(data)
    best, best_epoch, history = -1.0, 0, []
    best_state = None
    batch_size = data.settings["batch_size"]
    for epoch in range(data.settings["max_epochs"]):
        order = data.epoch_rows(epoch)
        loss_sum = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i : i + batch_size]
            loss_sum += update(net, optimizer, scheduler, data, batch, arm) * len(batch)
        metric, _, _ = validate(net, data, arm)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": loss_sum / len(order),
                "validation": metric,
            }
        )
        if metric["top5"] > best:
            best, best_epoch = metric["top5"], epoch + 1
            best_state = {
                k: value.detach().cpu().clone() for k, value in net.state_dict().items()
            }
        if epoch + 1 - best_epoch >= data.settings["early_stopping_patience"]:
            break
    if best_state is None:
        raise ValueError("No validation checkpoint selected")
    with atomic_file(folder / "best.pt") as stream:
        torch.save(best_state, stream)
    return {
        "best_epoch": best_epoch,
        "best_validation": history[best_epoch - 1]["validation"],
        "history": history,
    }


def train(folds_dir, output_dir, person, config=DEFAULT_CONFIG):
    """Fit the unique arms and keep the earliest highest source-VAL top-5 checkpoint.

    Parameters
    ----------
    folds_dir : str or pathlib.Path
        Directory of target-access folds, exported windows, targets and source scalers.
    output_dir : str or pathlib.Path
        Root with operator_summary.json and per-participant model directories.
    person : int
        Zero-based index into the configured participant labels.
    config : path-like
        Clipping study settings, including training parameters and cohort order.

    Returns
    -------
    None
        Writes selected models and training_complete.json for the participant.
    """
    configure_cuda()
    settings = read_report(config)
    participants = settings["participants"]
    index = int(person)
    if not 0 <= index < len(participants):
        raise ValueError(
            f"person must index one of {len(participants)} configured participants"
        )
    label = participants[index]
    folder = Path(output_dir) / label
    audit = read_report(Path(output_dir) / "operator_summary.json")
    check_settings(audit.get("settings"), settings)
    if set(audit["aliases"]) != set(settings["expected_full_equals_retained"]):
        raise ValueError("Complete operator audit required before fitting aliased models")
    data = ClippingFold(folds_dir, label, settings=settings)
    folder.mkdir(parents=True, exist_ok=True)
    with (
        (Path(output_dir) / ".fits.lock").open("a") as cohort,
        (folder / ".fit.lock").open("a") as writer,
    ):
        fcntl.flock(cohort, fcntl.LOCK_SH)
        fcntl.flock(writer, fcntl.LOCK_EX)
        _train_arms(data, label, folder)


def _train_arms(data, label, folder):
    inputs = folder / "training_fold.json"
    if inputs.exists() and read_report(inputs) != data.fold:
        raise ValueError("The saved clipping models use different training windows")
    protocol = folder / "training_settings.json"
    if protocol.exists():
        check_settings(read_report(protocol), data.settings)
    else:
        if inputs.exists():
            check_settings(None, data.settings)
        save_report(protocol, data.settings)
    if not inputs.exists():
        save_report(inputs, data.fold)
    reports = {}
    for arm in ARMS:
        if arm == "full" and label in data.settings["expected_full_equals_retained"]:
            reports[arm] = {"alias": "retained"}
        else:
            arm_folder = folder / arm
            report_path = arm_folder / "complete.json"
            if report_path.is_file() and (arm_folder / "best.pt").is_file():
                reports[arm] = read_report(report_path)
            else:
                reports[arm] = _fit(data, arm, arm_folder)
                save_report(report_path, reports[arm])
    save_report(
        folder / "training_complete.json", {"subject": data.subject, "arms": reports}
    )


def rank_metrics(scores, columns):
    """Compute native zero-based target midranks in a fixed sentence gallery.

    Parameters
    ----------
    scores : numpy.ndarray
        Model score matrix (held-out participant queries, gallery sentences).
    columns : numpy.ndarray
        Integer target column for each query in the same row order.

    Returns
    -------
    ranks, metrics : tuple
        Native target ranks and a dictionary of top-1, top-5, mean reciprocal
        rank and raw correct top-1 count for this participant.
    """
    values = torch.from_numpy(scores)
    truth = values[torch.arange(len(values)), torch.from_numpy(columns)][:, None]
    ranks = Rank._compute_ranks_from_scores(values, truth, None).numpy()
    return ranks, {
        "top1": float((ranks < 1).mean()),
        "top5": float((ranks < 5).mean()),
        "mrr": float((1 / (1 + ranks)).mean()),
        "correct_top1": int((ranks < 1).sum()),
    }


@torch.no_grad()
def _evaluate_person(data, folder, report):
    batch_size = data.settings["batch_size"]
    rows = data.rows["fixed_test_queries"]
    gallery_rows, gallery_texts = data.fold["gallery_rows"], data.fold["gallery_texts"]
    with sentence_windows_path(data.fold["prepared"]).open(newline="") as stream:
        texts = [row["text"] for row in csv.DictReader(stream)]
    if (
        len(set(gallery_texts)) != data.settings["expected_gallery_size"]
        or [texts[i] for i in gallery_rows] != gallery_texts
    ):
        raise ValueError("Invalid fixed TEST sentence gallery")
    columns_by_text = {text: col for col, text in enumerate(gallery_texts)}
    columns = np.asarray([columns_by_text[texts[i]] for i in rows], dtype=np.int64)
    gallery = data.targets(gallery_rows).cuda()
    criterion = access_fit.loss_function().cuda()
    metrics = {}
    packed = {
        "event_ids": np.asarray(data.test_ids, dtype=str),
        "target_columns": columns,
        "gallery_rows": np.asarray(gallery_rows),
    }
    for arm in ARMS:
        fit_arm = report["arms"][arm].get("alias", arm)
        net = access_fit.model(data.settings["seed"]).cuda()
        net.load_state_dict(
            torch.load(
                folder / fit_arm / "best.pt", weights_only=True, map_location="cpu"
            )
        )
        if arm == fit_arm:
            selected, _, _ = validate(net, data, arm)
            if selected != report["arms"][fit_arm]["best_validation"]:
                raise ValueError(
                    "Saved checkpoint does not replay selected validation metrics"
                )
        net.eval()
        embeddings, scores = [], []
        for i in range(0, len(rows), batch_size):
            x, _ = data.batch(rows[i : i + batch_size], arm, "cuda")
            if arm == "residual" and torch.count_nonzero(x):
                raise ValueError("Expected zero residual EEG on fixed TEST")
            z = net(x)
            s = criterion.get_scores(z, gallery)
            if not torch.isfinite(s).all():
                raise ValueError("Nonfinite test scores")
            embeddings.append(z.cpu().numpy())
            scores.append(s.cpu().numpy())
        predictions = np.concatenate(embeddings)
        values = np.concatenate(scores)
        if arm == "residual" and (
            np.any(predictions != predictions[0]) or np.any(values != values[0])
        ):
            raise ValueError("Zero-input residual readout varied within participant")
        ranks, metrics[arm] = rank_metrics(values, columns)
        packed.update(
            {
                arm + "__embedding": predictions,
                arm + "__scores": values,
                arm + "__ranks": ranks,
            }
        )
    if "alias" in report["arms"]["full"] and not np.array_equal(
        packed["full__scores"], packed["retained__scores"]
    ):
        raise ValueError("Aliased models produced different predictions")
    with atomic_file(folder / "predictions.npz") as stream:
        np.savez_compressed(stream, **packed)
    return {"subject": data.subject, "queries": len(rows), "metrics": metrics}


def summarize(people):
    """Aggregate participant metrics with equal participant weight.

    Parameters
    ----------
    people : list of dict
        A held-out report per participant containing all three arms' metrics.

    Returns
    -------
    dict
        Participant metrics, equal-person arm means, paired effects relative
        to full EEG and the total number of correct answers by arm.
    """
    scores = ("top1", "top5", "mrr")
    means = {
        a: {k: float(np.mean([p["metrics"][a][k] for p in people])) for k in scores}
        for a in ARMS
    }
    effects = {
        a: {
            k: [p["metrics"][a][k] - p["metrics"]["full"][k] for p in people]
            for k in scores
        }
        for a in ("retained", "residual")
    }
    return {
        "participants": people,
        "scientific_cells": 3 * len(people),
        "equal_person": means,
        "participant_effects_vs_full": effects,
        "equal_person_effects_vs_full": {
            a: {k: float(np.mean(v)) for k, v in E.items()} for a, E in effects.items()
        },
        "raw_correct": {
            a: sum(p["metrics"][a]["correct_top1"] for p in people) for a in ARMS
        },
    }


def evaluate(folds_dir, output_dir, config=DEFAULT_CONFIG):
    """Replay selected VAL checkpoints and score the fixed held-out sentence queries.

    Parameters
    ----------
    folds_dir : str or pathlib.Path
        Target-access folds with ordered test IDs and sentence galleries.
    output_dir : str or pathlib.Path
        Root containing the participant fit reports and selected checkpoints.
    config : path-like
        Clipping study settings used during training.

    Returns
    -------
    None
        Writes participant predictions.npz files and summary.json with equal-person
        means and effects for the configured cohort.
    """
    configure_cuda()
    out = Path(output_dir)
    with (out / ".fits.lock").open("a") as cohort:
        fcntl.flock(cohort, fcntl.LOCK_EX)
        _evaluate_cohort(folds_dir, out, read_report(config))


def _evaluate_cohort(folds_dir, out, settings):
    reports = {}
    fits = 0
    for label in settings["participants"]:
        folder = out / label
        if read_report(folder / "training_fold.json") != read_report(
            Path(folds_dir) / label / "fold.json"
        ):
            raise ValueError(f"Clipping fit and evaluation folds differ for {label}")
        protocol = folder / "training_settings.json"
        check_settings(read_report(protocol) if protocol.exists() else None, settings)
        report = read_report(folder / "training_complete.json")
        if report["subject"].rsplit("/", 1)[-1] != label or set(report["arms"]) != set(
            ARMS
        ):
            raise ValueError(f"Invalid fit report for {label}")
        for arm, result in report["arms"].items():
            if label in settings["expected_full_equals_retained"] and arm == "full":
                if result != {"alias": "retained"}:
                    raise ValueError("Missing exact-input alias")
                continue
            if (
                "best_validation" not in result
                or not (folder / arm / "best.pt").is_file()
            ):
                raise ValueError(f"Missing selected model for {label}/{arm}")
            fits += 1
        reports[label] = report
    expected_fits = len(ARMS) * len(settings["participants"]) - len(
        settings["expected_full_equals_retained"]
    )
    if fits != expected_fits:
        raise ValueError(f"Expected {expected_fits} unique fits, found {fits}")
    people = [
        _evaluate_person(
            ClippingFold(folds_dir, label, evaluation=True, settings=settings),
            out / label,
            reports[label],
        )
        for label in settings["participants"]
    ]
    if sum(p["queries"] for p in people) != settings["expected_test_queries"]:
        raise ValueError("Held-out trial count differs from the configured cohort")
    save_report(out / "summary.json", dict(summarize(people), unique_fits=fits))
