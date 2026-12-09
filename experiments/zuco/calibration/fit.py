"""Source EEGNet training, matched adaptations and full sentence-gallery scoring."""

import math
import random
from pathlib import Path

import numpy as np
import torch
from braindecode.models import EEGNet

from neuraltrain.losses.losses import ClipLoss
from neuraltrain.metrics.metrics import Rank, TopkAcc

from .data import Data
from .protocol import read, same_config, save_json, training_settings


def seed_all(seed):
    """Seed the stochastic operations used by model construction and adaptation.

    Parameters
    ----------
    seed : int
        Common Python, NumPy and PyTorch seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_weights(net, path):
    """Persist the current model weights atomically.

    Parameters
    ----------
    net : torch.nn.Module
        Trained model.
    path : pathlib.Path
        Checkpoint destination.
    """
    tmp = path.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def model(seed):
    """Build the seeded native EEGNet sentence regressor.

    Parameters
    ----------
    seed : int
        Python, NumPy and PyTorch initialization seed.

    Returns
    -------
    EEGNet
        Model mapping 128 channels × 360 samples to a 768-D sentence prediction.
    """
    seed_all(seed)
    return EEGNet(n_chans=128, n_outputs=768, n_times=360, sfreq=120.0)


def loss_function():
    """Create the asymmetric target-normalized CLIP objective.

    Returns
    -------
    ClipLoss
        In-batch contrastive loss and scores for the 768-D target gallery.
    """
    return ClipLoss(norm_kind="y", temperature=False, symmetric=False)


def optimizer(net, total, training=None):
    """Create the original AdamW optimizer and cosine one-cycle schedule.

    Parameters
    ----------
    net : torch.nn.Module
        EEGNet parameters to train.
    total : int
        Number of optimizer steps.
    training : dict, optional
        AdamW and one-cycle settings. Earlier callers use the published settings.

    Returns
    -------
    tuple
        AdamW and OneCycleLR.
    """
    if training is None:
        training = training_settings({})
    rate = training["learning_rate"]
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=training["weight_decay"]
    )
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=rate,
        total_steps=total,
        pct_start=training["warmup_fraction"],
        anneal_strategy=training["anneal_strategy"],
    )
    return opt, sch


@torch.no_grad()
def validate(net, data):
    """Score source participants’ held-out VAL windows in batches of 64.

    Parameters
    ----------
    net : EEGNet
        Current source-only candidate model.
    data : Data
        Participant fold and source-normalized inputs/targets.

    Returns
    -------
    dict
        In-batch top-1, top-5, mean loss and query count.
    """
    net.eval()
    one = TopkAcc(1)
    five = TopkAcc(5)
    criterion = loss_function()
    rows = data.c["source_val_rows"]
    total = 0.0
    for pos in range(0, len(rows), 64):
        x, y = data.batch(rows[pos : pos + 64])
        pred = net(x)
        v = criterion(pred, y)
        if not torch.isfinite(v):
            raise ValueError("Nonfinite source validation loss")
        total += float(v) * len(x)
        one.update(pred, y)
        five.update(pred, y)
    return {
        "top1": float(one.compute()),
        "top5": float(five.compute()),
        "loss": total / len(rows),
        "n": len(rows),
    }


def fit_source(data):
    """Train a source-only model selected by source VAL top-5.

    Parameters
    ----------
    data : Data
        Eleven other participants’ eligible TRAIN queries and held-out VAL queries.
        Writes source_best.pt for the same starting state across personal access conditions.
    """
    out = Path(data.fold["results"])
    best_path = data.root / "source_best.pt"
    if (out / "source_complete.json").exists() and best_path.exists():
        return
    seed = data.fold["config"]["seed"]
    net = model(seed)
    rows = np.asarray(data.c["source_train_rows"])
    training = training_settings(data.fold["config"])
    epochs = training["source_epochs"]
    opt, sched = optimizer(net, math.ceil(len(rows) / 64) * epochs, training)
    highest, wait, history = -1.0, 0, []
    for epoch in range(epochs):
        order = rows[
            torch.randperm(
                len(rows), generator=torch.Generator().manual_seed(seed + epoch)
            ).numpy()
        ]
        net.train()
        for start in range(0, len(order), 64):
            x, y = data.batch(order[start : start + 64], fit_arm="source_replay")
            update(net, x, y, opt, sched, training["gradient_clip_norm"])
        metrics = validate(net, data)
        history.append(metrics)
        if metrics["top5"] > highest:
            highest, best_epoch, wait = metrics["top5"], epoch + 1, 0
            save_weights(net, best_path)
        else:
            wait += 1
            if wait == training["early_stopping_patience"]:
                break
    save_json(out / "source_history.json", history)
    save_json(
        out / "source_complete.json",
        {
            "status": "complete",
            "subject": data.c["subject"],
            "best_epoch": best_epoch,
            "best_source_val_top5": highest,
            "checkpoint": str(best_path),
        },
    )


def update(net, x, y, opt, sched, gradient_clip_norm=None):
    """Apply one gradient-clipped contrastive update.

    Parameters
    ----------
    net : EEGNet
        Trainable model.
    x, y : torch.Tensor
        Normalized EEG and embeddings for this minibatch.
    opt, sched : object
        AdamW optimizer and one-cycle scheduler.
    gradient_clip_norm : float
        Maximum norm of the parameter gradients.
    """
    opt.zero_grad(set_to_none=True)
    loss = loss_function()(net(x), y)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    if gradient_clip_norm is None:
        gradient_clip_norm = training_settings({})["gradient_clip_norm"]
    torch.nn.utils.clip_grad_norm_(net.parameters(), gradient_clip_norm)
    opt.step()
    sched.step()


def adapt(data, arm):
    """Adapt the same selected source checkpoint with a frozen update schedule.

    Parameters
    ----------
    data : Data
        Participant fold with per-row source/prefix scaling.
    arm : str
        source_replay or prefix_labeled selects the saved 64-row batches.
    """
    fold = data.fold
    out = Path(fold["results"])
    checkpoint = data.root / f"{arm}_final.pt"
    marker = out / f"{arm}_complete.json"
    if marker.exists() and checkpoint.exists():
        return
    net = model(fold["config"]["seed"])
    start = Path(fold.get("source_fold", fold)["folder"]) / "source_best.pt"
    net.load_state_dict(torch.load(start, map_location="cpu", weights_only=True))
    seed_all(fold["config"]["seed"])
    schedule = np.load(fold["schedules"][arm], allow_pickle=False)
    training = training_settings(fold["config"])
    opt, sched = optimizer(net, len(schedule), training)
    net.train()
    for rows in schedule:
        x, y = data.batch(rows, target_norm="prefix", fit_arm=arm)
        update(net, x, y, opt, sched, training["gradient_clip_norm"])
    save_weights(net, checkpoint)
    target = sum(int(i) in data.prefix for i in schedule.ravel())
    save_json(
        marker,
        {
            "status": "complete",
            "steps": len(schedule),
            "total_presentations": schedule.size,
            "target_presentations": target,
            "source_presentations": schedule.size - target,
            "same_initial_checkpoint": str(start),
            "checkpoint": str(checkpoint),
        },
    )


@torch.no_grad()
def evaluate(data):
    """Evaluate four access arms on identical later TEST events.

    Parameters
    ----------
    data : Data
        Prepared folds with completed source, replay and labeled checkpoints.
        Saves per-query scores, midranks and paired retrieval results.
    """
    fold = data.fold
    out = Path(fold["results"])
    rows = np.asarray(data.c["test_rows"])
    assert set(rows) <= data.test
    if (out / "complete.json").exists():
        return
    # Both fitted conditions must be terminal before any target TEST output.
    for stage in ["source", "source_replay", "prefix_labeled"]:
        if read((out / f"{stage}_complete.json"))["status"] != "complete":
            raise ValueError("Incomplete fit")
    texts = fold["gallery_texts"]
    colmap = {t: i for i, t in enumerate(texts)}
    columns = np.asarray([colmap[t] for t in data.sentence_windows.iloc[rows].text])
    gallery = data.targets(fold["gallery_rows"])
    criterion = loss_function()
    results = {}
    ids = data.sentence_windows.iloc[rows].event_id.to_numpy(dtype=str)
    if ids.tolist() != data.c["test_event_ids"]:
        raise ValueError("Paired test identity mismatch")
    conditions = [
        ("no_extra_target", "source_replay", "source"),
        ("earlier_unlabeled_prefix", "source_replay", "prefix"),
        ("same_prefix_labeled", "prefix_labeled", "prefix"),
        ("whole_record_offline_reference", "source_replay", "offline"),
    ]
    models = {}
    top1_by_arm = {}
    for arm, checkpoint, norm in conditions:
        if checkpoint not in models:
            net = model(fold["config"]["seed"])
            net.load_state_dict(
                torch.load(
                    data.root / f"{checkpoint}_final.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            models[checkpoint] = net.eval()
        net = models[checkpoint]
        all_scores = []
        for pos in range(0, len(rows), 64):
            x, y = data.batch(rows[pos : pos + 64], target_norm=norm)
            pred = net(x)
            scores = criterion.get_scores(pred, gallery)
            if not torch.isfinite(scores).all():
                raise ValueError("Nonfinite test scores")
            all_scores.append(scores)
        scores = torch.cat(all_scores)
        truth = scores[torch.arange(len(rows)), torch.from_numpy(columns)][:, None]
        ranks = Rank._compute_ranks_from_scores(scores, truth, None).numpy()
        top1 = ranks < 1
        top1_by_arm[arm] = top1
        np.savez(
            out / f"{arm}_predictions.npz",
            event_ids=ids,
            scores=scores.numpy(),
            ranks=ranks,
            target_columns=columns,
            gallery_texts=np.asarray(texts),
        )
        results[arm] = {
            "n": len(rows),
            "correct_top1": int(top1.sum()),
            "top1": float(top1.mean()),
            "top5": float((ranks < 5).mean()),
            "mrr": float((1 / (1 + ranks)).mean()),
            "checkpoint": str(data.root / f"{checkpoint}_final.pt"),
            "input_normalizer": norm,
        }

    def transition(left, right):
        """Count paired query outcomes that change between two access conditions."""
        a = top1_by_arm[left]
        b = top1_by_arm[right]
        return {
            "wrong_to_correct": int((~a & b).sum()),
            "correct_to_wrong": int((a & ~b).sum()),
            "both_correct": int((a & b).sum()),
            "both_wrong": int((~a & ~b).sum()),
        }

    save_json(
        out / "complete.json",
        {
            "status": "complete",
            "subject": data.c["subject"],
            "n": len(rows),
            "gallery_size": len(texts),
            "conditions": results,
            "transitions": {
                "unlabeled_minus_no_extra": transition(
                    "no_extra_target", "earlier_unlabeled_prefix"
                ),
                "labeled_minus_unlabeled": transition(
                    "earlier_unlabeled_prefix", "same_prefix_labeled"
                ),
            },
            "prefix_exposure": data.c["prefix_exposure"],
            "test_exposure": data.c["test_exposure"],
            "inference": "descriptive only; no CI or additional seeds",
        },
    )


def fit_person(config, person_index):
    """Fit and evaluate the four target-access conditions for one participant.

    Parameters
    ----------
    config : path-like
        Access configuration locating the prepared folds.
    person_index : int
        Zero-based eligible participant in the frozen contract.
    """
    cfg = read(config)
    frozen = read(Path(cfg["results"]) / "access_contract.json")
    person = [c for c in frozen["contracts"] if c["eligible"]][person_index]
    fold = read(
        Path(cfg["scratch"]) / "folds" / person["subject"].split("/")[-1] / "fold.json"
    )
    if fold["access"] != person or not same_config(fold["config"], cfg):
        raise ValueError("The prepared fold differs from the selected access design")
    torch.set_num_threads(cfg["threads"])
    data = Data(fold)
    data.fit_transform_parameters()
    data.load_norms()
    fit_source(data)
    adapt(data, "source_replay")
    adapt(data, "prefix_labeled")
    evaluate(data)
