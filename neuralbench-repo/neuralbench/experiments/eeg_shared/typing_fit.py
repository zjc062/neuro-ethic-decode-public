"""Known-time key classification on Levy typing EEG epochs."""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..artifact_paths import renamed_keyword
from .typing_compare import shifted_trial_rows
from .typing_data import epoch_index_path, normalized_fit_config


class EEGNet(nn.Module):
    """EEGNet-style classifier for one-second EEG windows.

    Parameters
    ----------
    channels : int
        Number of EEG electrodes after excluding EOG channels.
    classes : int
        Number of allowed key codes represented in the training split.

    Attributes
    ----------
    features : torch.nn.Sequential
        Temporal and spatial filters followed by pooling and dropout.
    head : torch.nn.Linear
        Output weights on the flattened 16 by 6 feature map.
    """

    def __init__(self, channels, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, (1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),
            nn.Conv2d(16, 16, (1, 15), padding=(0, 7), groups=16, bias=False),
            nn.Conv2d(16, 16, (1, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(0.25),
        )
        self.head = nn.Linear(16 * 6, classes)

    def forward(self, x):
        """Compute key logits for each input window.

        Parameters
        ----------
        x : torch.Tensor
            Standardized EEG with shape (batch, channels, 100), sampled at 100 Hz.

        Returns
        -------
        torch.Tensor
            Unnormalized key scores with shape (batch, classes).
        """
        return self.head(self.features(x[:, None]).flatten(1))


def key_metrics(labels, logits, classes):
    """Score predicted keys against held-out event labels.

    Parameters
    ----------
    labels : numpy.ndarray
        Observed key codes with shape (n_events,).
    logits : numpy.ndarray
        Score matrix with shape (n_events, n_classes).
    classes : numpy.ndarray
        Key codes in score-column order.

    Returns
    -------
    dict
        Event count, accuracy, balanced accuracy, macro F1 and top-five accuracy.
    """
    predicted = classes[logits.argmax(axis=1)]
    top = classes[np.argsort(logits, axis=1)[:, -min(len(classes), 5) :]]
    return {
        "n": len(labels),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "top5": float(np.any(top == labels[:, None], axis=1).mean()),
    }


def _scores_by_subject(labels, logits, classes, subjects):
    scores = key_metrics(labels, logits, classes)
    scores["by_subject"] = {
        subject: key_metrics(
            labels[subjects == subject], logits[subjects == subject], classes
        )
        for subject in np.unique(subjects)
    }
    return scores


@torch.no_grad()
def _predict(model, epochs, mean, scale, batch_size):
    model.eval()
    scores = []
    for start in range(0, len(epochs), batch_size):
        x = torch.as_tensor(
            epochs[start : start + batch_size], device=mean.device, dtype=torch.float32
        )
        scores.append(model((x - mean) / scale).float().cpu().numpy())
    return np.concatenate(scores)


def _training_moments(epochs, train, device):
    total = np.zeros(epochs.shape[1], np.float64)
    square = total.copy()
    for start in range(0, len(train), 512):
        block = epochs[train[start : start + 512]].astype(np.float64)
        total += block.sum(axis=(0, 2))
        square += (block * block).sum(axis=(0, 2))
    n = len(train) * epochs.shape[2]
    mean = total / n
    scale = np.sqrt(np.maximum(square / n - mean**2, 1e-6))
    return tuple(
        torch.as_tensor(a[None, :, None], dtype=torch.float32, device=device)
        for a in (mean, scale)
    )


@renamed_keyword("manifest", "epoch_index")
def fit_epochs(
    epoch_index,
    output_dir,
    variant,
    device="cpu",
    seed=264,
    epochs=15,
    batch_size=256,
    learning_rate=0.001,
    threads=4,
):
    """Fit a key classifier and evaluate aligned and time-jittered test windows.

    Parameters
    ----------
    epoch_index : str or pathlib.Path
        Path to the recording index from typing setup. Each recording points to
        an NPZ beside the index or in a subdirectory. Epochs have shape (events, sensors, 100).
        Sentence-group split codes 0, 1 and 2 denote training, validation and test.
    output_dir : str or pathlib.Path
        Directory for this variant's checkpoint, best weights, report and held-out logits.
        A repeated call resumes this fit; use a new directory after replacing the input epochs.
    variant : {"class_balanced", "unweighted"}
        Inverse-frequency weighted or ordinary cross entropy. The former selects
        by validation balanced accuracy and the latter selects by validation accuracy.
    device : str
        Torch device for model fitting and inference.
    seed : int
        Seed for parameter initialization, minibatch ordering and pairing controls.
    epochs : int
        Number of passes over the training keys.
    batch_size : int
        Maximum number of EEG windows in each minibatch.
    learning_rate : float
        AdamW learning rate.
    threads : int
        CPU threads used by Torch.

    Returns
    -------
    str
        Path to the EEGNet results JSON. Accuracy values are fractions over test keys
        whose codes occurred in training. Positive jitter amplitudes are in seconds.
    """
    selection = {"class_balanced": "balanced_accuracy", "unweighted": "accuracy"}
    if variant not in selection:
        raise ValueError(f"Unknown EEGNet training variant {variant!r}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    source = epoch_index_path(epoch_index)
    output = Path(output_dir)
    prepared = json.loads(source.read_text())
    config = dict(epoch_start_s=-0.2, epoch_end_s=0.8, epoch_hz=100, max_records=0)
    config.update(prepared.get("config", {}))
    config.update(
        epoch_index=str(source),
        variant=variant,
        seed=seed,
        gpu_epochs=epochs,
        gpu_batch_size=batch_size,
        gpu_learning_rate=learning_rate,
        threads=threads,
        device=str(device),
        validation_selection=selection[variant],
        loss="class_balanced_cross_entropy"
        if variant == "class_balanced"
        else "unweighted_cross_entropy",
    )
    result_path = output / "eegnet_results.json"
    prediction_path = output / "test_key_logits.npz"
    best_path = output / "eegnet_best.pt"
    if result_path.exists():
        saved = json.loads(result_path.read_text())
        if normalized_fit_config(saved["config"]) != config:
            raise ValueError(f"Existing result in {output} uses different settings")
        if prediction_path.exists() and best_path.exists():
            return str(result_path)

    device = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    records = prepared["recordings"]
    channels = records[0]["channels"]
    eeg = np.array([i for i, name in enumerate(channels) if "EOG" not in name.upper()])
    epochs_by_record, labels, splits, subjects, record_ids, groups, rows = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for record in records:
        if record["channels"] != channels:
            raise ValueError("Channel order differs between typing EEG recordings")
        with np.load(source.parent / record["epoch_path"], allow_pickle=False) as archive:
            epochs_by_record.append(archive["epochs"][:, eeg])
            codes = archive["codes"]
            labels.append(codes)
            splits.append(archive["splits"])
            subjects.append(np.repeat(str(record["subject"]), len(codes)))
            record_ids.append(np.repeat(str(record["recording"]), len(codes)))
            groups.append(archive["groups"])
            rows.append(np.arange(len(codes)))
    x = np.concatenate(epochs_by_record)
    del epochs_by_record
    y, split, subjects, record_ids, groups, rows = map(
        np.concatenate, (labels, splits, subjects, record_ids, groups, rows)
    )
    letters_and_controls = [8, 13, 32, *range(97, 123)]
    classes = np.unique(y[(split == 0) & np.isin(y, letters_and_controls)])
    known = np.isin(y, classes)
    train, val, test = (np.flatnonzero((split == part) & known) for part in (0, 1, 2))
    if not all(len(part) for part in (train, val, test)):
        raise ValueError("Training, validation and test each need at least one known key")
    mean, scale = _training_moments(x, train, device)
    targets = np.searchsorted(classes, y[train])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x[train]), torch.from_numpy(targets)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = EEGNet(len(eeg), len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    counts = np.bincount(targets, minlength=len(classes)).astype(float)
    weights = None
    if variant == "class_balanced":
        weights = torch.tensor(
            len(train) / (len(classes) * counts), device=device, dtype=torch.float32
        )
    criterion = nn.CrossEntropyLoss(weight=weights)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = -1.0
    checkpoint_path = output / "eegnet_checkpoint.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if normalized_fit_config(checkpoint["config"]) != config:
            raise ValueError(f"Existing checkpoint in {output} uses different settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history, best_score = checkpoint["history"], checkpoint["best_score"]
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
    for epoch in range(len(history), epochs):
        model.train()
        total_loss = 0.0
        for batch, target in loader:
            batch = (batch.to(device, non_blocking=True).float() - mean) / scale
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), target.to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total_loss += float(loss.detach())
        validation = key_metrics(
            y[val], _predict(model, x[val], mean, scale, batch_size), classes
        )
        history.append(
            dict(epoch=epoch + 1, loss=total_loss / len(loader), validation=validation)
        )
        if validation[selection[variant]] > best_score:
            best_score = validation[selection[variant]]
            torch.save(model.state_dict(), best_path.with_suffix(".tmp"))
            best_path.with_suffix(".tmp").replace(best_path)
        checkpoint = dict(
            config=config,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            history=history,
            best_score=best_score,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        )
        torch.save(checkpoint, checkpoint_path.with_suffix(".tmp"))
        checkpoint_path.with_suffix(".tmp").replace(checkpoint_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    logits = _predict(model, x[test], mean, scale, batch_size)
    np.savez_compressed(
        prediction_path,
        logits=logits,
        labels=y[test],
        classes=classes,
        subject=subjects[test],
        recording=record_ids[test],
        sentence_group=groups[test],
        epoch_row=rows[test],
    )
    prior = key_metrics(y[test], np.broadcast_to(counts, logits.shape), classes)
    prior["majority_class"] = int(classes[counts.argmax()])
    controls = []
    if variant == "unweighted":
        cell_keys = np.char.add(np.char.add(record_ids[test], "|"), groups[test])
        _, group_sizes = np.unique(cell_keys, return_counts=True)
        for replicate, permutation in enumerate(
            shifted_trial_rows(record_ids[test], groups[test], seed)
        ):
            metrics = _scores_by_subject(
                y[test], logits[permutation], classes, subjects[test]
            )
            controls.append(
                dict(
                    replicate=replicate,
                    unshifted_singleton_queries=int((group_sizes == 1).sum()),
                    **metrics,
                )
            )
    conditions = {"0.0": _scores_by_subject(y[test], logits, classes, subjects[test])}
    offsets = config.get("jitter_s", [0.0, 0.1, 0.25, 0.5])[1:]
    jitter_logits = [[] for _ in offsets]
    for record in records:
        with np.load(source.parent / record["epoch_path"], allow_pickle=False) as archive:
            take = np.isin(archive["codes"][archive["splits"] == 2], classes)
            if not np.any(take):
                continue
            jitter = archive["jitter_epochs"]
            for offset, predictions in enumerate(jitter_logits):
                predictions.append(
                    _predict(model, jitter[offset][:, eeg][take], mean, scale, batch_size)
                )
    for offset, predictions in zip(offsets, jitter_logits, strict=True):
        conditions[str(offset)] = _scores_by_subject(
            y[test], np.concatenate(predictions), classes, subjects[test]
        )
    result = dict(
        variant=variant,
        model="EEGNet-style small convolutional classifier",
        device=str(device),
        training_n=len(train),
        validation_n=len(val),
        test_n=len(test),
        classes=classes.tolist(),
        eeg_channels=[channels[i] for i in eeg],
        config=config,
        epoch_history=history,
        selection_metric=selection[variant],
        best_validation_score=best_score,
        best_validation_balanced_accuracy=best_score
        if variant == "class_balanced"
        else None,
        global_training_frequency_baseline=prior,
        same_recording_sentence_pairing_controls=controls,
        test_key_conditions=conditions,
    )
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(result_path)
    return str(result_path)
