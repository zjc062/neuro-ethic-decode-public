"""Small EEGNet-style continuous embedding regressor; shared D05 evaluation."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class EEGNetEmbedding(nn.Module):
    """Regress a continuous image embedding from one standardized EEG window.

    Parameters
    ----------
    channels : int
        Number of EEG electrodes. The THINGS-EEG2 montage uses 63.
    dimensions : int
        Width of the image embedding. The CLIP ViT-B/32 target has 512 features.

    Attributes
    ----------
    features : nn.Sequential
        Temporal, spatial and separable convolutions and their pooling layers.
    head : nn.Linear
        Maps the 96 pooled values of a 100-sample window to the image features.
    """

    def __init__(self, channels=63, dimensions=512):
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
        self.head = nn.Linear(16 * 6, dimensions)

    def forward(self, x):
        """Map channel-standardized EEG windows to image projections.

        Parameters
        ----------
        x : torch.Tensor
            Dimensionless EEG values of shape (batch, channels, 100).

        Returns
        -------
        torch.Tensor
            Projected image vectors of shape (batch, dimensions).
        """
        return self.head(self.features(x[:, None]).flatten(1))


@torch.no_grad()
def predict(model, values, mean, scale, batch_size):
    """Standardize and encode EEG windows using the fitted channel statistics.

    Parameters
    ----------
    model : EEGNetEmbedding
        Fitted network on the same device as the statistics.
    values : numpy.ndarray
        Baseline-corrected EEG in microvolts, shape (queries, channels, 100).
        An averaged query contains the mean EEG across its selected trials.
    mean, scale : torch.Tensor
        Fit-trial channel means and scales in microvolts, shape (1, channels, 1).
    batch_size : int
        Maximum number of queries per forward pass.

    Returns
    -------
    numpy.ndarray
        Unnormalized regressed projections, shape (queries, dimensions).
    """
    model.eval()
    predictions = []
    for start in range(0, len(values), batch_size):
        x = torch.as_tensor(
            values[start : start + batch_size], device=mean.device, dtype=torch.float32
        )
        predictions.append(model((x - mean) / scale).cpu().numpy())
    return np.concatenate(predictions)


def channel_moments(x):
    """Compute per-electrode normalization from fit-eligible EEG only.

    Parameters
    ----------
    x : numpy.ndarray
        Baseline-corrected microvolt epochs, shape (fitting trials, channels, samples).

    Returns
    -------
    mean_np, scale_np : numpy.ndarray
        Float64 microvolt means and scales of shape (channels,), pooling over
        trials and time. The variance floor is 1e-6 square microvolts.
    """
    total = np.zeros(x.shape[1], np.float64)
    squared = total.copy()
    count = 0
    for start in range(0, len(x), 512):
        part = x[start : start + 512].astype(np.float64)
        total += part.sum(axis=(0, 2))
        squared += (part**2).sum(axis=(0, 2))
        count += part.shape[0] * part.shape[2]
    mean_np = total / count
    scale_np = np.sqrt(np.maximum(squared / count - mean_np**2, 1e-6))
    return mean_np, scale_np


def fit_eegnet(
    config: str | Path | dict,
    subject: int,
    device: str = "cpu",
    training_config: str | Path | dict | None = None,
):
    """Fit EEGNet on eligible trials and score its development-selected checkpoint.

    Parameters
    ----------
    config : str, Path or dict
        Reference JSON or decoded settings, including the prepared EEG and CLIP
        directories, batch size, epochs and learning rate.
    subject : int
        THINGS-EEG2 participant number. The reference uses participant 1.
    device : {"cpu", "cuda"}
        Device for model parameters and training batches. The reference uses CPU.

    training_config : str, Path or dict, optional
        Settings containing AdamW weight decay and the gradient clipping norm.

    Returns
    -------
    dict
        Retrieval report for the best development R4 top-1 epoch, with top-5
        breaking ties. Calibration sets separate cutoffs for each control and
        repeat count before the final held-out test evaluation.
    """
    import pandas as pd
    from torch.utils.data import DataLoader, TensorDataset

    from . import retrieval

    config = retrieval.load_retrieval_config(config)
    training = retrieval.retrieval_training_settings(training_config)
    optimizer_settings = {
        k: training[k] for k in ("eegnet_weight_decay", "eegnet_gradient_clip")
    }
    if type(subject) is not int or subject not in config["subjects"]:
        raise ValueError(f"Invalid subject for this reference: {subject}")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    torch.set_num_threads(config.get("cpu_threads", 8))
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    model_device = torch.device(device)
    scratch, _, records, stimuli, image_features = retrieval.load_prepared(
        config, subject
    )
    destination = scratch / "eegnet"
    destination.mkdir(exist_ok=True)
    epochs = np.load(scratch / "epochs.npy", mmap_mode="r")
    fit = records.fit_eligible.to_numpy(dtype=bool)
    x = np.asarray(epochs[fit])
    y = np.asarray(image_features[records.loc[fit, "image_row"].to_numpy()])
    mean_np, scale_np = channel_moments(x)
    mean = torch.tensor(mean_np[None, :, None], device=model_device, dtype=torch.float32)
    scale = torch.tensor(
        scale_np[None, :, None], device=model_device, dtype=torch.float32
    )
    np.savez(
        destination / "normalization.npz",
        mean=mean_np,
        scale=scale_np,
    )
    dev_gallery = pd.read_csv(scratch / "development_gallery.csv")
    dev_queries, _ = retrieval.make_queries(config, records, dev_gallery, 4)
    dev_x = retrieval.query_inputs(epochs, dev_queries)
    dev_y = image_features[dev_gallery.row.to_numpy()]
    dev_columns = np.array([q["target_column"] for q in dev_queries])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=config["eegnet_batch_size"],
        shuffle=True,
        num_workers=0,
    )
    model = EEGNetEmbedding().to(model_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["eegnet_learning_rate"],
        weight_decay=optimizer_settings["eegnet_weight_decay"],
    )
    checkpoint = destination / "checkpoint.pt"
    best_path = destination / "best.pt"
    history, best_rank, start_epoch = [], (-1, -1), 0
    best_weights = None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=model_device, weights_only=True)
        saved_optimizer = saved.get(
            "optimizer_settings",
            {"eegnet_weight_decay": 1e-4, "eegnet_gradient_clip": 5.0},
        )
        if (
            not retrieval.same_retrieval_config(saved["config"], config)
            or saved_optimizer != optimizer_settings
        ):
            raise ValueError("EEGNet checkpoint belongs to another configuration")
        best_weights = saved.get("best_model")
        if best_weights is None:
            best_weights = torch.load(
                best_path, map_location=model_device, weights_only=True
            )
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_rank, start_epoch = (
            saved["history"],
            tuple(saved["best_rank"]),
            saved["epoch"],
        )
        torch.set_rng_state(saved["rng"].cpu())
        if model_device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), model_device)
    started = time.time()
    retrieval.emit(
        dict(
            stage="EEGNET_START",
            subject=subject,
            device=str(model_device),
            fitting_trials=len(x),
            resume_epoch=start_epoch,
        )
    )
    for epoch in range(start_epoch, config["eegnet_epochs"]):
        model.train()
        loss_total = 0.0
        observations = 0
        for values, targets in loader:
            values = (values.to(model_device) - mean) / scale
            targets = targets.to(model_device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(values), targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite EEGNet loss")
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), optimizer_settings["eegnet_gradient_clip"]
            )
            optimizer.step()
            loss_total += float(loss.detach()) * len(values)
            observations += len(values)
        dev_prediction = predict(model, dev_x, mean, scale, config["eegnet_batch_size"])
        metrics = retrieval.closed_metrics(
            retrieval.unit(dev_prediction) @ dev_y.T, dev_columns
        )
        row = dict(
            epoch=epoch + 1,
            mean_training_mse=loss_total / observations,
            development_R4=metrics,
            elapsed_s=time.time() - started,
        )
        history.append(row)
        retrieval.emit(row)
        rank = (metrics["top1"], metrics["top5"])
        if rank > best_rank:
            best_rank = rank
            best_weights = copy.deepcopy(model.state_dict())
        temp = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                config=config,
                optimizer_settings=optimizer_settings,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=epoch + 1,
                history=history,
                best_rank=best_rank,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(model_device)
                if model_device.type == "cuda"
                else None,
                best_model=best_weights,
            ),
            temp,
        )
        temp.replace(checkpoint)
    if best_weights is None:
        raise ValueError("EEGNet requires at least one completed training epoch")
    temp = best_path.with_suffix(".tmp")
    torch.save(best_weights, temp)
    temp.replace(best_path)
    model.load_state_dict(best_weights)
    retrieval.save_json(destination / "training_history.json", history)
    dev_gallery.to_csv(destination / "development_gallery.csv", index=False)
    retrieval.save_json(destination / "development_queries.json", dev_queries)
    return retrieval.evaluate(
        config,
        subject,
        "eegnet",
        lambda z: predict(model, z, mean, scale, config["eegnet_batch_size"]),
        epochs,
        records,
        stimuli,
        image_features,
        y.mean(axis=0),
        dict(
            selection="Highest development R4 top1, then top5; earliest epoch breaks remaining ties.",
            fitting_trials=len(x),
            history=history,
            best_development_top1=best_rank[0],
            best_development_top5=best_rank[1],
        ),
        dict(
            architecture="EEGNet-style 8 temporal /16 spatial+separable filters, 96->512 output; MSE to CLIP embeddings",
            parameter_count=sum(p.numel() for p in model.parameters()),
            device=str(model_device),
            fit_concepts=config["concept_counts"]["fit"],
            dev_concepts=config["concept_counts"]["dev"],
            calibration_concepts=config["concept_counts"]["calibration"],
            optimizer_settings=optimizer_settings,
            trained_on_test=False,
            trained_on_calibration=False,
        ),
        prepared_dir=scratch,
    )
