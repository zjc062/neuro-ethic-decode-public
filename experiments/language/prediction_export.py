"""Train native EEG language references and export best-checkpoint window predictions."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import lightning.pytorch as pl
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from neuralbench.main import Experiment
    from neuralset.dataloader import Batch, SegmentDataset


def segment_dataset(loader: DataLoader) -> SegmentDataset:
    """Torch types the native pipeline's cue-aligned SegmentDataset as a generic Dataset."""
    return cast("SegmentDataset", loader.dataset)


def window_table(dataset_or_batch: SegmentDataset | Batch) -> pd.DataFrame:
    """Identify each EEG window by the original timeline, trigger index and interval.

    Parameters
    ----------
    dataset_or_batch : SegmentDataset or Batch
        Native segments and their trigger events in dataset or actual batch order.

    Returns
    -------
    pandas.DataFrame
        One row per window with original trigger metadata, a unique ``event_id``
        and ``window_start`` and ``window_duration`` in seconds.
    """
    frame = dataset_or_batch.triggers.copy()
    segments = dataset_or_batch.segments
    starts = [float(segment.start) for segment in segments]
    durations = [float(segment.duration) for segment in segments]
    ids = [
        f"{timeline}:{index}:{start.hex()}:{duration.hex()}"
        for timeline, index, start, duration in zip(
            frame.timeline, frame.index, starts, durations, strict=True
        )
    ]
    frame.insert(0, "event_id", ids)
    frame["window_start"] = starts
    frame["window_duration"] = durations
    if not frame.event_id.is_unique:
        raise ValueError("Native segments contain repeated window identities")
    return frame


window_manifest = window_table  # Former public name.


class _WindowPredictions(pl.Callback):
    def __init__(self, dataset, directory: Path):
        self.windows = window_table(dataset)
        self.directory = directory
        self.offset = 0
        self.arrays: dict[str, np.memmap] = {}

    def _append(self, outputs, batch):
        predictions, targets = outputs
        actual = window_table(batch).event_id.tolist()
        end = self.offset + len(actual)
        if actual != self.windows.event_id.iloc[self.offset : end].tolist():
            raise ValueError(
                "Predicted window order differs from the prepared window table"
            )
        for name, tensor in (("y_pred", predictions), ("y_true", targets)):
            values = tensor.detach().cpu().numpy()
            if len(values) != len(actual) or not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid {name} for window batch at offset {self.offset}"
                )
            if name not in self.arrays:
                self.arrays[name] = np.lib.format.open_memmap(
                    self.directory / f"{name}.npy",
                    mode="w+",
                    dtype=values.dtype,
                    shape=(len(self.windows), *values.shape[1:]),
                )
            self.arrays[name][self.offset : end] = values
        self.offset = end

    def on_validation_batch_end(
        self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self._append(outputs, batch)

    def on_test_batch_end(
        self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self._append(outputs, batch)

    def save(self, output_dir: Path, split: str) -> None:
        if self.offset == 0 or self.offset != len(self.windows):
            raise ValueError(f"Incomplete {split} window predictions")
        frame = self.windows
        tmp = self.directory / "predictions.npz"
        np.savez_compressed(
            tmp,
            y_pred=self.arrays["y_pred"],
            y_true=self.arrays["y_true"],
            event_id=frame.event_id.to_numpy(dtype=str),
            subject=frame.subject.to_numpy(dtype=str),
            text=frame.text.to_numpy(dtype=str),
            window_start=frame.window_start.to_numpy(),
            window_duration=frame.window_duration.to_numpy(),
        )
        tmp.replace(output_dir / f"{split}_predictions.npz")
        frame.to_csv(output_dir / f"{split}_windows.csv")


def fit_retrieval(
    experiment: Experiment, loaders: Mapping[str, DataLoader], output_dir: str | Path
) -> dict:
    """Fit the configured native model and score its best validation checkpoint.

    Parameters
    ----------
    experiment : Experiment
        Seeded NeuralBench reference with the task loss, target scaler, early
        stopping rule and optimizer. The target scaler, when used, is fitted
        on training windows.
    loaders : mapping of str to DataLoader
        Native training, validation and test loaders keyed by ``train``, ``val``
        and ``test``. Validation and test loaders follow the segment order.
    output_dir : path-like
        Directory for the selected model weights, metrics, window tables
        and prediction archives. Each archive has one target and prediction
        vector per window, with shape ``(n_windows, embedding_dim)``.

    Returns
    -------
    dict
        Test metrics, model size and split sizes. Artifact paths in the report
        are relative to ``output_dir``.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(experiment.seed, workers=True)
    experiment.setup_run()
    trainer = experiment.setup_trainer()
    experiment.prepare_pl_module(loaders["train"], loaders["val"])
    experiment.fit(trainer, loaders["train"], loaders["val"])
    selector = trainer.checkpoint_callback
    if (
        selector is None
        or not hasattr(selector, "best_model_path")
        or not selector.best_model_path
    ):
        raise RuntimeError("Training did not select a validation checkpoint")
    checkpoint = Path(selector.best_model_path)
    shutil.copyfile(checkpoint, out / "best.ckpt")
    scaler = experiment.target_scaler
    if scaler is not None:
        if scaler._mean is None or scaler._var is None or scaler._scale is None:
            raise RuntimeError("Target scaler has not been fitted")
        np.savez(
            out / "fitted_target_scaler.npz",
            _mean=scaler._mean.cpu().numpy(),
            _var=scaler._var.cpu().numpy(),
            _scale=scaler._scale.cpu().numpy(),
            _n_samples_seen=scaler._n_samples_seen,
            _original_shape=np.asarray(scaler._original_shape),
        )
    for split in ("val", "test"):
        evaluator = experiment.setup_trainer(is_test=True)
        with TemporaryDirectory(dir=out) as temp:
            collector = _WindowPredictions(segment_dataset(loaders[split]), Path(temp))
            # Lightning attaches this list to the trainer during initialization.
            callbacks: list[pl.Callback] = getattr(evaluator, "callbacks")
            callbacks.append(collector)
            score = evaluator.validate if split == "val" else evaluator.test
            metrics = score(
                experiment._brain_module,
                dataloaders=loaders[split],
                ckpt_path=str(checkpoint),
            )[0]
            collector.save(out, split)
    summary = {
        "status": "complete",
        "task": experiment.task_name,
        "seed": experiment.seed,
        "best_checkpoint": "best.ckpt",
        "metrics": dict(metrics),
        "total_parameters": experiment._n_total_params,
        "trainable_parameters": experiment._n_trainable_params,
        "split_windows": {
            split: len(segment_dataset(loader)) for split, loader in loaders.items()
        },
        "test_predictions": "test_predictions.npz",
        "validation_predictions": "val_predictions.npz",
        "prediction_metadata": "test_windows.csv",
        "target_scaler_samples": None if scaler is None else scaler._n_samples_seen,
    }
    (out / "complete.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary
