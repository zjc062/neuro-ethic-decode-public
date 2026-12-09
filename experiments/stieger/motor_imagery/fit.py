"""Fit the native four-class EEGNet and evaluate held-out Stieger participants."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import DEFAULT_CONFIG
from .data import run_writer


def _prepare_model(study_path, cache_dir, threads, config):
    import torch

    from .data import load_data

    # The original fit and held-person evaluation used deterministic CPU operators.
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    experiment, loaders = load_data(study_path, cache_dir, threads=threads, config=config)
    experiment.prepare_pl_module(loaders["train"], loaders["val"])
    return experiment, loaders


def fit(
    study_path: str,
    cache_dir: str,
    output_dir: str,
    threads: int = 4,
    config: str | Path = DEFAULT_CONFIG,
) -> str:
    """Fit four-class EEGNet on the participant-disjoint Stieger split.

    Training uses four-second cue windows, class-weighted smoothed cross-entropy,
    and the native 40-epoch schedule with early stopping on validation balanced
    accuracy. Only training and validation loaders reach the trainer.

    Parameters
    ----------
    study_path : str
        Directory of the Stieger2021Continuous NeuralFetch study.
    cache_dir : str
        Directory for the native EEG and event caches.
    output_dir : str
        Directory in which to publish the best validation checkpoint. If training
        already completed here, resume with the test stage or choose a new directory.
    threads : int
        Number of CPU threads for PyTorch operations.
    config : str or Path
        JSON file selecting the NeuralBench recipe and reference cohort.

    Returns
    -------
    str
        Path to the selected Lightning checkpoint, named ``best.ckpt``.
    """
    directory = Path(output_dir)
    with run_writer(directory):
        return _fit_checkpoint(
            study_path, cache_dir, threads, directory / "best.ckpt", config
        )


def _fit_checkpoint(study_path, cache_dir, threads, dest, config):
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    experiment, loaders = _prepare_model(study_path, cache_dir, threads, config)
    settings = experiment.trainer_config
    with TemporaryDirectory(dir=dest.parent) as temporary:
        checkpoint = ModelCheckpoint(
            dirpath=temporary,
            filename="best",
            monitor=settings.monitor,
            mode=settings.mode,
            save_top_k=1,
            save_weights_only=True,
            enable_version_counter=False,
        )
        early_stop = EarlyStopping(
            monitor=settings.monitor,
            mode=settings.mode,
            patience=settings.patience,
        )
        trainer = settings.build(
            logger=False,
            callbacks=[early_stop, checkpoint],
            accelerator="cpu",
            devices=1,
        )
        # The native method includes its initial validation and full OneCycle schedule.
        experiment.fit(trainer, loaders["train"], loaders["val"])
        if not checkpoint.best_model_path:
            raise RuntimeError("EEGNet finished without a validation-selected checkpoint")
        Path(checkpoint.best_model_path).replace(dest)
    return str(dest)


def evaluate(
    study_path: str,
    cache_dir: str,
    output_dir: str,
    threads: int = 4,
    checkpoint: str | None = None,
    config: str | Path = DEFAULT_CONFIG,
) -> dict:
    """Score aligned predictions and the training-class prior on held-out people.

    Parameters
    ----------
    study_path : str
        Directory of the Stieger2021Continuous NeuralFetch study used for fitting.
    cache_dir : str
        Directory for the native EEG and event caches.
    output_dir : str
        Parent of a new ``evaluation`` directory. It receives the query metadata,
        the training prior, and the test event IDs, logits of shape
        ``(n_queries, 4)``, and zero-based class indices of shape ``(n_queries,)``.
    threads : int
        Number of CPU threads for PyTorch operations.
    config : str or Path
        JSON file selecting the NeuralBench recipe and reference cohort.
    checkpoint : str, optional
        Validation-selected Lightning checkpoint. Defaults to ``output_dir/best.ckpt``.
        Use a separate output directory to evaluate a different checkpoint.

    Returns
    -------
    dict
        Pooled and per-participant four-class metrics for both arms, including
        the mean participant-level balanced accuracy and the paired prior contrast.
    """
    directory = Path(output_dir)
    with run_writer(directory, allow_checkpoint=True):
        local_checkpoint = directory / "best.ckpt"
        model_path = Path(checkpoint) if checkpoint is not None else local_checkpoint
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing training checkpoint: {model_path}")
        if local_checkpoint.exists() and not model_path.samefile(local_checkpoint):
            raise ValueError(
                f"{directory} contains a different best.ckpt. "
                "Choose a new output_dir to evaluate an external checkpoint."
            )
        return _evaluate_checkpoint(
            study_path, cache_dir, threads, directory, model_path, config
        )


def _evaluate_checkpoint(study_path, cache_dir, threads, directory, model_path, config):
    import torch
    from lightning.pytorch.callbacks import Callback

    from .analysis import ALIGNED, PRIOR, summarize
    from .data import event_ids, trial_rows

    destination = directory / "evaluation"
    state = torch.load(model_path, map_location="cpu", weights_only=True)["state_dict"]
    experiment, loaders = _prepare_model(study_path, cache_dir, threads, config)
    module = experiment._brain_module
    module.load_state_dict(state, strict=True)
    mapping = {
        int(code): int(label)
        for code, label in experiment.data.target._label_to_ind.items()
    }
    if mapping != {1: 0, 2: 1, 3: 2, 4: 3}:
        raise ValueError(f"Unexpected Stieger cue-to-class mapping: {mapping}")

    train = trial_rows(loaders["train"].dataset, "train")
    train_labels = [mapping[int(row["code"])] for row in train]
    counts = np.bincount(train_labels, minlength=4)
    if min(counts) == 0:
        raise ValueError("Each of the four motor cues must occur in training")
    frequencies = counts / len(train_labels)
    queries = [
        {key: row[key] for key in ("event_id", "subject", "timeline", "code")}
        | {"target_class": mapping[int(row["code"])]}
        for row in trial_rows(loaders["test"].dataset, "test")
    ]
    query_ids = [row["event_id"] for row in queries]
    logits_by_batch = []
    truth_by_batch = []
    collected_ids = []

    class CollectPredictions(Callback):
        def on_test_batch_end(
            self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
        ):
            logits, truth = outputs
            if (
                logits.ndim != 2
                or logits.shape[1] != 4
                or not torch.isfinite(logits).all()
            ):
                raise ValueError("Expected one finite four-class logit vector per query")
            logits_by_batch.append(logits.detach().cpu().numpy())
            truth_by_batch.append(truth.detach().cpu().numpy())
            collected_ids.extend(event_ids(batch))

    trainer = experiment.trainer_config.build(
        logger=False,
        callbacks=[CollectPredictions()],
        accelerator="cpu",
        devices=1,
    )
    native_metrics = trainer.test(module, dataloaders=loaders["test"], verbose=False)[0]
    logits = np.concatenate(logits_by_batch)
    truth = np.concatenate(truth_by_batch)
    if collected_ids != query_ids or truth.tolist() != [
        row["target_class"] for row in queries
    ]:
        raise ValueError(
            "Held-out predictions differ from the test trial order or labels"
        )

    report = summarize(
        queries,
        truth.tolist(),
        {
            ALIGNED: logits.argmax(1).tolist(),
            PRIOR: [int(frequencies.argmax())] * len(queries),
        },
    )
    support = {
        "queries": queries,
        "mapping": mapping,
        "train_queries": len(train),
        "train_class_counts": counts.tolist(),
        "train_class_frequency": frequencies.tolist(),
    }
    # Publish all four aligned artifacts together after the final batch succeeds.
    with TemporaryDirectory(dir=directory) as temporary:
        staged = Path(temporary) / "evaluation"
        staged.mkdir()
        np.savez(
            staged / "predictions.npz",
            event_ids=np.asarray(query_ids),
            logits=logits,
            truth=truth,
        )
        for name, data in (
            ("support", support),
            ("native_test_metrics", native_metrics),
            ("summary", {"results": report}),
        ):
            (staged / f"{name}.json").write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
        staged.rename(destination)
    return report
