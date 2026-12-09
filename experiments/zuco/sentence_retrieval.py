"""EEGNet retrieval of held-out ZuCo sentence texts and frozen GPT-2 targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuralbench.main import Experiment


def build_sentence_reference(
    dataset_dir: str | Path = "data/Hollenstein2018Zuco",
    output_dir: str | Path = "results/sentence_reference",
) -> Experiment:
    """Build the native seed-33 ZuCo EEGNet configuration used for sentence retrieval.

    Parameters
    ----------
    dataset_dir : path-like
        The NeuralFetch Hollenstein2018Zuco directory, or its parent. The
        dataset comprises 128-channel EEG from three reading tasks.
    output_dir : path-like
        Parent directory for the native feature and checkpoint caches.

    Returns
    -------
    Experiment
        Native sentence task with 3-second windows at 120 Hz, frozen 768-D
        GPT-2 sentence targets, and train, validation and test split by text.
    """
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cache = str(output / "cache")
    grid = build_experiment_configs("eeg", "sentence", model="eegnet", quiet=True)
    config = next(row for row in grid if row["seed"] == 33)
    config.update(
        {
            "data.study.source.path": str(dataset_dir),
            "data.study.source.infra.folder": cache,
            "data.study.source.timelines.infra.backend": "ProcessPool",
            "data.study.source.timelines.infra.max_jobs": 1,
            "data.neuro.infra.folder": cache,
            "data.neuro.infra.keep_in_ram": False,
            "data.neuro.infra.max_jobs": 1,
            "data.neuro.mne_cpus": 1,
            "data.target.infra.folder": cache,
            "data.target.infra.max_jobs": 1,
            "data.num_workers": 0,
            "delete_checkpoints_on_exit": False,
            "infra.folder": str(output / "models"),
            "infra.gpus_per_node": 0,
            "wandb_config": None,
            "trainer_config.enable_progress_bar": False,
        }
    )
    apply_cluster(config, None)
    return Experiment(**config)


def prepare(dataset_dir: str | Path, output_dir: str | Path, threads: int = 1) -> dict:
    """Prepare sentence EEG windows, cached features and text-held-out splits.

    Parameters
    ----------
    dataset_dir : path-like
        Hollenstein2018Zuco study path used by the native NeuralFetch loader.
    output_dir : path-like
        Destination for ``events.pkl``, window tables by split, and cache.
    threads : int
        CPU threads available for numerical preparation.

    Returns
    -------
    dict
        Source event count and number of native EEG windows per split,
        where each window is associated with one sentence text.
    """
    import torch

    from ..language.prediction_export import segment_dataset, window_table

    torch.set_num_threads(threads)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    experiment = build_sentence_reference(dataset_dir, out)
    events = experiment.data.study.run()
    triggers = events.loc[events.type.eq(experiment.data.trigger_event_type)]
    if (
        triggers[["split", "text"]].isna().any().any()
        or triggers.groupby("text").split.nunique().gt(1).any()
    ):
        raise ValueError("Every sentence text must have exactly one assigned split")
    loaders = experiment.data.prepare(events=events)
    coverage = {}
    for split, loader in loaders.items():
        frame = window_table(segment_dataset(loader))
        if frame.empty or not frame.split.eq(split).all():
            raise ValueError(f"Missing or mislabeled {split} windows")
        frame.to_csv(out / f"{split}_windows.csv")
        coverage[split] = {
            "windows": len(frame),
            "subjects": sorted(frame.subject.astype(str).unique()),
        }
    events.to_pickle(out / "events.pkl")
    triggers.to_csv(out / "trigger_splits.csv")
    report = {
        "split_by": "text",
        "seed": 33,
        "source_events": len(events),
        "coverage": coverage,
    }
    (out / "prepared.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def fit(dataset_dir: str | Path, output_dir: str | Path, threads: int = 4) -> dict:
    """Train native EEGNet and score its validation-selected checkpoint on held-out texts.

    Parameters
    ----------
    dataset_dir : path-like
        Native ZuCo study directory used in preparation.
    output_dir : path-like
        Directory containing the locally prepared event table and feature
        cache. Receives predictions, fitted target scaler and test metrics.
    threads : int
        CPU threads used during fitting and evaluation.

    Returns
    -------
    dict
        Per-window retrieval metrics for the held-out test split and paths
        to best-checkpoint predictions aligned with the native window IDs.
    """
    import pandas as pd
    import torch

    from ..language.prediction_export import fit_retrieval, segment_dataset, window_table
    from ..language.window_tables import window_table_path

    torch.set_num_threads(threads)
    out = Path(output_dir)
    experiment = build_sentence_reference(dataset_dir, out)
    loaders = experiment.data.prepare(events=pd.read_pickle(out / "events.pkl"))
    for split, loader in loaders.items():
        expected = pd.read_csv(
            window_table_path(out / f"{split}_windows.csv", split), usecols=["event_id"]
        )
        if (
            window_table(segment_dataset(loader)).event_id.tolist()
            != expected.event_id.tolist()
        ):
            raise ValueError(
                f"Prepared {split} window order differs from the training loader"
            )
    return fit_retrieval(experiment, loaders, out)
