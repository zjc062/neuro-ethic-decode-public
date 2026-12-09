"""EEGNet retrieval of held-out ZuCo sentence texts and frozen GPT-2 targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuralbench.main import Experiment


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "settings/configs/zuco/sentence_retrieval.json"
)


def build_sentence_reference(
    dataset_dir: str | Path = "data/Hollenstein2018Zuco",
    output_dir: str | Path = "results/sentence_reference",
    *,
    settings: dict | None = None,
) -> Experiment:
    """Build the native ZuCo sentence retrieval experiment.

    Parameters
    ----------
    dataset_dir : path-like
        The NeuralFetch Hollenstein2018Zuco directory, or its parent. The
        dataset comprises 128-channel EEG from three reading tasks.
    output_dir : path-like
        Parent directory for the native feature and checkpoint caches.
    settings : dict, optional
        Model, training seed and native runtime settings. When omitted, reconstruct
        the prepared sentence experiment, or use the bundled settings for older exports.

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
    if settings is None:
        report_path = output / "prepared.json"
        prepared = json.loads(report_path.read_text()) if report_path.is_file() else {}
        settings = prepared.get("sentence_settings")
        if settings is None:
            defaults = json.loads(DEFAULT_CONFIG.read_text())
            if "seed" in prepared:
                defaults["seed"] = prepared["seed"]
            settings = defaults
    if not isinstance(settings, dict):
        raise ValueError("Expected a JSON object with sentence retrieval settings")
    grid = build_experiment_configs(
        "eeg", "sentence", model=settings["model"], quiet=True
    )
    for recipe in grid:
        if recipe["seed"] == settings["seed"]:
            break
    else:
        raise ValueError(
            f"Seed {settings['seed']} is absent from the native training grid"
        )
    recipe.update(settings["native_overrides"])
    recipe.update(
        {
            "data.study.source.path": str(dataset_dir),
            "data.study.source.infra.folder": cache,
            "data.neuro.infra.folder": cache,
            "data.target.infra.folder": cache,
            "infra.folder": str(output / "models"),
        }
    )
    apply_cluster(recipe, None)
    return Experiment(**recipe)


def prepare(
    dataset_dir: str | Path,
    output_dir: str | Path,
    threads: int = 1,
    *,
    config: str | Path = DEFAULT_CONFIG,
) -> dict:
    """Prepare sentence EEG windows, cached features and text-held-out splits.

    Parameters
    ----------
    dataset_dir : path-like
        Hollenstein2018Zuco study path used by the native NeuralFetch loader.
    output_dir : path-like
        Destination for ``events.pkl``, window tables by split, and cache.
    threads : int
        CPU threads available for numerical preparation.
    config : path-like
        Sentence retrieval settings used to build the native experiment.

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
    settings = json.loads(Path(config).read_text())
    experiment = build_sentence_reference(dataset_dir, out, settings=settings)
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
        "seed": experiment.seed,
        "sentence_settings": settings,
        "source_events": len(events),
        "coverage": coverage,
    }
    (out / "prepared.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def fit(
    dataset_dir: str | Path,
    output_dir: str | Path,
    threads: int = 4,
    *,
    config: str | Path = DEFAULT_CONFIG,
) -> dict:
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
    config : path-like
        Sentence retrieval settings used to build the native experiment.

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
    settings = json.loads(Path(config).read_text())
    report_path = out / "prepared.json"
    if report_path.exists():
        prepared = json.loads(report_path.read_text())
        if (
            "sentence_settings" in prepared and prepared["sentence_settings"] != settings
        ) or ("seed" in prepared and prepared["seed"] != settings["seed"]):
            raise ValueError(
                "Sentence retrieval settings differ from those used for preparation"
            )
    experiment = build_sentence_reference(dataset_dir, out, settings=settings)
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
