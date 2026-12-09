"""EEGNet word retrieval on the Nieuwland2018Large reading study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def build_word_experiment(dataset, cache, output, *, threads=4):
    """Construct the study, EEGNet and isolated-word spaCy target recipe.

    Parameters
    ----------
    dataset : path-like
        Root of the downloaded Nieuwland2018Large study.
    cache : path-like
        Directory for reusable native EEG, event and target caches.
    output : path-like
        Run directory, specific to the split used for fitting.
    threads : int
        CPU threads for the native model fit.

    Returns
    -------
    neuralbench.main.Experiment
        The seed-33 word recipe with train, validation and test fixed by
        sequence ID. The family experiment changes the supplied event splits.
    """
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment

    dataset, cache, output = map(Path, (dataset, cache, output))
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    configs = build_experiment_configs("eeg", "word", model="eegnet", quiet=True)
    config = next(c for c in configs if c["seed"] == 33)
    config.update(
        {
            "data.study.source.path": str(dataset.resolve()),
            "data.study.source.infra.folder": str(cache.resolve()),
            "data.study.source.timelines.infra.backend": "ProcessPool",
            "data.study.source.timelines.infra.max_jobs": 1,
            "data.neuro.infra.folder": str(cache.resolve()),
            "data.neuro.infra.keep_in_ram": True,
            "data.neuro.infra.max_jobs": 1,
            "data.neuro.mne_cpus": 1,
            "data.target.infra.folder": str(cache.resolve()),
            "data.target.infra.max_jobs": 1,
            "data.num_workers": 0,
            "infra.folder": str(output.resolve() / "fit"),
            "infra.gpus_per_node": 0,
            "infra.cpus_per_task": threads,
            "delete_checkpoints_on_exit": False,
            "wandb_config": None,
        }
    )
    apply_cluster(config, None)
    return Experiment(**config)


def _prepare_birm_logs(dataset):
    # The source archive embeds the E-Prime logs one directory deeper than the
    # stock site loader expects. Read only the BIRM .edat2 log members.
    destination = Path(dataset) / "prepare/BIRM/EPrime Output"
    archive = (
        Path(dataset) / "download/Raw and Processed data/Raw data/BIRM/EPrime Output.zip"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        members = [member for member in source.infolist() if not member.is_dir()]
        names = [Path(member.filename) for member in members]
        if (
            len(set(names)) != 40
            or len(members) != 40
            or any(
                name.parent != Path("EPrime Output") or name.suffix != ".edat2"
                for name in names
            )
            or sum(member.file_size for member in members) != 5632760
        ):
            raise ValueError("Unexpected BIRM E-Prime log archive layout")
        if destination.is_dir():
            for member, name in zip(members, names, strict=True):
                if (destination / name.name).read_bytes() != source.read(member):
                    raise ValueError(
                        f"Prepared log differs from the source archive: {name.name}"
                    )
            return
        with TemporaryDirectory(dir=destination.parent) as temp:
            logs = Path(temp) / "logs"
            logs.mkdir()
            for member, name in zip(members, names, strict=True):
                (logs / name.name).write_bytes(source.read(member))
            logs.rename(destination)


def prepare(dataset, cache, output):
    """Prepare reference events and per-split window identities.

    Parameters
    ----------
    dataset, cache, output : path-like
        Downloaded study directory, shared cache and reference output directory.
        Each row in the split's window table identifies a three-second word window starting
        0.5 seconds before the trigger. Split membership follows sequence ID.
    """
    from ..language.prediction_export import window_table

    experiment = build_word_experiment(dataset, cache, output)
    _prepare_birm_logs(dataset)
    events = experiment.data.study.run()
    words = events[events.type.eq("Word")]
    if words.empty or words[["sequence_id", "split"]].isna().any().any():
        raise ValueError("Missing word events or sequence assignments")
    if words.groupby("sequence_id").split.nunique().gt(1).any():
        raise ValueError("A sequence ID appears in multiple reference splits")
    root = Path(output)
    events.to_pickle(root / "events.pkl")
    for split, loader in experiment.data.prepare(events=events).items():
        window_table(loader.dataset).to_csv(root / f"{split}_windows.csv", index=True)


def fit(dataset, cache, output, threads=4):
    """Fit EEGNet and export best-checkpoint word predictions for a prepared split.

    Parameters
    ----------
    dataset, cache, output : path-like
        Study and shared cache directories and a run directory containing the
        prepared events.pkl. Validation selects the best epoch by batch top-5.
    threads : int
        CPU training threads. Predictions have 300 coordinates per EEG window.
    """
    import lightning.pytorch as pl
    import pandas as pd
    import torch

    from ..language.prediction_export import fit_retrieval

    experiment = build_word_experiment(dataset, cache, output, threads=threads)
    torch.set_num_threads(threads)
    pl.seed_everything(experiment.seed, workers=True)
    events = pd.read_pickle(Path(output) / "events.pkl")
    loaders = experiment.data.prepare(events=events)
    result = fit_retrieval(experiment, loaders, Path(output))
    order = experiment.data.neuro._channels
    if list(order.values()) != list(range(len(order))):
        raise ValueError("Expected learned EEG channel indices in insertion order")
    (Path(output) / "channel_order.json").write_text(
        json.dumps({"ordered_channels": list(order)}, indent=2) + "\n"
    )
    return result
