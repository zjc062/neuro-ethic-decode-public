"""EEGNet word retrieval on the Nieuwland2018Large reading study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "settings/configs/nieuwland/word_retrieval.json"
)


def build_word_experiment(dataset, cache, output, *, threads=4, config=DEFAULT_CONFIG):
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
    config : path-like
        Model recipe, training seed and Birmingham log archive settings.

    Returns
    -------
    neuralbench.main.Experiment
        The configured word recipe with train, validation and test fixed by
        sequence ID. The family experiment changes the supplied event splits.
    """
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment

    dataset, cache, output = map(Path, (dataset, cache, output))
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(config).read_text())
    configs = build_experiment_configs("eeg", "word", model=protocol["model"], quiet=True)
    try:
        recipe = next(c for c in configs if c["seed"] == protocol["seed"])
    except StopIteration as exc:
        raise ValueError(f"No native word recipe for seed {protocol['seed']}") from exc
    recipe.update(protocol["neuralbench_settings"])
    recipe.update(
        {
            "data.study.source.path": str(dataset.resolve()),
            "data.study.source.infra.folder": str(cache.resolve()),
            "data.neuro.infra.folder": str(cache.resolve()),
            "data.target.infra.folder": str(cache.resolve()),
            "infra.folder": str(output.resolve() / "fit"),
            "infra.cpus_per_task": threads,
        }
    )
    apply_cluster(recipe, None)
    return Experiment(**recipe)


def _prepare_birm_logs(dataset, config=DEFAULT_CONFIG):
    # The source archive embeds the E-Prime logs one directory deeper than the
    # stock site loader expects. Read only the BIRM .edat2 log members.
    logs = json.loads(Path(config).read_text())["birmingham_logs"]
    destination = Path(dataset) / logs["destination"]
    archive = Path(dataset) / logs["archive"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        members = [member for member in source.infolist() if not member.is_dir()]
        names = [Path(member.filename) for member in members]
        if (
            len(set(names)) != logs["expected_files"]
            or len(members) != logs["expected_files"]
            or any(
                name.parent != Path(logs["member_directory"]) or name.suffix != ".edat2"
                for name in names
            )
            or sum(member.file_size for member in members) != logs["expected_bytes"]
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
            prepared = Path(temp) / "logs"
            prepared.mkdir()
            for member, name in zip(members, names, strict=True):
                (prepared / name.name).write_bytes(source.read(member))
            prepared.rename(destination)


def prepare(dataset, cache, output, config=DEFAULT_CONFIG):
    """Prepare reference events and per-split window identities.

    Parameters
    ----------
    dataset, cache, output : path-like
        Downloaded study directory, shared cache and reference output directory.
        Each row in the split's window table identifies a three-second word window starting
        0.5 seconds before the trigger. Split membership follows sequence ID.
    """
    from ..language.prediction_export import window_table

    experiment = build_word_experiment(dataset, cache, output, config=config)
    _prepare_birm_logs(dataset, config)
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


def fit(dataset, cache, output, threads=4, config=DEFAULT_CONFIG):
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

    experiment = build_word_experiment(
        dataset, cache, output, threads=threads, config=config
    )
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
