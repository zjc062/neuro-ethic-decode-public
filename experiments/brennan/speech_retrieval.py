"""EEG-to-acoustic-feature retrieval on word-locked NEMAR listening data."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuralbench.main import Experiment


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "settings/configs/brennan/speech_retrieval.json"
)


def build_experiment(
    data_root: str | Path, output_dir: str | Path, settings: dict | None = None
) -> "Experiment":
    """Compose the EEGNet speech recipe with the NEMAR BrainVision reader.

    Parameters
    ----------
    data_root
        Root of the extracted NEMAR nm000180 v1.1.3 BIDS dataset.
    output_dir
        Directory for this cohort's extractor cache, weights and predictions.
    settings
        Speech retrieval settings. Direct callers default to the bundled recipe.

    Returns
    -------
    Experiment
        The published recipe uses 3 s EEG windows from 60 channels at 120 Hz and
        four concatenated Wav2Vec vectors, giving 4096 acoustic features in the default recipe.
    """
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment
    from neuralfetch.studies.brennan2019nemar31 import Brennan2019Nemar31

    if settings is None:
        settings = json.loads(DEFAULT_CONFIG.read_text())
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = str(output / "cache")
    grid = build_experiment_configs("eeg", "speech", model=settings["model"], quiet=True)
    seed = settings["seed"]
    recipe = next((item for item in grid if item["seed"] == seed), None)
    if recipe is None:
        raise ValueError(f"Brennan model seed {seed} is absent from the NeuralBench grid")
    recipe.update(settings["recipe_overrides"])
    recipe.update(
        {
            "data.study.source.name": Brennan2019Nemar31.__name__,
            "data.study.source.path": str(Path(data_root).resolve()),
            "data.study.source.infra.folder": cache,
            "data.study.source.timelines.infra.folder": cache,
            "data.study.split.test_split_query": (
                f"sequence_id >= {settings['first_test_sentence']}"
            ),
            "data.neuro.infra.folder": cache,
            "data.target.extractor.infra.folder": cache,
            "infra.folder": str(output / "model"),
        }
    )
    apply_cluster(recipe, None)
    return Experiment(**recipe)


def _loaders(experiment, output_dir, settings):
    from ..language.prediction_export import window_table

    events = experiment.data.study.run()
    words = events.loc[events.type == "Word"]
    if (
        words.subject.nunique() != settings["expected_participants"]
        or words[["sequence_id", "split"]].isna().any().any()
    ):
        raise ValueError(
            "Every word from the configured cohort needs a sentence and split"
        )
    if not (words.groupby("sequence_id").split.nunique() == 1).all():
        raise ValueError("A sentence occurred in more than one split")
    first = settings["first_test_sentence"]
    if not (words.split.eq("test") == words.sequence_id.ge(first)).all():
        raise ValueError(
            f"Test sentences must be the sequences numbered {first} and higher"
        )

    loaders = experiment.data.prepare(events=events)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for split, loader in loaders.items():
        window_table(loader.dataset).to_csv(output / f"{split}_windows.csv", index=True)
    return loaders


def prepare(
    data_root: str, output_dir: str, threads: int = 4, config: str | Path = DEFAULT_CONFIG
) -> dict[str, int]:
    """Prepare word-aligned EEG, frozen targets and per-split window tables.

    Parameters
    ----------
    data_root
        NEMAR BIDS root with BrainVision recordings, TSV sidecars, original
        word annotation and the twelve WAV segments.
    output_dir
        Directory for reusable caches and train, validation and test CSV files.
    threads
        Number of PyTorch CPU threads.
    config
        JSON file containing the recipe, cohort and sentence split settings.

    Returns
    -------
    dict
        Window counts by split. The first held-out sentence is specified in
        the workflow settings.
    """
    import torch

    settings = json.loads(Path(config).read_text())
    torch.set_num_threads(threads)
    experiment = build_experiment(data_root, output_dir, settings)
    loaders = _loaders(experiment, output_dir, settings)
    return {name: len(loader.dataset) for name, loader in loaders.items()}


def fit(
    data_root: str, output_dir: str, threads: int = 4, config: str | Path = DEFAULT_CONFIG
) -> dict:
    """Fit EEGNet and score word-locked acoustic retrieval using the best checkpoint.

    Parameters
    ----------
    data_root
        Directory containing the 31-participant NEMAR converted cohort.
    output_dir
        Destination of validation and test window predictions, metrics and
        the target scaler fitted on training windows only.
    threads
        Number of PyTorch CPU threads.
    config
        JSON file containing the recipe, cohort and sentence split settings.

    Returns
    -------
    dict
        Retrieval metrics and output locations. Predictions and standardized
        targets have shape (n_windows, 4096) for each held-out split.
    """
    import lightning.pytorch as pl
    import torch

    from ..language.prediction_export import fit_retrieval

    settings = json.loads(Path(config).read_text())
    torch.set_num_threads(threads)
    pl.seed_everything(settings["seed"], workers=True)
    experiment = build_experiment(data_root, output_dir, settings)
    return fit_retrieval(
        experiment, _loaders(experiment, output_dir, settings), Path(output_dir)
    )
