"""EEG-to-acoustic-feature retrieval on word-locked NEMAR listening data."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuralbench.main import Experiment


def build_experiment(data_root: str | Path, output_dir: str | Path) -> "Experiment":
    """Compose the EEGNet speech recipe with the NEMAR BrainVision reader.

    Parameters
    ----------
    data_root
        Root of the extracted NEMAR nm000180 v1.1.3 BIDS dataset.
    output_dir
        Directory for this cohort's extractor cache, weights and predictions.

    Returns
    -------
    Experiment
        Seed-33 model using 3 s EEG windows from 60 channels at 120 Hz and
        four concatenated Wav2Vec vectors, giving 4096 acoustic features.
    """
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment
    from neuralfetch.studies.brennan2019nemar31 import Brennan2019Nemar31

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = str(output / "cache")
    grid = build_experiment_configs("eeg", "speech", model="eegnet", quiet=True)
    recipe = next(config for config in grid if config["seed"] == 33)
    recipe.update(
        {
            "data.study.source.name": Brennan2019Nemar31.__name__,
            "data.study.source.path": str(Path(data_root).resolve()),
            "data.study.source.infra.folder": cache,
            "data.study.source.timelines.infra.backend": "ProcessPool",
            "data.study.source.timelines.infra.max_jobs": 1,
            "data.study.source.timelines.infra.folder": cache,
            "data.neuro.infra.folder": cache,
            "data.neuro.infra.keep_in_ram": False,
            "data.neuro.infra.max_jobs": 1,
            "data.neuro.mne_cpus": 1,
            "data.target.extractor.infra.max_jobs": 1,
            "data.target.extractor.infra.folder": cache,
            "data.target.extractor.infra.cluster": None,
            "data.num_workers": 0,
            "infra.folder": str(output / "model"),
            "infra.gpus_per_node": 0,
            "trainer_config.enable_progress_bar": False,
            "wandb_config": None,
            "delete_checkpoints_on_exit": False,
        }
    )
    apply_cluster(recipe, None)
    return Experiment(**recipe)


def _loaders(experiment, output_dir):
    from ..language.prediction_export import window_table

    events = experiment.data.study.run()
    words = events.loc[events.type == "Word"]
    if (
        words.subject.nunique() != 31
        or words[["sequence_id", "split"]].isna().any().any()
    ):
        raise ValueError(
            "Every word from the fixed 31-person cohort needs a sentence and split"
        )
    if not (words.groupby("sequence_id").split.nunique() == 1).all():
        raise ValueError("A sentence occurred in more than one split")
    if not (words.split.eq("test") == words.sequence_id.ge(68)).all():
        raise ValueError("Test sentences must be the sequences numbered 68 and higher")

    loaders = experiment.data.prepare(events=events)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for split, loader in loaders.items():
        window_table(loader.dataset).to_csv(output / f"{split}_windows.csv", index=True)
    return loaders


def prepare(data_root: str, output_dir: str, threads: int = 4) -> dict[str, int]:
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

    Returns
    -------
    dict
        Window counts by split. Sentence IDs 68 and above form the test set.
        The native recipe reserves 20% of the remaining sentence IDs for
        validation with split seed 33.
    """
    import torch

    torch.set_num_threads(threads)
    experiment = build_experiment(data_root, output_dir)
    loaders = _loaders(experiment, output_dir)
    return {name: len(loader.dataset) for name, loader in loaders.items()}


def fit(data_root: str, output_dir: str, threads: int = 4) -> dict:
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

    Returns
    -------
    dict
        Retrieval metrics and output locations. Predictions and standardized
        targets have shape (n_windows, 4096) for each held-out split.
    """
    import lightning.pytorch as pl
    import torch

    from ..language.prediction_export import fit_retrieval

    torch.set_num_threads(threads)
    pl.seed_everything(33, workers=True)
    experiment = build_experiment(data_root, output_dir)
    return fit_retrieval(experiment, _loaders(experiment, output_dir), Path(output_dir))
