"""Prepare the held-participant Stieger motor-imagery cohort with native NeuralBench."""

import csv
from contextlib import contextmanager
from filecmp import cmp as same_contents
from pathlib import Path
from tempfile import TemporaryDirectory

from ...artifact_paths import renamed_path
from . import DEFAULT_CONFIG, read_settings


@contextmanager
def run_writer(directory, *, allow_checkpoint=False):
    """Reserve a motor run for one setup, train or test stage."""
    from filelock import FileLock, Timeout

    directory.mkdir(parents=True, exist_ok=True)
    lock = FileLock(directory / ".motor-writer.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as error:
        raise RuntimeError(f"A motor stage is already writing to {directory}") from error
    try:
        if (directory / "evaluation").exists():
            raise FileExistsError(
                f"Evaluation already exists: {directory / 'evaluation'}. "
                "Choose a new output_dir for another run."
            )
        if not allow_checkpoint and (directory / "best.ckpt").exists():
            raise FileExistsError(
                f"Training checkpoint already exists: {directory / 'best.ckpt'}. "
                "Run the test stage to evaluate it, or choose a new output_dir to fit again."
            )
        yield
    finally:
        lock.release()


def build_experiment(study_path, cache_dir, threads=1, *, recipe=None):
    """Construct the configured EEGNet experiment for Stieger motor imagery.

    Parameters
    ----------
    study_path : str or Path
        NeuralFetch dataset directory ending in ``moabb/Stieger2021Continuous``,
        containing the local ``timelines.csv`` and ``download/`` recordings.
    cache_dir : str or Path
        Writable root for the native event, EEG and experiment caches.
    threads : int
        Number of MNE preprocessing threads.
    recipe : dict, optional
        NeuralBench modality, task, model and seed from the workflow settings.

    Returns
    -------
    neuralbench.main.Experiment
        Native four-class EEGNet configuration, including subject-level splits,
        four-second cue windows, a weighted smoothed loss and the selected seed.
    """
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment

    source = Path(study_path).expanduser().absolute()
    cache = Path(cache_dir).expanduser().absolute()
    cache.mkdir(parents=True, exist_ok=True)
    if recipe is None:
        recipe = read_settings()["neuralbench_recipe"]
    configs = build_experiment_configs(
        recipe["modality"], recipe["task"], model=recipe["model"], quiet=True
    )
    try:
        config = next(
            candidate for candidate in configs if candidate["seed"] == recipe["seed"]
        )
    except StopIteration:
        raise ValueError(f"No matching NeuralBench recipe for {recipe}") from None
    config.update(
        {
            "data.study.source.path": str(source),
            "data.study.source.infra.folder": str(cache / "events"),
            "data.study.source.timelines.infra.backend": "Cached",
            "data.study.source.timelines.infra.folder": str(cache / "events"),
            "data.num_workers": 0,
            "data.neuro.infra.folder": str(cache / "eeg"),
            "data.neuro.infra.keep_in_ram": False,
            "data.neuro.infra.max_jobs": 1,
            "data.neuro.mne_cpus": threads,
            "infra.folder": str(cache / "experiment"),
            "delete_checkpoints_on_exit": False,
            "save_test_predictions": True,
            "wandb_config": None,
            "trainer_config.enable_progress_bar": False,
        }
    )
    apply_cluster(config, None)
    return Experiment(**config)


def load_data(study_path, cache_dir, threads=1, config=DEFAULT_CONFIG):
    """Load the full 62-participant cohort using NeuralBench's cue-aligned windows.

    Parameters
    ----------
    study_path, cache_dir : str or Path
        Native Stieger study and writable cache directories, as in ``build_experiment``.
    threads : int
        Number of MNE preprocessing threads.
    config : str or Path
        JSON file selecting the NeuralBench recipe and reference cohort.

    Returns
    -------
    experiment : neuralbench.main.Experiment
        Native experiment with its fitted target encoder and prepared feature cache.
    loaders : dict of torch.utils.data.DataLoader
        Train, validation and test loaders keyed by ``train``, ``val``, and ``test``.
        EEG batches have shape (windows, channels, 480) at 120 Hz; the targets
        are four-class one-hot cue codes. Each participant occurs in a single split.
    """
    settings = read_settings(config)
    cohort = settings["reference_cohort"]
    experiment = build_experiment(
        study_path, cache_dir, threads, recipe=settings["neuralbench_recipe"]
    )
    events = experiment.data.study.run()
    cues = events.loc[events.type == experiment.data.trigger_event_type]
    if (
        cues.subject.nunique() != cohort["participants"]
        or events.timeline.nunique() != cohort["recordings"]
    ):
        raise ValueError(
            f"Expected {cohort['participants']} participants and {cohort['recordings']} timelines"
        )
    if (
        cues[["subject", "split", "code"]].isna().any().any()
        or set(cues.code) != {1, 2, 3, 4}
        or set(cues.split) != {"train", "val", "test"}
        or (cues.groupby("subject")["split"].nunique() != 1).any()
    ):
        raise ValueError("Expected four stimulus codes and one split per participant")
    return experiment, experiment.data.prepare(events=events)


def event_ids(dataset):
    """Identify windows by native trigger index and exact segment bounds.

    Parameters
    ----------
    dataset : neuralset.SegmentDataset or neuralset.dataloader.Batch
        Ordered segments with their original trigger indices and recording timelines.

    Returns
    -------
    list of str
        One key per segment, combining timeline, event index, window onset and
        duration. Onset and duration use exact hexadecimal seconds.
    """
    return [
        f"{timeline}:{index}:{float(segment.start).hex()}:{float(segment.duration).hex()}"
        for timeline, index, segment in zip(
            dataset.triggers.timeline,
            dataset.triggers.index,
            dataset.segments,
            strict=True,
        )
    ]


def trial_rows(dataset, split):
    """Return the cue metadata used to align saved predictions with trials.

    Parameters
    ----------
    dataset : neuralset.SegmentDataset
        Segmented cues from one native split.
    split : str
        Dataset partition (``train``, ``val`` or ``test``).

    Returns
    -------
    list of dict
        One row per segment in dataset order. Window bounds are in seconds;
        cue codes are the four integer values supplied by Stieger.
    """
    triggers = dataset.triggers
    return [
        {
            "event_id": key,
            "subject": str(subject),
            "timeline": str(timeline),
            "code": int(code),
            "window_start": float(segment.start),
            "window_duration": float(segment.duration),
            "split": split,
        }
        for key, subject, timeline, code, segment in zip(
            event_ids(dataset),
            triggers.subject,
            triggers.timeline,
            triggers.code,
            dataset.segments,
            strict=True,
        )
    ]


manifest_rows = trial_rows  # Older scripts import this function by name.


def prepare(study_path, cache_dir, output_dir, threads=1, config=DEFAULT_CONFIG):
    """Prepare EEG features and export the metadata for subsequent trial-level comparisons.

    Parameters
    ----------
    study_path, cache_dir : str or Path
        Native Stieger study and writable cache directories.
    output_dir : str or Path
        Destination for ``train_trials.csv``, ``val_trials.csv`` and
        ``test_trials.csv``. Each file lists the cue-aligned windows in dataset order.
        For the catalog layout ``<run>/trial_tables``, preparation shares the run's
        writer lock. Repeating setup verifies existing tables and fills missing splits.
    threads : int
        Number of MNE preprocessing threads.
    config : str or Path
        JSON file selecting the NeuralBench recipe and reference cohort.

    Returns
    -------
    dict of str to int
        Number of eligible four-second windows in each participant split.
    """
    output = Path(output_dir)
    run = output.parent if output.name in ("trial_tables", "manifests") else output
    with run_writer(run):
        output = renamed_path(output, "trial_tables", "manifests")
        if (output.exists() or output.is_symlink()) and not output.is_dir():
            raise NotADirectoryError(output)
        # Continue an older run using the filenames its readers expect.
        old_filenames = output.name == "manifests" or any(
            (output / f"{split}_manifest.csv").exists()
            for split in ("train", "val", "test")
        )
        suffix = "manifest.csv" if old_filenames else "trials.csv"
        _, loaders = load_data(study_path, cache_dir, threads, config)
        with TemporaryDirectory(dir=output if output.is_dir() else run) as temporary:
            staged = Path(temporary) / "trial_tables"
            staged.mkdir()
            counts = _write_trial_tables(staged, loaders, suffix)
            if not output.exists():
                staged.rename(output)
                return counts

            # Keep existing callers' other files and already verified trial tables intact.
            # An interrupted merge leaves only complete split files for the next replay.
            missing = []
            for split in counts:
                source = staged / f"{split}_{suffix}"
                candidates = [
                    output / f"{split}_trials.csv",
                    output / f"{split}_manifest.csv",
                ]
                present = [
                    path for path in candidates if path.exists() or path.is_symlink()
                ]
                for target in present:
                    if not target.is_file() or not same_contents(
                        source, target, shallow=False
                    ):
                        raise FileExistsError(
                            f"Existing trial table differs: {target}. Choose a new output_dir."
                        )
                if not present:
                    missing.append((source, output / source.name))
            for source, target in missing:
                source.rename(target)
            return counts


def _write_trial_tables(directory, loaders, suffix):
    counts = {}
    for split in ("train", "val", "test"):
        rows = trial_rows(loaders[split].dataset, split)
        with (directory / f"{split}_{suffix}").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        counts[split] = len(rows)
    return counts
