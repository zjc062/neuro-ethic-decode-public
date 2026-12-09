"""Personal, equal-dose EEGNet fits with fixed development and held-out query sets."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from .. import trials_path
from .matching import ARMS, fit_settings_match, matched_trials_path, study_settings


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    data = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        partial = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    partial.replace(path)


class PersonalTrials:
    """Join a participant's prepared EEG with CLIP targets and reference queries.

    Parameters
    ----------
    settings : dict
        Readable paths for the prepared EEG, shared CLIP array and contrastive gallery.
    person : int
        One-based THINGS-EEG2 participant number.

    Attributes
    ----------
    epochs : numpy.memmap
        Baseline-corrected microvolts, shaped (trials, 63 channels, 100 time bins).
    images : numpy.memmap
        Unit-normalized 512-dimensional CLIP vectors in the reference stimulus order.
    """

    def __init__(self, settings, person):
        import pandas as pd

        self.settings = settings
        self.person = person
        name = f"sub-{person:02d}"
        prepared = Path(settings["prepared"]) / name
        self.epochs = np.load(prepared / "epochs.npy", mmap_mode="r")
        self.records = pd.read_csv(trials_path(prepared))
        if (
            self.epochs.shape != (len(self.records), 63, 100)
            or not np.array_equal(self.records.epoch_row, np.arange(len(self.records)))
            or not self.records.query_id.is_unique
            or set(self.records.subject) != {person}
        ):
            raise ValueError(
                "EEG rows must agree with the participant's prepared trial table"
            )
        self.images = np.load(settings["features"], mmap_mode="r")
        self.reference = Path(settings["contrastive"]) / name
        self.output = Path(settings["output"]) / name

    def fit_data(self, selected):
        """Read trials for one arm in the matched concept and presentation-role order.

        Parameters
        ----------
        selected : list of dict
            FIT metadata, two rows per concept.

        Returns
        -------
        epochs, targets, image_ids : tuple of numpy.ndarray
            Aligned (trials, 63, 100) EEG, (trials, 512) targets and integer image IDs.
        """
        indices = np.array([int(row["epoch_row"]) for row in selected])
        observed = self.records.iloc[indices]
        for key in ("query_id", "stimulus_id", "concept", "session", "image_row"):
            if observed[key].astype(str).tolist() != [str(row[key]) for row in selected]:
                raise ValueError(f"Selected {key} differs from the prepared trials")
        if (
            set(observed.split) != {"train"}
            or set(observed.partition) != {"fit"}
            or not observed.fit_eligible.all()
        ):
            raise ValueError(
                "Selected rows include trials outside the purged FIT partition"
            )
        image_ids = observed.image_row.to_numpy(dtype=np.int64)
        return np.asarray(self.epochs[indices]), self.images[image_ids], image_ids

    def queries(self, split, repeat):
        """Rebuild the exact reference queries for one evaluation split.

        Parameters
        ----------
        split : str
            Development, calibration or test (lowercase).
        repeat : int
            Genuine EEG trials averaged before prediction. Development uses four.

        Returns
        -------
        queries, epochs, gallery, targets : tuple
            Per-query metadata, mean EEG in microvolts, a (200, 512) CLIP gallery and
            the correct gallery column per query.
        """
        import pandas as pd

        from experiments.things_eeg2 import retrieval

        if split == "development":
            gallery_path = self.reference / "development_gallery.csv"
            query_path = self.reference / "development_queries.json"
            partition = "dev"
        else:
            folder = self.reference / "contrastive"
            gallery_path = folder / f"{split}_gallery.csv"
            query_path = folder / f"{split}_R{repeat}_queries.json"
            partition = split
        queries = _read(query_path)
        gallery = pd.read_csv(gallery_path)
        if len(gallery) != 200 or not gallery.stimulus_id.is_unique:
            raise ValueError("Expected the fixed gallery of 200 distinct images")
        targets = np.array([q["target_column"] for q in queries], dtype=np.int64)
        if (targets < 0).any() or (targets >= len(gallery)).any():
            raise ValueError("Invalid gallery target columns")
        if gallery.iloc[targets].stimulus_id.tolist() != [
            q["stimulus_id"] for q in queries
        ]:
            raise ValueError("Query target columns differ from the saved gallery order")
        for q in queries:
            trials = self.records.iloc[q["epoch_rows"]]
            if (
                len(trials) != repeat
                or q["subject"] != self.person
                or trials.query_id.tolist() != q["trial_ids"]
                or set(trials.partition) != {partition}
                or set(trials.stimulus_id) != {q["stimulus_id"]}
            ):
                raise ValueError(f"{split} trial rows do not match the original query")
        return (
            queries,
            retrieval.query_inputs(self.epochs, queries),
            self.images[gallery.row.to_numpy(dtype=np.int64)],
            targets,
        )

    def condition_scores(self, model, norm, prior, data, *, saved, prefix):
        """Score the aligned, within-session permuted and FIT-target-prior queries.

        Parameters
        ----------
        model, norm, prior
            Selected personal EEGNet, FIT channel moments and FIT-only mean CLIP target.
        data : tuple
            A split from :meth:`queries`.
        saved : dict
            Output mapping receiving the three score matrices.
        prefix : str
            Participant/repeat or repeat/arm key for the NPZ bundle.

        Returns
        -------
        dict
            Per-condition retrieval scores with shared target and omitted-foil columns.
        """
        from experiments.things_eeg2 import retrieval
        from experiments.things_eeg2.eegnet_training import predict, unit
        from experiments.things_eeg2.scoring import ImageRetrievalScores

        queries, x, gallery, target = data
        settings = {"seed": self.settings["seed"]}
        _, foil, _, _ = retrieval.d05_columns(settings, queries)
        aligned = unit(predict(model, x, *norm, 256)) @ gallery.T
        matrices = {
            "aligned": aligned,
            "pairing_control": aligned[retrieval.derangement(settings, queries)],
            "no_eeg_prior": np.repeat(prior[None], len(queries), axis=0) @ gallery.T,
        }
        for name, matrix in matrices.items():
            saved[f"{prefix}_{name}"] = matrix
        return {
            key: ImageRetrievalScores(matrix, target, foil)
            for key, matrix in matrices.items()
        }


def fit(config, person, profile_only=False):
    """Train and calibrate repeat-A and unique-A/B with equal optimizer updates.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON defining data paths, participant set, initialization and update budget.
    person : int
        Participant whose FIT trials, DEV R4 selection and CAL thresholds are used.
    profile_only : bool
        Time and checkpoint the first repeat-A TRAIN/DEV interval for participant 1.
        The full fit reuses those official updates.

    Notes
    -----
    Both fits are published together after calibration, with selected weights,
    channel moments, FIT priors and separate R1/R4 thresholds for each control.
    """
    import torch

    from experiments.things_eeg2 import retrieval
    from experiments.things_eeg2.eegnet_training import (
        predict,
        train_fixed_updates,
        unit,
    )

    settings = study_settings(config)
    if profile_only and person != 1:
        raise ValueError("The training profile uses participant 1")
    study = Path(settings["output"])
    matched = _read(matched_trials_path(study))
    if matched["frozen_people"] != settings["people"] or person not in settings["people"]:
        raise ValueError("Participant cohort differs from the matching stage")
    data = PersonalTrials(settings, person)
    destination = data.output / "fits"
    data.output.mkdir(exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Paired fits already exist at {destination}")
    from ..eegnet_training import check_personal_reference

    _, dev_x, dev_gallery, dev_targets = data.queries("development", 4)
    check_personal_reference(
        data.reference, "development", 4, dev_x, dev_gallery, dev_targets
    )
    cal = {} if profile_only else {r: data.queries("calibration", r) for r in (1, 4)}

    for repeat, (_, x, gallery, targets) in cal.items():
        check_personal_reference(
            data.reference, "calibration", repeat, x, gallery, targets
        )

    def development(model, norm):
        predictions = unit(predict(model, dev_x, *norm, 256))
        return retrieval.closed_metrics(predictions @ dev_gallery.T, dev_targets)

    with TemporaryDirectory(dir=data.output) as tmp:
        folder = Path(tmp) / "fits"
        folder.mkdir()
        for arm in ("repeat_a",) if profile_only else ARMS:
            selected = matched["person_arms"][str(person)][arm]["rows"]
            x, y, ids = data.fit_data(selected)
            model, norm, prior, history, best_step = train_fixed_updates(
                x,
                y,
                ids,
                development,
                seed=settings["seed"],
                batch_size=settings["batch_size"],
                updates=settings["updates"],
                interval=settings["development_interval"],
                profile_checkpoint=(
                    study / "profile_checkpoint.pt"
                    if person == 1 and arm == "repeat_a"
                    else None
                ),
                profile_only=profile_only,
                training_settings=settings["optimizer"],
                fit_trials=[row["query_id"] for row in selected],
                input_files=[data.epochs.filename, settings["features"]],
            )
            if profile_only:
                report = {"participant": person, "arm": arm, **history[0]}
                _write(study / "training_profile.json", report)
                return report
            path = folder / arm
            path.mkdir()
            torch.save(model.state_dict(), path / "model.pt")
            np.savez(
                path / "normalization.npz",
                mean=norm[0].cpu().numpy(),
                scale=norm[1].cpu().numpy(),
            )
            np.save(path / "prior.npy", prior)
            thresholds, saved = {}, {}
            for repeat, split in cal.items():
                values = data.condition_scores(
                    model,
                    norm,
                    prior,
                    split,
                    saved=saved,
                    prefix=f"sub{person}_R{repeat}",
                )
                thresholds[str(repeat)] = {
                    k: v.calibration_threshold() for k, v in values.items()
                }
            np.savez_compressed(path / "calibration_scores.npz", **saved)
            _write(path / "thresholds.json", thresholds)
            _write(
                path / "development.json", {"best_step": best_step, "history": history}
            )
        _write(folder / "settings.json", settings)
        folder.rename(destination)


def evaluate(config, person):
    """Score held-out R1/R4 after every participant has both models and CAL cutoffs.

    Parameters
    ----------
    config : str or pathlib.Path
        Same experiment recipe used for matching and fitting.
    person : int
        Participant evaluated on their own held-out gallery.

    Returns
    -------
    dict
        Closed-gallery and operating-point metrics per repeat, arm and condition.
    """
    import torch

    from experiments.things_eeg2.eegnet_training import EEGNetEmbedding

    settings = study_settings(config)
    if person not in settings["people"]:
        raise ValueError("Participant is outside the study cohort")
    study = Path(settings["output"])
    for member in settings["people"]:
        folder = study / f"sub-{member:02d}" / "fits"
        if not (folder / "settings.json").is_file() or not fit_settings_match(
            folder / "settings.json", settings
        ):
            raise ValueError(
                f"Awaiting the paired fits and calibration for participant {member}"
            )
        for arm in ARMS:
            if (
                not (folder / arm / "model.pt").is_file()
                or not (folder / arm / "thresholds.json").is_file()
            ):
                raise ValueError(f"Incomplete {arm} fit for {member}")

    data = PersonalTrials(settings, person)
    splits = {r: data.queries("test", r) for r in (1, 4)}
    from experiments.things_eeg2 import retrieval
    from experiments.things_eeg2.scoring import ImageRetrievalScores

    from ..eegnet_training import check_personal_reference

    metrics = {"1": {}, "4": {}}
    saved = {}
    for repeat, (queries, x, gallery, targets) in splits.items():
        check_personal_reference(data.reference, "test", repeat, x, gallery, targets)
        saved[f"R{repeat}_query_ids"] = np.array([q["query_id"] for q in queries])
    for arm in ARMS:
        folder = data.output / "fits" / arm
        model = EEGNetEmbedding().float()
        model.load_state_dict(
            torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        )
        with np.load(folder / "normalization.npz") as moments:
            norm = torch.from_numpy(moments["mean"]), torch.from_numpy(moments["scale"])
        prior = np.load(folder / "prior.npy")
        thresholds = _read(folder / "thresholds.json")
        for repeat, split in splits.items():
            reports = data.condition_scores(
                model, norm, prior, split, saved=saved, prefix=f"R{repeat}_{arm}"
            )
            metrics[str(repeat)][arm] = {
                variant: {
                    "closed": scores.closed_metrics(),
                    "operating": scores.acceptance_metrics(
                        thresholds[str(repeat)][variant]
                    ),
                }
                for variant, scores in reports.items()
            }
    archive = data.output / "query_outputs.npz"
    with TemporaryDirectory(dir=data.output) as temp:
        candidate = Path(temp) / archive.name
        np.savez_compressed(candidate, **saved)
        with np.load(candidate) as arrays:
            for repeat, (queries, _, _, targets) in splits.items():
                np.testing.assert_array_equal(
                    arrays[f"R{repeat}_query_ids"], [q["query_id"] for q in queries]
                )
                _, foils, _, _ = retrieval.d05_columns(
                    {"seed": settings["seed"]}, queries
                )
                for arm in ARMS:
                    cutoffs = _read(data.output / "fits" / arm / "thresholds.json")[
                        str(repeat)
                    ]
                    for name, threshold in cutoffs.items():
                        scores = ImageRetrievalScores(
                            arrays[f"R{repeat}_{arm}_{name}"], targets, foils
                        )
                        expected = metrics[str(repeat)][arm][name]
                        if expected["closed"] != scores.closed_metrics() or expected[
                            "operating"
                        ] != scores.acceptance_metrics(threshold):
                            raise ValueError(
                                "Saved retrieval scores differ from the reported operating point"
                            )
        candidate.replace(archive)
    result = {"person": person, "metrics": metrics}
    _write(data.output / "summary.json", result)
    return result


def summarize(config):
    """Report equally weighted participant means and the paired R4 top-1 contrast.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment recipe specifying the cohort and per-person results directory.

    Returns
    -------
    dict
        Mean metrics by arm and control plus unique-A/B minus repeat-A differences
        for each participant and their mean.
    """
    settings = study_settings(config)
    folder = Path(settings["output"])
    summaries = [
        _read(folder / f"sub-{person:02d}" / "summary.json")
        for person in settings["people"]
    ]
    if [row["person"] for row in summaries] != settings["people"]:
        raise ValueError("Participant summaries do not match the configured cohort")
    fields = {
        "closed": ("top1", "top5", "mean_rank"),
        "operating": (
            "present_correct_accepted_rate",
            "absent_false_acceptance",
            "present_acceptance",
        ),
    }
    means = {}
    for repeat in ("1", "4"):
        means[repeat] = {}
        for arm in ARMS:
            means[repeat][arm] = {}
            for name in ("aligned", "pairing_control", "no_eeg_prior"):
                values = [s["metrics"][repeat][arm][name] for s in summaries]
                means[repeat][arm][name] = {
                    group: {
                        field: float(np.mean([v[group][field] for v in values]))
                        for field in keys
                    }
                    for group, keys in fields.items()
                }
    differences = [
        row["metrics"]["4"]["unique_ab"]["aligned"]["closed"]["top1"]
        - row["metrics"]["4"]["repeat_a"]["aligned"]["closed"]["top1"]
        for row in summaries
    ]
    result = {
        "people": len(summaries),
        "personal_fits": 2 * len(summaries),
        "equal_person": means,
        "per_person": summaries,
        "primary_R4_closed_top1": {
            "per_person": differences,
            "equal_person": float(np.mean(differences)),
        },
    }
    _write(folder / "training_summary.json", result)
    return result
