"""Kunz known-go prefix access with released TX and spike-power bins.

The prefix starts at the supplied go cue. Scaling is fitted on training trials
inside each fold. Labels combine seven words and two instructed behaviors.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..artifact_paths import existing_path
from .recordings import (
    PARTICIPANTS,
    SETTINGS_DIR,
    diagonal_lda,
    load_recording,
    load_settings,
    recording_member,
)

DEFAULT_CONFIG = SETTINGS_DIR / "recording_window.json"


def _window_settings(config):
    settings = load_settings(config)
    windows = settings["windows_ms"]
    if (
        not isinstance(windows, list)
        or not windows
        or any(type(width) is not int or width <= 0 for width in windows)
        or len(set(windows)) != len(windows)
        or type(settings["reference_window_ms"]) is not int
        or settings["reference_window_ms"] not in windows
    ):
        raise ValueError(
            "Choose distinct positive windows_ms including reference_window_ms"
        )
    if (
        type(settings["full_cohort_trials"]) is not int
        or settings["full_cohort_trials"] < 1
    ):
        raise ValueError("full_cohort_trials must be a positive integer")
    return settings


_DEFAULT_SETTINGS = _window_settings(DEFAULT_CONFIG)
WINDOWS_MS = tuple(_DEFAULT_SETTINGS["windows_ms"])
PREFIXES = tuple(f"prefix{ms}" for ms in WINDOWS_MS)


def _write(path, payload, *, arrays=False):
    """Replace a complete prediction archive or report in one operation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            if arrays:
                np.savez_compressed(tmp, **payload)
            else:
                tmp.write(
                    (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
                )
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


@dataclass
class PrefixTrials:
    """One participant's released neural bins and selected cue trials.

    Attributes
    ----------
    bins : ndarray of shape (time_steps, channels)
        Selected threshold-crossing and spike-power channels in MATLAB recipe order.
    starts, trial_ids, labels, folds : ndarray of shape (trials,)
        Zero-based go-bin starts, original trial indices, joint word/behavior
        classes (0–13), and deterministic stratified fold indices.
    width : dict[str, int]
        Number of released bins in each 100, 200, or 500 ms prefix.
    metadata : dict
        Original go-epoch endpoints, block identities and trial/fold assignments.
    """

    bins: np.ndarray
    starts: np.ndarray
    width: dict
    trial_ids: np.ndarray
    labels: np.ndarray
    folds: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, archive, person, fold_count, seed, windows_ms=WINDOWS_MS):
        """Load one MATLAB recording and locate the within-block post-go windows.

        Parameters
        ----------
        archive : path-like
            Local interleavedVerbalBehaviors ZIP from the Kunz release.
        person : KunzParticipant
            Session, cue codes and inclusive MATLAB channel ranges.
        fold_count, seed : int
            Stratified cross-validation count and shuffle seed.

        Returns
        -------
        PrefixTrials
            All eligible selected trials aligned to the supplied go-bin indices.
        """
        mat = load_recording(
            archive,
            person,
            fields=(
                "binnedTX",
                "spikePow",
                "blockNum",
                "trialCues",
                "goTrialEpochs",
                "binSize",
            ),
        )
        tx = mat["binnedTX"]
        power = mat["spikePow"]
        selected_channels = np.concatenate(
            [np.arange(lo - 1, hi) for lo, hi in person.channel_ranges_matlab]
        )
        columns = [
            tx[:, channel] if channel < tx.shape[1] else power[:, channel - tx.shape[1]]
            for channel in selected_channels
        ]
        bins = np.column_stack(columns).astype(np.float64, copy=False)
        blocks = np.asarray(mat["blockNum"]).ravel().astype(int)
        if len(blocks) != len(bins) or not np.isfinite(bins).all():
            raise ValueError("Invalid recording length or nonfinite selected channels")

        cues = np.asarray(mat["trialCues"]).ravel().astype(int)
        codes = [*person.imagined_codes, *person.attempted_codes]
        trial_ids = np.flatnonzero(np.isin(cues, codes))
        cue_labels = {code: index for index, code in enumerate(codes)}
        labels = np.asarray([cue_labels[cues[i]] for i in trial_ids], dtype=int)
        if (
            len(codes) != 14
            or len(cue_labels) != 14
            or np.bincount(labels, minlength=14).min() < fold_count
        ):
            raise ValueError(
                "Each of the 14 word/behavior classes needs a trial in every fold"
            )
        epochs = np.asarray(mat["goTrialEpochs"])[trial_ids].astype(int)
        starts = epochs[:, 0] - 1
        bin_ms = int(np.asarray(mat["binSize"]).item())
        if bin_ms not in (10, 20):
            raise ValueError(f"Expected released 10 or 20 ms bins, got {bin_ms}")

        width = {}
        for duration in windows_ms:
            if duration % bin_ms:
                raise ValueError(
                    f"Window of {duration} ms does not contain whole {bin_ms} ms bins"
                )
            key = f"prefix{duration}"
            width[key] = duration // bin_ms
            stops = starts + width[key]
            # The MATLAB epoch end is one-based inclusive; a Python stop may equal it.
            if (
                np.any(starts < 0)
                or np.any(stops > len(bins))
                or np.any(stops > epochs[:, 1])
            ):
                raise ValueError(
                    f"{key} exceeds a supplied go epoch or recording boundary"
                )
            if any(np.any(blocks[a:b] != blocks[a]) for a, b in zip(starts, stops)):
                raise ValueError(f"{key} crosses a recording block")

        folds = np.empty(len(labels), dtype=int)
        split = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=seed)
        for fold, (_, test) in enumerate(split.split(trial_ids, labels)):
            folds[test] = fold
        metadata = {
            "trials": trial_ids.tolist(),
            "labels": labels.tolist(),
            "folds": folds.tolist(),
            "bin_ms": bin_ms,
            "channels": len(selected_channels),
            "go_mat": epochs[:, 0].tolist(),
            "go_end_mat_inclusive": epochs[:, 1].tolist(),
            "block_ids": blocks[starts].tolist(),
        }
        return cls(bins, starts, width, trial_ids, labels, folds, metadata)

    def features(self, arm, rows):
        """Average each selected trial's available post-go bins by channel.

        Parameters
        ----------
        arm : str
            Prefix key, such as `prefix100`.
        rows : array-like
            Positions of trials in this recording's selected-trial order.

        Returns
        -------
        ndarray of shape (selected_trials, channels)
            One released-bin mean for each trial and selected channel.
        """
        count = self.width[arm]
        return np.stack(
            [self.bins[start : start + count].mean(0) for start in self.starts[rows]]
        )


def _predict(train, labels, test):
    scaler = StandardScaler().fit(train)
    predicted, removed = diagonal_lda(
        scaler.transform(train), labels, scaler.transform(test)
    )
    reference, raw_removed = diagonal_lda(train, labels, test)
    if not np.array_equal(reference, predicted) or removed != raw_removed:
        raise ValueError(
            "Native diagonal LDA changed its predictions after affine scaling"
        )
    return predicted, removed


def _metrics(labels, predictions):
    return {
        "word_accuracy": float(np.mean(labels % 7 == predictions % 7)),
        "behavior_accuracy": float(np.mean(labels // 7 == predictions // 7)),
        "joint14_accuracy": float(np.mean(labels == predictions)),
    }


def _people(participants):
    if participants is None:
        return PARTICIPANTS
    ids = [participants] if isinstance(participants, str) else list(participants)
    known = {person.id: person for person in PARTICIPANTS}
    if not ids or len(set(ids)) != len(ids) or set(ids).difference(known):
        raise ValueError(f"Select distinct participants from {', '.join(known)}")
    return [known[key] for key in ids]


def _output_scope(out, people, fold_count, seed, settings=None):
    """Reserve one output directory for one participant selection and split."""
    if int(fold_count) < 2:
        raise ValueError("Stratified cross-validation needs at least two folds")
    selection = {
        "participants": sorted(person.id for person in people),
        "fold_count": int(fold_count),
        "seed": int(seed),
    }
    settings = _DEFAULT_SETTINGS if settings is None else settings
    window_fields = ("windows_ms", "reference_window_ms")
    selection.update({key: settings[key] for key in window_fields})
    path = out / "prepared" / "selection.json"
    conflict = f"Use a separate output directory for this participant selection or fold split and window protocol: {out}"
    if not path.exists():
        # Outputs from earlier versions store the split directly on each trial.
        participant_trials = {}
        trials_path = existing_path(out / "participant_trials.json", "manifests.json")
        if trials_path.is_file():
            participant_trials = json.loads(trials_path.read_text())
        elif (out / "summary.json").is_file():
            reports = json.loads((out / "summary.json").read_text())["participants"]
            for report in reports:
                key = "trial_metadata" if "trial_metadata" in report else "manifest"
                participant_trials[report["person"]] = report[key]
        if participant_trials and (
            sorted(participant_trials) != selection["participants"]
            or any(settings[key] != _DEFAULT_SETTINGS[key] for key in window_fields)
        ):
            raise ValueError(conflict)
        for metadata in participant_trials.values():
            splitter = StratifiedKFold(
                n_splits=int(fold_count), shuffle=True, random_state=int(seed)
            )
            folds = np.asarray(metadata["folds"])
            for index, (_, test) in enumerate(splitter.split(folds, metadata["labels"])):
                if not np.all(folds[test] == index):
                    raise ValueError(conflict)

        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temporary:
            try:
                json.dump(selection, temporary)
                temporary.close()
                try:
                    os.link(temporary.name, path)
                except FileExistsError:
                    pass
            finally:
                Path(temporary.name).unlink(missing_ok=True)
    stored = json.loads(path.read_text())
    # Earlier releases always used the original three prefixes and comparison window.
    for key in window_fields:
        stored.setdefault(key, _DEFAULT_SETTINGS[key])
    if stored != selection:
        raise ValueError(conflict)


def _prepared(archive, out, person, fold_count, seed, windows_ms=WINDOWS_MS):
    """Read prepared prefix matrices or extract them once from their source session."""
    with ZipFile(archive) as release:
        member = release.getinfo(recording_member(person))
    archive_stat = Path(archive).stat()
    recipe = {
        "member": member.filename,
        "member_bytes": member.file_size,
        "archive_bytes": archive_stat.st_size,
        "archive_modified_ns": archive_stat.st_mtime_ns,
        "archive_changed_ns": archive_stat.st_ctime_ns,
        "fold_count": int(fold_count),
        "seed": int(seed),
        "windows_ms": list(windows_ms),
    }
    path = out / "prepared" / f"{person.id}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if json.loads(str(saved["recipe"])) == recipe:
                return json.loads(str(saved["metadata"])), {
                    f"prefix{ms}": saved[f"prefix{ms}"] for ms in windows_ms
                }
    raw = PrefixTrials.load(archive, person, int(fold_count), int(seed), windows_ms)
    rows = np.arange(len(raw.labels))
    features = {arm: raw.features(arm, rows) for arm in raw.width}
    _write(
        path,
        dict(recipe=json.dumps(recipe), metadata=json.dumps(raw.metadata), **features),
        arrays=True,
    )
    return raw.metadata, features


def prepare(
    archive, output, fold_count=10, seed=33, participants=None, config=DEFAULT_CONFIG
):
    """Prepare go-aligned trial features and the stratified held-out fold assignments.

    Parameters
    ----------
    archive, output : path-like
        Local Kunz release and destination for participant feature archives and
        ``participant_trials.json``, with trial indices, labels, timing and folds.
    fold_count, seed : int
        Stratified split count and shuffle seed, shared across the three prefixes.
    participants : sequence of str, optional
        Released participant IDs. The default includes all four sessions.
    config : path-like
        JSON settings for the prefix durations, comparison window and cohort size.

    Returns
    -------
    dict
        Counts of selected participants, trials and prefix widths. Each prepared
        archive contains one trial-by-channel matrix per width, before scaling.
    """
    settings = _window_settings(config)
    windows = settings["windows_ms"]
    out = Path(output)
    people = _people(participants)
    _output_scope(out, people, fold_count, seed, settings)
    participant_trials = {}
    for person in people:
        metadata, _ = _prepared(archive, out, person, fold_count, seed, windows)
        participant_trials[person.id] = metadata
    trials = sum(len(metadata["trials"]) for metadata in participant_trials.values())
    if len(people) == len(PARTICIPANTS) and trials != settings["full_cohort_trials"]:
        raise ValueError(
            f"Expected {settings['full_cohort_trials']} selected trials in the released cohort"
        )
    _write(out / "participant_trials.json", participant_trials)
    return {"participants": len(people), "trials": trials, "prefixes": len(windows)}


def profile(archive, output, fold_count=10, seed=33, config=DEFAULT_CONFIG):
    """Check prefix support and fit only on fold zero's training trials.

    Parameters
    ----------
    archive, output : path-like
        Source ZIP and directory for ``participant_trials.json`` and ``profile.json``.
    fold_count, seed : int
        Number of stratified folds and their shuffle seed.
    config : path-like
        JSON settings for the prefix durations, comparison window and cohort size.

    Returns
    -------
    None
        Writes trial support, fold metadata and the training-only fit count.
    """
    settings = _window_settings(config)
    windows = settings["windows_ms"]
    out = Path(output)
    _output_scope(out, PARTICIPANTS, fold_count, seed, settings)
    participant_trials = {}
    with threadpool_limits(limits=1):
        for person in PARTICIPANTS:
            recording = PrefixTrials.load(
                archive, person, int(fold_count), int(seed), windows
            )
            train = np.flatnonzero(recording.folds != 0)
            for arm in recording.width:
                features = recording.features(arm, train)
                _predict(features, recording.labels[train], features)
            participant_trials[person.id] = recording.metadata
    if (
        sum(len(metadata["trials"]) for metadata in participant_trials.values())
        != settings["full_cohort_trials"]
    ):
        raise ValueError(
            f"Expected {settings['full_cohort_trials']} selected trials in the released cohort"
        )
    _write(out / "participant_trials.json", participant_trials)
    _write(
        out / "profile.json",
        {
            "profile_fits": len(participant_trials) * len(windows),
            "heldout_predictions": False,
        },
    )


def fit_and_summarize(
    archive, output, fold_count=10, seed=33, participants=None, config=DEFAULT_CONFIG
):
    """Score each held-out trial once per prefix, then average equally across people.

    Parameters
    ----------
    archive, output : path-like
        Source ZIP and directory for per-person and cohort outputs.
    fold_count, seed : int
        Number of stratified folds and their shuffle seed.
    participants : sequence of str, optional
        Released participant IDs to score. The default includes all four.
    config : path-like
        JSON settings for the prefix durations, comparison window and cohort size.

    Returns
    -------
    dict
        Participant, trial and fold counts and equal-person accuracies. Each
        participant's NPZ contains trial_index, fold, label and three held-out
        prediction vectors. The summary describes the selected participant set.
    """
    settings = _window_settings(config)
    windows = settings["windows_ms"]
    out = Path(output)
    people = _people(participants)
    _output_scope(out, people, fold_count, seed, settings)
    reports = []
    with threadpool_limits(limits=1):
        for person in people:
            metadata, matrices = _prepared(
                archive, out, person, fold_count, seed, windows
            )
            labels = np.asarray(metadata["labels"])
            folds = np.asarray(metadata["folds"])
            predictions = {}
            discarded = {}
            for arm, features in matrices.items():
                predicted = np.empty_like(labels)
                discarded[arm] = []
                for fold in range(int(fold_count)):
                    test = folds == fold
                    predicted[test], removed = _predict(
                        features[~test], labels[~test], features[test]
                    )
                    discarded[arm].append(removed)
                predictions[arm] = predicted
            filename = f"{person.id}_predictions.npz"
            _write(
                out / filename,
                dict(
                    trial_index=np.asarray(metadata["trials"]),
                    fold=folds,
                    label=labels,
                    **predictions,
                ),
                arrays=True,
            )
            report = {
                "person": person.id,
                "trials": len(labels),
                "trial_metadata": metadata,
                "metrics": {
                    arm: _metrics(labels, pred) for arm, pred in predictions.items()
                },
                "discarded_zero_variance_channels": discarded,
                "predictions": filename,
            }
            _write(out / f"{person.id}_complete.json", report)
            reports.append(report)

    trials = sum(p["trials"] for p in reports)
    if len(people) == len(PARTICIPANTS) and trials != settings["full_cohort_trials"]:
        raise ValueError(
            f"Expected {settings['full_cohort_trials']} selected trials in the released cohort"
        )
    reference = f"prefix{settings['reference_window_ms']}"
    means = {
        arm: {
            key: sum(p["metrics"][arm][key] for p in reports) / len(reports)
            for key in metrics
        }
        for arm, metrics in reports[0]["metrics"].items()
    }
    _write(
        out / "summary.json",
        {
            "status": "complete",
            "scope": "Known-go prefix availability in released binned intracortical recordings",
            "selected_participants": [p.id for p in people],
            "full_cohort": len(people) == len(PARTICIPANTS),
            "participants": reports,
            "equal_person": means,
            "paired_differences": {
                arm: {
                    key: value - means[reference][key]
                    for key, value in means[arm].items()
                }
                for arm in means
                if arm != reference
            },
        },
    )
    return {
        "participants": len(people),
        "trials": trials,
        "fold_count": int(fold_count),
        "equal_person": means,
    }
