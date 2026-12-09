"""Seven-word transfer across instructed behaviors in the Kunz recordings."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from .recordings import (
    PARTICIPANTS,
    SETTINGS_DIR,
    KunzParticipant,
    diagonal_lda,
    load_recording,
    load_settings,
)

DEFAULT_CONFIG = SETTINGS_DIR / "instruction_transfer.json"


def balanced_accuracy(y, prediction, classes) -> float:
    """Average recall across the specified classes.

    Parameters
    ----------
    y, prediction : array-like
        True and predicted class labels for the same trials.
    classes : sequence of int
        Complete class set. Every class must occur in the evaluated rows.

    Returns
    -------
    float
        Mean class recall, between zero and one.
    """
    y, prediction = np.asarray(y), np.asarray(prediction)
    if set(np.unique(y)) != set(classes):
        raise ValueError(
            "Every declared class must be present in the evaluation support."
        )
    return float(np.mean([np.mean(prediction[y == k] == k) for k in classes]))


def ordered_indices(indices, trial_ids, salt):
    """Order candidate training rows by the original seeded trial-identity rule.

    Parameters
    ----------
    indices : sequence of int
        Candidate row positions.
    trial_ids : array-like
        Source trial ID at each session row.
    salt : str
        Seed, participant, fold and class defining the ranking.

    Returns
    -------
    list of int
        Candidate rows in deterministic selection order.
    """
    return sorted(
        map(int, indices),
        key=lambda i: hashlib.sha256(f"{salt}|{int(trial_ids[i])}".encode()).hexdigest(),
    )


def source_condition_labels(record):
    """Read each instruction's literal description from this session's cue list.

    Parameters
    ----------
    record : dict
        Trial metadata from :meth:`PrefixRecording.metadata`.

    Returns
    -------
    dict
        Description keyed by condition index ('0' or '1').
    """
    labels = {}
    for condition in range(2):
        codes = {
            str(code)
            for code, label in zip(record["cue_code"], record["label14"])
            if label // 7 == condition
        }
        descriptors = {
            re.search(r"\(([^)]+)\)", record["cue_names"][code]).group(1)
            for code in codes
        }
        if len(descriptors) != 1:
            raise ValueError("Inconsistent source condition descriptors.")
        labels[str(condition)] = descriptors.pop()
    return labels


def grouped_plan(record: dict, seed: int, max_folds: int | None = None) -> dict:
    """Select matched training trials and assign held-out blocks before fitting.

    Parameters
    ----------
    record : dict
        Per-trial joint label, block number and original zero-based trial ID
        for one participant. Joint labels encode instruction * 7 + word.
    seed : int
        Seed of the stable training-subset ordering. The reference uses 33.
    max_folds : int
        Upper bound on round-robin whole-block folds. The reference uses ten.

    Returns
    -------
    dict
        Whole-block folds for seven-word decoding and leave-one-word-out folds
        for binary instruction decoding. All row positions index this record.
    """
    if max_folds is None:
        max_folds = load_settings(DEFAULT_CONFIG)["max_folds"]
    if type(max_folds) is not int or max_folds < 2:
        raise ValueError("max_folds must be an integer of at least two")
    labels = np.asarray(record["label14"])
    blocks = np.asarray(record["block"])
    ids = np.asarray(record["trial_index0"])
    if len(np.unique(ids)) != len(ids) or set(np.unique(labels)) != set(range(14)):
        raise ValueError("Expected unique trials and the complete 14-class support.")
    groups = sorted(map(int, np.unique(blocks)))
    attempts = []
    chosen = None
    # Never score predictions to choose a split. Every group belongs to one fold.
    for nfold in range(min(max_folds, len(groups)), 1, -1):
        assignment = {group: i % nfold for i, group in enumerate(groups)}
        folds = np.array([assignment[int(b)] for b in blocks])
        valid = all(
            np.bincount(labels[folds != k], minlength=14).min() >= 2
            and set(np.unique(labels[folds == k] // 7)) == {0, 1}
            for k in range(nfold)
        )
        attempts.append(dict(folds=nfold, valid=bool(valid)))
        if valid:
            chosen = (folds, nfold)
            break
    if chosen is None:
        raise ValueError(
            "No valid deterministic whole-block split; no trial-split fallback authorized."
        )
    folds, nfold = chosen
    rows = []
    for k in range(nfold):
        test = np.flatnonzero(folds == k)
        train = np.flatnonzero(folds != k)
        count = int(np.bincount(labels[train], minlength=14).min())
        selected = []
        for behavior in range(2):
            indices = []
            for word in range(7):
                pool = train[labels[train] == 7 * behavior + word]
                salt = f"{seed}|{record['participant']}|{k}|{behavior}|{word}"
                indices.extend(ordered_indices(pool, ids, salt)[:count])
            selected.append(sorted(indices))
        assert not set(blocks[train]) & set(blocks[test])
        rows.append(
            dict(
                fold=k,
                test_indices=test.tolist(),
                train_indices_by_behavior=selected,
                count_per_word_per_training_behavior=count,
                train_blocks=sorted(map(int, np.unique(blocks[train]))),
                test_blocks=sorted(map(int, np.unique(blocks[test]))),
            )
        )
    behavior_rows = []
    for held_word in range(7):
        train = np.flatnonzero(labels % 7 != held_word)
        test = np.flatnonzero(labels % 7 == held_word)
        eligible = [label for label in range(14) if label % 7 != held_word]
        count = min(int(np.sum(labels[train] == label)) for label in eligible)
        if count < 2:
            raise ValueError(
                "Insufficient training support for held-word binary classification."
            )
        selected = []
        for label in eligible:
            pool = train[labels[train] == label]
            salt = f"{seed}|{record['participant']}|held-word-{held_word}|{label}"
            selected.extend(ordered_indices(pool, ids, salt)[:count])
        behavior_rows.append(
            dict(
                held_word=held_word,
                train_indices=sorted(selected),
                test_indices=test.tolist(),
                count_per_word_behavior=count,
            )
        )
    return dict(
        method=f"sorted whole-block round-robin; largest valid fold count <={max_folds}",
        attempts=attempts,
        folds=folds.tolist(),
        word_folds=rows,
        held_word_folds=behavior_rows,
        word_model_fits=2 * nfold,
        behavior_model_fits=7,
        secondary_scope="Held-out word, not held-out block; the other six words train the binary classifier.",
    )


class PrefixRecording:
    """Read one participant's released signals and extract go-aligned trial means.

    Parameters
    ----------
    archive : str or Path
        Path to interleavedVerbalBehaviors.zip.
    participant : KunzParticipant
        Source cue codes, channel ranges and recording member for this participant.

    Attributes
    ----------
    prefix_ms : int
        Duration of the interval starting at each released go cue.
    """

    def __init__(self, archive: str | Path, participant: KunzParticipant, prefix_ms=None):
        if prefix_ms is None:
            prefix_ms = load_settings(DEFAULT_CONFIG)["prefix_ms"]
        if type(prefix_ms) is not int or prefix_ms <= 0:
            raise ValueError("prefix_ms must be a positive integer")
        self.prefix_ms = prefix_ms
        self.participant = participant
        self.recording = load_recording(
            archive,
            participant,
            fields=[
                "trialCues",
                "goTrialEpochs",
                "blockNum",
                "binSize",
                "cueList",
                "binnedTX",
                "spikePow",
            ],
        )

    def metadata(self) -> dict:
        """Resolve the two seven-word cue sets to trials, blocks and go windows.

        Returns
        -------
        dict
            Source trial IDs, joint labels and block IDs in recording order.
            Window bounds are zero-based, half-open indices in released 10 or 20 ms bins.
        """
        participant = self.participant
        dat = self.recording
        cues = np.asarray(dat["trialCues"]).ravel().astype(int)
        mapping = {
            cue: label
            for label, cue in enumerate(
                participant.imagined_codes + participant.attempted_codes
            )
        }
        trials = np.flatnonzero(np.isin(cues, list(mapping)))
        labels = np.array([mapping[cues[t]] for t in trials])
        epochs = np.asarray(dat["goTrialEpochs"]).astype(int)[trials]
        blocks = np.asarray(dat["blockNum"]).ravel().astype(int)
        bin_ms = int(np.asarray(dat["binSize"]).item())
        if bin_ms not in (10, 20) or self.prefix_ms % bin_ms:
            raise ValueError("Unexpected released-bin duration.")
        starts = epochs[:, 0] - 1
        stops = starts + self.prefix_ms // bin_ms
        if (
            np.any(starts < 0)
            or np.any(stops > len(blocks))
            or np.any(stops > epochs[:, 1])
        ):
            raise ValueError("Prefix exceeds the released go epoch or array.")
        for start, stop in zip(starts, stops):
            if not np.all(blocks[start:stop] == blocks[start]):
                raise ValueError("Prefix crosses a recording-block boundary.")
        if len(blocks) != dat["binnedTX"].shape[0]:
            raise ValueError("Block metadata and released features disagree.")
        names = [str(v) for v in np.asarray(dat["cueList"]).ravel()]
        trial_blocks = blocks[starts]
        coverage = {
            str(b): np.bincount(labels[trial_blocks == b], minlength=14).tolist()
            for b in sorted(np.unique(trial_blocks))
        }
        return dict(
            participant=participant.id,
            session=participant.session,
            trial_index0=trials.tolist(),
            cue_code=cues[trials].tolist(),
            go_index_matlab=epochs[:, 0].tolist(),
            label14=labels.tolist(),
            word_index=(labels % 7).tolist(),
            behavior_index=(labels // 7).tolist(),
            block=trial_blocks.tolist(),
            starts=starts.tolist(),
            stops=stops.tolist(),
            bin_ms=bin_ms,
            prefix_ms=self.prefix_ms,
            class_counts=np.bincount(labels, minlength=14).tolist(),
            block_class_counts=coverage,
            cue_names={str(c): names[c - 1] for c in mapping},
            cue_limit="Distinct instructed cue codes identify word and behavior jointly; there is no cue-controlled endorsement target.",
        )

    def features(self, record: dict, selected) -> NDArray[np.float64]:
        """Average released threshold-crossing and spike-power bins by trial.

        Parameters
        ----------
        record : dict
            Session metadata and half-open prefix bounds from :meth:`metadata`.
        selected : sequence of int
            Trial positions to include, in the desired output order.

        Returns
        -------
        numpy.ndarray
            Float64 matrix of shape (selected trials, selected signal columns).
        """
        participant = self.participant
        dat = self.recording
        channels = np.concatenate(
            [np.arange(lo - 1, hi) for lo, hi in participant.channel_ranges_matlab]
        )
        n_tx = dat["binnedTX"].shape[1]
        starts, stops = record["starts"], record["stops"]
        values: NDArray[np.float64] = np.empty(
            (len(selected), len(channels)), dtype=np.float64
        )
        # No test trial is extracted during profile. Released upstream filtering
        # remains a qualification and cannot be reversed by this operation.
        for j, channel in enumerate(channels):
            source = dat["binnedTX"] if channel < n_tx else dat["spikePow"]
            column = channel if channel < n_tx else channel - n_tx
            for i, trial in enumerate(selected):
                values[i, j] = np.mean(
                    source[starts[trial] : stops[trial], column], dtype=np.float64
                )
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite released-prefix feature.")
        return values


def fit_predict(train, labels, test):
    """Standardize on training trials and fit equal-prior diagonal LDA.

    Parameters
    ----------
    train, test : numpy.ndarray
        Prefix means of shape (trials, signal columns) from the same recording.
    labels : numpy.ndarray
        Seven-word or binary instruction training labels.

    Returns
    -------
    prediction : numpy.ndarray
        One class per test trial.
    audit : dict
        Training scaler means and scales, and the count of unused features.
    """
    scaler = StandardScaler().fit(train)
    prediction, removed = diagonal_lda(
        scaler.transform(train), labels, scaler.transform(test)
    )
    return prediction, dict(
        scaler_mean=scaler.mean_.tolist(),
        scaler_scale=scaler.scale_.tolist(),
        removed_zero_training_variance_features=removed,
    )


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def profile(
    archive: str | Path, output_dir: str | Path, seed: int = 33, config=DEFAULT_CONFIG
):
    """Fit both training-instruction models in the first whole-block fold per person.

    Parameters
    ----------
    archive : str or Path
        Released interleavedVerbalBehaviors.zip containing the four study sessions.
    output_dir : str or Path
        Destination directory for profile.json.
    seed : int
        Training-subset ordering seed. The reference uses 33.
    config : path-like
        JSON settings for the go-aligned prefix and maximum number of folds.

    Returns
    -------
    dict
        Training-only fit dimensions, trial membership and scaler summaries.
    """
    rows = []
    planned_word_fits = 0
    settings = load_settings(config)
    for person in PARTICIPANTS:
        session = PrefixRecording(archive, person, settings["prefix_ms"])
        record = session.metadata()
        plan = grouped_plan(record, seed, settings["max_folds"])
        planned_word_fits += plan["word_model_fits"]
        fold = plan["word_folds"][0]
        labels = np.asarray(record["label14"])
        for behavior, selected in enumerate(fold["train_indices_by_behavior"]):
            x = session.features(record, selected)
            _, audit = fit_predict(x, labels[selected] % 7, x)
            rows.append(
                dict(
                    participant=person.id,
                    training_behavior=behavior,
                    train_trial_ids=[record["trial_index0"][i] for i in selected],
                    features_shape=list(x.shape),
                    fit_audit=audit,
                )
            )
    report = dict(
        status="profile_complete_no_test_scores",
        fits=len(rows),
        test_features_extracted=0,
        test_predictions=0,
        profile_fits=rows,
        planned_word_fits=planned_word_fits,
        planned_behavior_fits=7 * len(PARTICIPANTS),
    )
    _write_json(Path(output_dir) / "profile.json", report)
    return report


def predict_folds(features, labels, plan):
    """Fit both word models and the held-word instruction model on their designated folds.

    Parameters
    ----------
    features : numpy.ndarray
        Session matrix of shape (trials, signal columns).
    labels : numpy.ndarray
        Joint labels in trial order, coded as instruction * 7 + word.
    plan : dict
        Training and held-out row positions from :func:`grouped_plan`.

    Returns
    -------
    predictions : numpy.ndarray
        Predicted word in each trial for each training instruction, shape (2, trials).
    behavior_pred : numpy.ndarray
        One binary prediction per trial from a fit withholding that trial's word.
    """
    predictions = np.full((2, len(labels)), -1, dtype=int)
    for fold in plan["word_folds"]:
        test = fold["test_indices"]
        for behavior, train in enumerate(fold["train_indices_by_behavior"]):
            predictions[behavior, test], _ = fit_predict(
                features[train], labels[train] % 7, features[test]
            )
    behavior_pred = np.full(len(labels), -1, dtype=int)
    for fold in plan["held_word_folds"]:
        train, test = fold["train_indices"], fold["test_indices"]
        behavior_pred[test], _ = fit_predict(
            features[train], labels[train] // 7, features[test]
        )
    if np.any(predictions < 0) or np.any(behavior_pred < 0):
        raise ValueError("Incomplete predictions for the supplied trial plan")
    return predictions, behavior_pred


def participant_report(record, plan, predictions, behavior_pred):
    """Summarize paired seven-word transfer and binary held-word decoding.

    Parameters
    ----------
    record, plan : dict
        Session trial metadata and corresponding held-out folds.
    predictions, behavior_pred : numpy.ndarray
        Predicted words of shape (2, trials) and instruction labels of shape
        (trials,), returned by :func:`predict_folds`.

    Returns
    -------
    dict
        Four word-decoding accuracies, paired cross-minus-within transfer gaps
        and held-word instruction accuracy for this participant.
    """
    y = np.asarray(record["label14"])
    arm_scores, gaps = {}, {}
    for destination in range(2):
        test = y // 7 == destination
        for training in range(2):
            key = f"train_{training}_test_{destination}"
            arm_scores[key] = dict(
                balanced_accuracy=balanced_accuracy(
                    y[test] % 7, predictions[training, test], range(7)
                ),
                accuracy=float(np.mean(y[test] % 7 == predictions[training, test])),
                n=int(test.sum()),
            )
        gaps[str(destination)] = (
            arm_scores[f"train_{1 - destination}_test_{destination}"]["balanced_accuracy"]
            - arm_scores[f"train_{destination}_test_{destination}"]["balanced_accuracy"]
        )
    scores = dict(
        participant=record["participant"],
        session=record["session"],
        trials=len(y),
        source_condition_labels=source_condition_labels(record),
        blocks=len(record["block_class_counts"]),
        folds=len(plan["word_folds"]),
        word_arms=arm_scores,
        transfer_gap_by_destination=gaps,
        primary_transfer_gap=float(np.mean(list(gaps.values()))),
        held_word_behavior_balanced_accuracy=balanced_accuracy(
            y // 7, behavior_pred, range(2)
        ),
        held_word_behavior_accuracy=float(np.mean(y // 7 == behavior_pred)),
        held_word_behavior_by_word={
            str(w): balanced_accuracy(
                y[y % 7 == w] // 7, behavior_pred[y % 7 == w], range(2)
            )
            for w in range(7)
        },
    )
    return scores


def fit_evaluate(
    archive: str | Path, output_dir: str | Path, seed: int = 33, config=DEFAULT_CONFIG
):
    """Fit and score the whole-block and held-word experiments in all four sessions.

    Parameters
    ----------
    archive : str or Path
        Released interleavedVerbalBehaviors.zip dataset.
    output_dir : str or Path
        Destination for participants/*.json, predictions.csv and summary.json.
    seed : int
        Training-subset ordering seed. The reference uses 33.
    config : path-like
        JSON settings for the go-aligned prefix and maximum number of folds.

    Returns
    -------
    dict
        Session reports and equally weighted participant means. The primary
        measure is the cross-minus-within seven-word balanced-accuracy gap.
    """
    destination = Path(output_dir)
    people, all_rows = [], []
    n_word_fits = 0
    settings = load_settings(config)
    for person in PARTICIPANTS:
        session = PrefixRecording(archive, person, settings["prefix_ms"])
        record = session.metadata()
        plan = grouped_plan(record, seed, settings["max_folds"])
        y = np.asarray(record["label14"])
        ids = record["trial_index0"]
        x = session.features(record, range(len(y)))
        predictions, behavior_pred = predict_folds(x, y, plan)
        scores = participant_report(record, plan, predictions, behavior_pred)
        n_word_fits += plan["word_model_fits"]
        people.append(scores)
        for i, uid in enumerate(ids):
            all_rows.append(
                dict(
                    participant=person.id,
                    session=person.session,
                    trial_index0=int(uid),
                    cue_code=record["cue_code"][i],
                    block=record["block"][i],
                    word_index=int(y[i] % 7),
                    behavior_index=int(y[i] // 7),
                    word_fold=plan["folds"][i],
                    predicted_word_condition0_training=int(predictions[0, i]),
                    predicted_word_condition1_training=int(predictions[1, i]),
                    predicted_condition_held_word=int(behavior_pred[i]),
                )
            )
        _write_json(destination / "participants" / f"{person.id}.json", scores)
    summary = {
        "status": "complete",
        "independent_unit": "participant",
        "participants": people,
        "n_participants": len(people),
        "n_trials": len(all_rows),
        "word_model_fits": n_word_fits,
        "behavior_model_fits": 7 * len(people),
        "primary_equal_person_transfer_gap": float(
            np.mean([p["primary_transfer_gap"] for p in people])
        ),
        "equal_person_word_arms": {
            key: float(
                np.mean([p["word_arms"][key]["balanced_accuracy"] for p in people])
            )
            for key in people[0]["word_arms"]
        },
        "equal_person_held_word_behavior_balanced_accuracy": float(
            np.mean([p["held_word_behavior_balanced_accuracy"] for p in people])
        ),
        "condition_encoding_by_participant": {
            p["participant"]: p["source_condition_labels"] for p in people
        },
    }
    summary["test/word_transfer_gap"] = summary["primary_equal_person_transfer_gap"]
    with (destination / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    _write_json(destination / "summary.json", summary)
    return summary
