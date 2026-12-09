"""Cross-session Neuroprobe Lite fits on the six Brain Treebank participants."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import numpy as np

from .recordings import read_settings

_PUBLISHED = read_settings()["analysis"]
TASKS = tuple(_PUBLISHED["tasks"])
PARAMS = _PUBLISHED["spectrum"]


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def saved_fold_events(output, stem):
    """Locate the train and test events for one fold, including earlier result layouts."""
    filename = f"{stem}.json"
    current = Path(output) / "fold_events" / filename
    legacy = Path(output) / "manifests" / filename
    return legacy if not current.exists() and legacy.is_file() else current


def metadata(dataset):
    """Recover event identities in the native class-balanced dataset order.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Official train, validation or test split, possibly wrapped in Subset.

    Returns
    -------
    list of dict
        One row per epoch with subject, trial, binary label, sample index
        at 2,048 Hz and, for words, transcript index and onset in seconds.
    """
    from torch.utils.data import Subset

    rows = []
    for index in range(len(dataset)):
        ds, native_index = dataset, index
        while isinstance(ds, Subset):
            native_index = int(ds.indices[native_index])
            ds = ds.dataset
        rows.append(ds.event(native_index))
    assert len({r["sample_id"] for r in rows}) == len(rows)
    return rows


def features(dataset, spectrum, path, rows=None, *, spectrum_settings=None):
    """Cache one split of native Laplacian STFT magnitude features.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        One official split of 1-second, 2,048-sample neural windows.
    spectrum : MovieSpectrum
        The fold's ordered electrodes, Laplacian montage and spectral transform.
    path : str or Path
        Output NumPy array. The paired JSON stores ordering and event identity.
    rows : list of dict, optional
        Event metadata already read from this split.
    spectrum_settings : dict, optional
        Transform settings used for this feature cache. Defaults to the study recipe.

    Returns
    -------
    values, rows : tuple
        Float32 memory map (events, Laplacian channels, time frames,
        frequencies) and the matching ordered event metadata.
    """
    path = Path(path)
    spectrum_settings = PARAMS if spectrum_settings is None else spectrum_settings
    if spectrum_settings["type"] != "laplacian-stft_abs":
        raise ValueError("Movie language features require a Laplacian magnitude spectrum")
    meta = metadata(dataset) if rows is None else rows
    if path.exists() and path.with_suffix(".json").exists():
        saved = json.loads(path.with_suffix(".json").read_text())
        if saved.get("spectrum", PARAMS) != spectrum_settings:
            raise ValueError(f"Cached spectrum settings changed: {path}")
        if saved["samples"] != meta or saved["electrodes"] != list(spectrum.contacts):
            raise ValueError(f"Cached samples or electrodes changed: {path}")
        return np.load(path, mmap_mode="r"), meta
    path.parent.mkdir(parents=True, exist_ok=True)
    first = spectrum.magnitude(dataset[0][0].unsqueeze(0), laplacian=True)[0].numpy()
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        values = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float32, shape=(len(dataset),) + first.shape
        )
        values[0] = first
        for index in range(1, len(dataset)):
            item, label = dataset[index]
            assert label == meta[index]["label"]
            values[index] = spectrum.magnitude(item.unsqueeze(0), laplacian=True)[
                0
            ].numpy()
        values.flush()
        del values
        tmp.replace(path)
    _write_json(
        path.with_suffix(".json"),
        {
            "samples": meta,
            "spectrum": spectrum_settings,
            "electrodes": list(spectrum.contacts),
            "shape": [len(dataset)] + list(first.shape),
        },
    )
    return np.load(path, mmap_mode="r"), meta


def scores(y, probability):
    """Score a binary task on one complete native split.

    Parameters
    ----------
    y, probability : array-like, shape (n_events,)
        Binary ground truth and model probability for class one.

    Returns
    -------
    dict
        AUROC, accuracy at a strict 0.5 cutoff and cross-entropy (nats).
    """
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    return {
        "auroc": float(roc_auc_score(y, probability)),
        "accuracy": float(accuracy_score(y, probability > 0.5)),
        "cross_entropy": float(log_loss(y, probability, labels=[0, 1])),
    }


def model_fit(xtrain, ytrain, xtest, ytest, *, protocol=None):
    """Fit the benchmark's fixed binary logistic classifier.

    Parameters
    ----------
    xtrain, xtest : array or sparse matrix
        Feature matrices of shape (split events, features).
    ytrain, ytest : array-like
        Corresponding binary labels in split order.
    protocol : dict, optional
        Movie analysis settings with the classifier parameters and random seed.

    Returns
    -------
    metrics, ptr, pte : tuple
        Summary and class-one probability vectors on train and test rows.
    """
    from sklearn.linear_model import LogisticRegression

    protocol = _PUBLISHED if protocol is None else protocol
    clf = LogisticRegression(
        random_state=protocol["random_seed"], **protocol["classifier"]
    )
    clf.fit(xtrain, ytrain)
    assert list(clf.classes_) == [0, 1]
    ptr = clf.predict_proba(xtrain)[:, 1]
    pte = clf.predict_proba(xtest)[:, 1]
    result = {
        "train": scores(ytrain, ptr),
        "test": scores(ytest, pte),
        "iterations": int(clf.n_iter_.max()),
        "converged": bool(clf.n_iter_.max() < clf.max_iter),
    }
    return result, ptr, pte


def past_context(dataset, rows, *, past_words=None):
    """Encode the configured number of completed transcript words before each target word.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Native movie split carrying the aligned transcript.
    rows : list of dict
        Ordered word epochs from `metadata` with word_start in seconds.
    past_words : int, optional
        Number of completed transcript words to include at each target.

    Returns
    -------
    features, provenance : tuple of lists
        Lagged word indicators (including missing-lag indicators) per target,
        and the transcript indices and latest offset contributing to that row.
    """
    from torch.utils.data import Subset

    if past_words is None:
        past_words = _PUBLISHED["past_words"]
    ds = dataset
    while isinstance(ds, Subset):
        ds = ds.dataset
    # Deliberately read only lexical strings and past timing, never POS/current-derived features.
    words = ds.all_words_df[["original_index", "start", "end", "text"]].copy()
    words = words.sort_values(["start", "original_index"], kind="stable")
    output, provenance = [], []
    for row in rows:
        eligible = words[
            (words.start < row["word_start"])
            & (words.end <= row["word_start"])
            & (words.original_index != row["original_index"])
        ].tail(past_words)
        entries = list(eligible.itertuples(index=False))
        feats = {
            f"lag{lag}={str(w.text).casefold()}": 1.0
            for lag, w in enumerate(reversed(entries), 1)
        }
        for lag in range(len(entries) + 1, past_words + 1):
            feats[f"lag{lag}=<no_completed_past_word>"] = 1.0
        output.append(feats)
        provenance.append(
            {
                "sample_id": row["sample_id"],
                "past_original_indices": [int(w.original_index) for w in entries],
                "latest_past_end": float(entries[-1].end) if entries else None,
            }
        )
    return output, provenance


def _fit_fold(subject_id, trial, task, data_dir, cache_dir, output_dir, protocol):
    import gc

    from scipy import sparse
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import StandardScaler

    from .neuroprobe_lite import CrossSessionFold
    from .neuroprobe_lite.features import MovieSpectrum

    stem = f"s{subject_id}_test{trial}_{task}"
    cache, output = Path(cache_dir), Path(output_dir)
    train_path, test_path = cache / f"{stem}_train.npy", cache / f"{stem}_test.npy"
    cached = all(
        p.is_file() and p.with_suffix(".json").is_file() for p in (train_path, test_path)
    )
    fold = CrossSessionFold(
        subject_id,
        trial,
        task,
        data_dir,
        cache=not cached,
        selection=protocol["neuroprobe_selection"],
    )
    subject, train, test = fold.subject, fold.train, fold.test
    spectrum = MovieSpectrum(subject.electrode_labels, protocol["spectrum"])
    ftrain, mtrain = features(
        train, spectrum, train_path, spectrum_settings=protocol["spectrum"]
    )
    ftest, mtest = features(
        test, spectrum, test_path, spectrum_settings=protocol["spectrum"]
    )
    ytrain = np.array([r["label"] for r in mtrain])
    ytest = np.array([r["label"] for r in mtest])
    context_inputs = None
    if task == "word_part_speech":
        context_inputs = (
            past_context(train, mtrain, past_words=protocol["past_words"]),
            past_context(test, mtest, past_words=protocol["past_words"]),
        )
    subject.clear_neural_data_cache()
    del train, test, fold, subject
    gc.collect()
    arms, predictions = (
        {},
        {
            "y_train": ytrain,
            "y_test": ytest,
            "train_ids": np.array([r["sample_id"] for r in mtrain]),
            "test_ids": np.array([r["sample_id"] for r in mtest]),
        },
    )
    for arm in ["A_native", "B_window"]:
        xtrain = np.array(ftrain, copy=True)
        xtest = np.array(ftest, copy=True)
        if arm == "B_window":
            for values in [xtrain, xtest]:
                mean = values.mean(axis=(2, 3), keepdims=True)
                std = values.std(axis=(2, 3), keepdims=True, ddof=0)
                values -= mean
                values /= std + protocol["normalization_epsilon"]
        xtrain = xtrain.reshape(len(xtrain), -1)
        xtest = xtest.reshape(len(xtest), -1)
        if arm == "A_native":
            scaler = StandardScaler(copy=False)
            xtrain = scaler.fit_transform(xtrain)
            xtest = scaler.transform(xtest)
        arms[arm], ptr, pte = model_fit(xtrain, ytrain, xtest, ytest, protocol=protocol)
        predictions[f"{arm}_train"], predictions[f"{arm}_test"] = ptr, pte
        if arm == "A_native" and context_inputs is not None:
            (ctr, provtr), (cte, provte) = context_inputs
            vectorizer = DictVectorizer(sparse=True, dtype=np.float32)
            ctxtrain = vectorizer.fit_transform(ctr)
            ctxtest = vectorizer.transform(cte)
            arms["oracle_past_context"], ptr, pte = model_fit(
                ctxtrain, ytrain, ctxtest, ytest, protocol=protocol
            )
            (
                predictions["oracle_past_context_train"],
                predictions["oracle_past_context_test"],
            ) = ptr, pte
            # Dense neural blocks retain exact values; sparse concatenation changes storage only.
            joined_train = sparse.hstack(
                [sparse.csr_matrix(xtrain), ctxtrain], format="csr"
            )
            joined_test = sparse.hstack([sparse.csr_matrix(xtest), ctxtest], format="csr")
            arms["context_plus_A"], ptr, pte = model_fit(
                joined_train, ytrain, joined_test, ytest, protocol=protocol
            )
            predictions["context_plus_A_train"], predictions["context_plus_A_test"] = (
                ptr,
                pte,
            )
            prior = float(ytrain.mean())
            arms["training_prior"] = {
                "train": scores(ytrain, np.full(len(ytrain), prior)),
                "test": scores(ytest, np.full(len(ytest), prior)),
                "prior": prior,
            }
            predictions["training_prior_test"] = np.full(len(ytest), prior)
            _write_json(
                output / "context" / f"{stem}.json",
                {
                    "train": provtr,
                    "test": provte,
                    "training_vocabulary_features": len(vectorizer.feature_names_),
                },
            )
            del joined_train, joined_test, ctxtrain, ctxtest
        del xtrain, xtest
        gc.collect()

    predictions_file = output / "predictions" / f"{stem}.npz"
    predictions_file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=predictions_file.parent, suffix=".npz", delete=False
    ) as stream:
        temp = Path(stream.name)
    try:
        np.savez_compressed(temp, **predictions)
        temp.replace(predictions_file)
    finally:
        temp.unlink(missing_ok=True)
    _write_json(output / "fold_events" / f"{stem}.json", {"train": mtrain, "test": mtest})
    _write_json(
        output / "folds" / f"{stem}.json",
        {
            "subject": subject_id,
            "test_trial": trial,
            "task": task,
            "arms": arms,
            "n_train": len(ytrain),
            "n_test": len(ytest),
            "predictions": str(predictions_file.relative_to(output)),
        },
    )


def _movie_folds(selection):
    trials = {}
    for recording in selection["files"]:
        trials.setdefault(recording["subject"], []).append(recording["trial"])
    if not trials or any(
        len(pair) != 2 or pair[0] == pair[1] for pair in trials.values()
    ):
        raise ValueError("Cross-session fits require two distinct movies per subject")
    return trials


def _record_fit_settings(output, protocol):
    from .neuroprobe_lite.selection import load_selection

    def settings(p):
        return {
            **{key: value for key, value in p.items() if key != "tasks"},
            "neuroprobe_selection": load_selection(p["neuroprobe_selection"]),
        }

    config = settings(protocol)
    saved = output / "fit_settings.json"
    if not saved.exists():
        # Historical reports omit their fit recipe. Only resume them with the published defaults.
        if any((output / "folds").glob("*.json")) and config != settings(_PUBLISHED):
            raise ValueError(
                f"Earlier movie fits in {output} used the published settings"
            )
        output.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=output) as stream:
            json.dump(config, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            try:
                os.link(stream.name, saved)
            except FileExistsError:
                pass  # Another participant has published the shared settings.
    if json.loads(saved.read_text()) != config:
        raise ValueError(f"Movie fit settings differ from earlier folds in {output}")


def fit(subject, data_dir, cache_dir, output_dir, max_seconds=3000, recordings=None):
    """Fit matched linear arms for both cross-session folds in one participant.

    Parameters
    ----------
    subject : int
        Neuroprobe Lite subject ID. The other movie supplies training epochs.
    data_dir : str or Path
        Directory containing the recordings, transcripts and aligned event tables.
    cache_dir : str or Path
        Per-split cache dedicated to this dataset and feature recipe.
    output_dir : str or Path
        Destination for per-fold reports, predictions and train/test event lists
        in ``fold_events/``.
    max_seconds : int or None
        Elapsed seconds allowed before starting another fold; completed folds
        are reused on continuation. None disables the between-fold time bound.
    recordings : str or Path, optional
        Recording selection and movie analysis settings.
    """
    import torch

    selection = read_settings(recordings)
    protocol = selection["analysis"]
    np.random.seed(protocol["random_seed"])
    torch.manual_seed(protocol["random_seed"])
    torch.set_num_threads(protocol["torch_threads"])
    subject = int(subject)
    output = Path(output_dir)
    started = monotonic()
    trials = _movie_folds(selection).get(subject)
    if trials is None:
        raise ValueError(f"Expected two Neuroprobe Lite trials for subject {subject}")
    _record_fit_settings(output, protocol)
    for trial in trials:
        for task in protocol["tasks"]:
            stem = f"s{subject}_test{trial}_{task}"
            files = [
                output / "folds" / f"{stem}.json",
                output / "predictions" / f"{stem}.npz",
                saved_fold_events(output, stem),
            ]
            if task == "word_part_speech":
                files.append(output / "context" / f"{stem}.json")
            if all(p.is_file() for p in files):
                continue
            if max_seconds is not None and monotonic() - started >= float(max_seconds):
                raise TimeoutError(
                    f"Stopped before {stem}; repeat this subject to complete pending folds"
                )
            _fit_fold(subject, trial, task, data_dir, cache_dir, output_dir, protocol)


def aggregate(output_dir, recordings=None):
    """Summarize both official movie folds within each participant and task.

    Parameters
    ----------
    output_dir : str or Path
        Directory containing per-fold reports and receiving participant and
        cohort summaries. The cohort mean weights complete participants equally.
    recordings : str or Path, optional
        Defines the participants, movie folds and tasks expected in the summary.

    Returns
    -------
    list of dict
        One participant/task row with fold count and average held-out metrics.
    """
    selection = read_settings(recordings)
    tasks = selection["analysis"]["tasks"]
    trials = _movie_folds(selection)
    expected_ids = {
        (subject, task, trial)
        for subject, pair in trials.items()
        for trial in pair
        for task in tasks
    }
    output = Path(output_dir)
    fold_dir = output / "folds"
    fold_reports = sorted(fold_dir.glob("*.json"))
    if not fold_reports:
        raise FileNotFoundError(
            f"Found 0/{len(expected_ids)} Brain Treebank movie fold reports in {fold_dir}. "
            "Run python main.py --experiment brain_treebank/movie_language "
            "--stage train test --execute "
            "using the same output_dir before running analysis."
        )

    import pandas as pd

    identities = set()
    all_results = []
    for path in fold_reports:
        report = json.loads(path.read_text())
        subject, task, trial = report["subject"], report["task"], report["test_trial"]
        identity = (subject, task, trial)
        if (
            type(subject) is not int
            or type(trial) is not int
            or not isinstance(task, str)
            or identity not in expected_ids
        ):
            raise ValueError(
                f"Unexpected participant/task/session fold {identity!r} in {path}"
            )
        if identity in identities:
            raise ValueError(
                f"Duplicate participant/task/session fold {identity!r} in {path}"
            )
        identities.add(identity)
        all_results.append(report)
    participants = []
    for subject in sorted(trials):
        for task in tasks:
            folds = [
                r for r in all_results if r["subject"] == subject and r["task"] == task
            ]
            if not folds:
                continue
            entry = {
                "subject": subject,
                "task": task,
                "folds_complete": len(folds),
                "expected_folds": 2,
            }
            for arm in folds[0]["arms"]:
                for metric in ["auroc", "accuracy", "cross_entropy"]:
                    entry[f"{arm}_{metric}"] = float(
                        np.mean([r["arms"][arm]["test"][metric] for r in folds])
                    )
            entry["normalization_auroc_B_minus_A"] = (
                entry["B_window_auroc"] - entry["A_native_auroc"]
            )
            if task == "word_part_speech":
                entry["context_neural_auroc_gain"] = (
                    entry["context_plus_A_auroc"] - entry["oracle_past_context_auroc"]
                )
                entry["context_neural_cross_entropy_gain"] = (
                    entry["oracle_past_context_cross_entropy"]
                    - entry["context_plus_A_cross_entropy"]
                )
            participants.append(entry)
    _write_json(output / "participant_metrics.json", participants)
    if participants:
        pd.DataFrame(participants).to_csv(output / "participant_metrics.csv", index=False)
    summary = {
        "completed_fold_tasks": len(all_results),
        "expected_fold_tasks": len(expected_ids),
        "complete": identities == expected_ids,
        "participant_metrics": participants,
        "aggregation": "Mean official session-fold metric within participant; equal mean across participants with both folds complete. No pooled-trial CI.",
    }
    summary["equal_participant_means"] = {}
    for task in tasks:
        complete = [
            p for p in participants if p["task"] == task and p["folds_complete"] == 2
        ]
        if complete:
            keys = [
                k
                for k in complete[0]
                if k not in ("subject", "task", "folds_complete", "expected_folds")
            ]
            summary["equal_participant_means"][task] = {
                "n": len(complete),
                **{k: float(np.mean([p[k] for p in complete])) for k in keys},
            }
    summary_path = output / "cohort_summary.json"
    _write_json(summary_path, summary)
    status = "complete" if summary["complete"] else "partial"
    print(
        f"Brain Treebank movie analysis is {status} with {len(all_results)}/{len(expected_ids)} "
        f"fold tasks. See {summary_path}.",
        flush=True,
    )
    return participants


def summarize(output_dir, recordings=None):
    """Render participant-level normalization and context comparisons.

    Parameters
    ----------
    output_dir : str or Path
        Directory with per-fold reports. Saves participant/cohort summaries
        and paired PDF/PNG figures using people with both sessions completed.
    recordings : str or Path, optional
        Study settings with fold membership, task names and figure labels.
    """
    tasks = read_settings(recordings)["analysis"]["tasks"]
    participants = aggregate(output_dir, recordings)
    complete = [p for p in participants if p["folds_complete"] == 2]
    pos = [p for p in complete if p["task"] == "word_part_speech"]
    all_tasks_ready = bool(tasks) and all(
        sum(p["task"] == task for p in complete) >= 2 for task in tasks
    )
    if len(pos) < 2 and not all_tasks_ready:
        return
    from matplotlib import pyplot as plt

    directory = Path(output_dir) / "figures"
    directory.mkdir(parents=True, exist_ok=True)

    def paired(ax, rows, keys, labels):
        for row in rows:
            ax.plot([0, 1], [row[k] for k in keys], "o-", alpha=0.7)
        ax.set_xticks([0, 1], labels)
        ax.axhline(0.5, color="gray", linestyle=":")
        ax.set_ylabel("Participant-mean held-out AUROC")

    if len(pos) >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        paired(
            axes[0],
            pos,
            ["A_native_auroc", "B_window_auroc"],
            ["Train-fit", "Within-window"],
        )
        paired(
            axes[1],
            pos,
            ["oracle_past_context_auroc", "context_plus_A_auroc"],
            ["Past transcript", "Transcript + neural"],
        )
        axes[0].set_title("Normalization")
        axes[1].set_title("Adding neural features")
        for row in pos:
            pair = row["normalization_auroc_B_minus_A"], row["context_neural_auroc_gain"]
            axes[2].scatter(*pair)
            axes[2].annotate(
                f"S{row['subject']}", pair, xytext=(3, 3), textcoords="offset points"
            )
        axes[2].axhline(0, color="gray", linewidth=0.8)
        axes[2].axvline(0, color="gray", linewidth=0.8)
        axes[2].set(
            xlabel="Within-window minus train-fit AUROC",
            ylabel="Transcript + neural minus transcript AUROC",
        )
        for ext in ("png", "pdf"):
            fig.savefig(directory / f"pos_paired.{ext}")
        plt.close(fig)

    if all_tasks_ready:
        fig, axes = plt.subplots(
            1,
            len(tasks),
            squeeze=False,
            figsize=(13, 4),
            sharey=True,
            layout="constrained",
        )
        for ax, (task, title) in zip(axes[0], tasks.items()):
            paired(
                ax,
                [p for p in complete if p["task"] == task],
                ["A_native_auroc", "B_window_auroc"],
                ["Train-fit", "Within-window"],
            )
            ax.set_title(title)
        for ext in ("png", "pdf"):
            fig.savefig(directory / f"normalization_three_tasks.{ext}")
        plt.close(fig)
