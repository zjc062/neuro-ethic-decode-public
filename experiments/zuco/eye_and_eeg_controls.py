"""Gaze, pupil and eye-event controls for fixed three-second ZuCo sentence retrieval."""

import csv
import json
from collections import Counter
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .eye_and_eeg import cosine_rank, summarize
from .fixed_window_settings import PUBLISHED_SETTINGS, read_window_settings

GAZE = [1 + 6 * block + offset for block in range(9) for offset in range(4)]
OTHER = (
    [0]
    + [1 + 6 * block + offset for block in range(9) for offset in (4, 5)]
    + list(range(55, 64))
)
ANCHORS = ("context", "context_eyes", "context_eeg", "context_eyes_eeg")
ARMS = ANCHORS + (
    "context_gaze",
    "context_gaze_eeg",
    "context_other_eyes",
    "context_other_eyes_eeg",
)


def save_json(path, value):
    """Atomically write the finite JSON report at the requested path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")
    Path(stream.name).replace(path)


def row_id(row):
    """Return the participant, recording and trial key shared by both retrieval modes."""
    return f"{row['subject']}:{row['run']}:{int(row['trial'])}"


class FixedWindowInputs:
    """Access the 2,420 fixed 3 s normal-reading trials and their sentence targets.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON experiment settings. Paths are resolved from the working directory.

    Attributes
    ----------
    rows : list of dict
        Recording/trial identities, sentence indices and original content splits.
    sources : dict
        The same rows grouped by recording, in source order.
    subjects : list of str
        Ten participants in the order used for one-hot participant context.
    keys : list of dict
        The 300 sentence keys in target embedding order.
    """

    def __init__(self, config):
        self.config = json.loads(Path(config).read_text())
        self.window = read_window_settings(
            self.config.get("fixed_window_settings", PUBLISHED_SETTINGS)
        )
        cohort = self.window["expected_cohort"]
        self.features = Path(self.config["features"])
        self.results = Path(self.config["results"])
        self.reference = Path(self.config["fixed_window_results"])
        self.keys = json.loads(Path(self.config["sentence_split"]).read_text())
        self.stems = sorted(path.stem for path in self.features.glob("*.npz"))
        if len(self.stems) != self.window["expected_recordings"]:
            raise ValueError(
                f"Expected {self.window['expected_recordings']} ZuCo NR recordings in {self.features}; found {len(self.stems)}"
            )
        sentence_keys = [r["sentence_key"] for r in self.keys]
        if (
            Counter(r["split"] for r in self.keys) != cohort["sentences_by_split"]
            or sorted(set(sentence_keys)) != sentence_keys
        ):
            raise ValueError(
                "Sentence keys must match the configured split counts and embedding order"
            )
        self.sources = {}
        lookup = {key: i for i, key in enumerate(sentence_keys)}
        for stem in self.stems:
            info = json.loads((self.features / f"{stem}.json").read_text())
            if (
                len(info["eeg_channel_labels"]) != cohort["eeg_channels"]
                or info["sampling_hz"] != cohort["sampling_hz"]
            ):
                raise ValueError(
                    f"{stem} has a different EEG montage or sampling frequency"
                )
            rows = []
            for i, row in enumerate(info["metadata"]):
                if (
                    row["window_seconds"],
                    row["window_samples"],
                    row["full_duration_used_as_predictor"],
                ) != (
                    self.window["window_seconds"],
                    round(self.window["window_seconds"] * info["sampling_hz"]),
                    False,
                ):
                    raise ValueError(
                        f"{stem} does not contain the configured fixed windows"
                    )
                target = lookup[row["sentence_key"]]
                rows.append(
                    dict(
                        sample_id=row_id(row),
                        subject=row["subject"],
                        target_index=target,
                        split=self.keys[target]["split"],
                        cache_row=i,
                    )
                )
            self.sources[stem] = rows
        self.rows = [r for rows in self.sources.values() for r in rows]
        self.subjects = sorted({r["subject"] for r in self.rows})
        counts = Counter(r["split"] for r in self.rows)
        if (
            counts != cohort["trials_by_split"]
            or len(self.subjects) != cohort["participants"]
        ):
            raise ValueError(
                f"Unexpected fixed-window support: {counts}, {len(self.subjects)} people"
            )
        if len({r["sample_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Duplicate recording/trial identities")

    def arrays(self, include_test):
        """Load window features and participant indicators for the requested partitions.

        Parameters
        ----------
        include_test : bool
            False returns only training and validation rows. True adds held-out rows
            for scoring with the frozen models.

        Returns
        -------
        dict
            EEG features of shape (n_trials, 2304), eye features (n_trials, 64),
            ten-column participant context, embeddings, sentence IDs and gallery indices.
        """
        rows, eeg, eyes = [], [], []
        for stem, record_rows in self.sources.items():
            selected = [r for r in record_rows if include_test or r["split"] != "test"]
            idx = [r["cache_row"] for r in selected]
            with np.load(self.features / f"{stem}.npz", allow_pickle=False) as archive:
                eeg.append(archive["eeg"][idx])
                eyes.append(archive["eyes"][idx])
            rows.extend(selected)
        eeg, eyes = np.concatenate(eeg), np.concatenate(eyes)
        eeg_features = self.window["expected_cohort"]["eeg_channels"] * (
            6 + self.window["temporal_bins"]
        )
        if eeg.shape != (len(rows), eeg_features) or eyes.shape != (
            len(rows),
            len(GAZE) + len(OTHER),
        ):
            raise ValueError("Unexpected number of fixed-window EEG or eye features")
        if not np.isfinite(eeg).all() or not np.isfinite(eyes).all():
            raise ValueError("Nonfinite features")
        with np.load(self.config["targets"], allow_pickle=False) as archive:
            targets = archive["embeddings"]
        if len(targets) != len(self.keys) or not np.isfinite(targets).all():
            raise ValueError("Invalid GPT-2 sentence embeddings")
        people = np.array([r["subject"] for r in rows])
        parts = np.array([r["split"] for r in self.keys])
        return dict(
            metadata=rows,
            eeg=eeg,
            eyes=eyes,
            targets=targets,
            ids=np.array([r["target_index"] for r in rows]),
            parts=np.array([r["split"] for r in rows]),
            subjects=people,
            context=np.column_stack([people == s for s in self.subjects]).astype(
                "float32"
            ),
            valid_gallery=np.flatnonzero(parts == "valid"),
            test_gallery=np.flatnonzero(parts == "test"),
        )

    @cached_property
    def reference_folds(self):
        """Return fixed-window validation selections and metric summaries by held-out person."""
        folds = {}
        for mode in ("within_cohort", "leave_person_out"):
            report = json.loads((self.reference / mode / "metrics.json").read_text())
            folds.update((fold["heldout_subject"], fold) for fold in report["folds"])
        return folds

    @cached_property
    def reference_ranks(self):
        """Return saved fixed-window held-out ranks indexed by mode and trial ID."""
        tables = {}
        for mode in ("within_cohort", "leave_person_out"):
            with (self.reference / mode / "test_predictions.csv").open() as rows:
                tables[mode] = {row_id(r): r for r in csv.DictReader(rows)}
        return tables

    def profile_signature(self):
        # Reuse the optional within-cohort fit only while its source arrays and split agree.
        """Identify the input files and model settings used for the optional reusable profile."""
        paths = [Path(self.config[name]) for name in ("sentence_split", "targets")]
        paths.extend(
            self.features / (stem + ext)
            for stem in self.stems
            for ext in (".npz", ".json")
        )
        return (
            self.config,
            [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
        )


def fold_indices(data, heldout, include_test=False):
    """Select fitting, validation and held-out rows in one evaluation fold.

    Parameters
    ----------
    data : dict
        Trial-aligned sentence IDs, participant IDs and content split labels.
    heldout : str or None
        Participant excluded from TRAIN and VAL, or None for the within-cohort fold.
    include_test : bool
        Include TEST rows from the held participant or entire cohort.

    Returns
    -------
    tuple of numpy.ndarray
        Integer row indices for TRAIN, VAL and TEST.
    """
    source = (
        np.ones(len(data["parts"]), bool)
        if heldout is None
        else data["subjects"] != heldout
    )
    train = np.flatnonzero((data["parts"] == "train") & source)
    valid = np.flatnonzero((data["parts"] == "valid") & source)
    assert len(train) > 100 and len(valid) > 10
    assert not set(data["ids"][train]) & set(data["ids"][valid])
    if heldout is not None:
        assert heldout not in set(data["subjects"][train]) | set(data["subjects"][valid])
    test = np.empty(0, dtype=int)
    if include_test:
        recipients = (
            np.ones(len(source), bool) if heldout is None else data["subjects"] == heldout
        )
        test = np.flatnonzero((data["parts"] == "test") & recipients)
        assert len(test) and not set(data["ids"][train]) & set(data["ids"][test])
    return train, valid, test


def make_features(data, pca_input_scaler, pca, rows=slice(None)):
    """Build the eight feature matrices with the same trial order.

    Parameters
    ----------
    data : dict
        EEG (n, 2304), eyes (n, 64) and participant context (n, 10).
    pca_input_scaler : StandardScaler
        EEG scaler fitted on this fold's TRAIN rows.
    pca : PCA
        EEG projection fitted on standardized TRAIN data.
    rows : slice or numpy.ndarray
        Rows to transform, in requested order.

    Returns
    -------
    dict of numpy.ndarray
        Per-arm (n_selected, n_features) matrices. Each includes participant
        context and the specified eye and EEG features.
    """
    standardized = np.clip(pca_input_scaler.transform(data["eeg"][rows]), -10, 10)
    reduced = pca.transform(standardized)
    context, eyes = data["context"][rows], data["eyes"][rows]
    return {
        "context": context,
        "context_eyes": np.column_stack([context, eyes]),
        "context_eeg": np.column_stack([context, reduced]),
        "context_eyes_eeg": np.column_stack([context, eyes, reduced]),
        "context_gaze": np.column_stack([context, eyes[:, GAZE]]),
        "context_gaze_eeg": np.column_stack([context, eyes[:, GAZE], reduced]),
        "context_other_eyes": np.column_stack([context, eyes[:, OTHER]]),
        "context_other_eyes_eeg": np.column_stack([context, eyes[:, OTHER], reduced]),
    }


def fit_arm(features, targets, ids, train, valid, val_gallery, alphas):
    """Fit one arm on training rows and select the ridge penalty on validation rows.

    Parameters
    ----------
    features : numpy.ndarray
        Two-dimensional matrix aligned to the trial rows.
    targets : numpy.ndarray
        Sentence embeddings, indexed by the original sentence IDs.
    ids : numpy.ndarray
        Target embedding row for each trial.
    train, valid : numpy.ndarray
        Integer TRAIN and VAL indices.
    val_gallery : numpy.ndarray
        Ordered indices of the 30 validation sentences in the target matrix.
    alphas : list of float
        Ridge penalties compared on validation percentile rank. Larger alpha wins ties.

    Returns
    -------
    dict
        TRAIN-fitted scaler and ridge estimator, training target mean and validation
        scores for all candidate penalties.
    """
    scaler = StandardScaler().fit(features[train])
    transformed = np.clip(scaler.transform(features), -10, 10)
    center = targets[ids[train]].mean(0)
    y = targets[ids[train]] - center
    search = []
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(transformed[train], y)
        _, percentile, _ = cosine_rank(
            model.predict(transformed[valid]),
            targets[val_gallery] - center,
            np.searchsorted(val_gallery, ids[valid]),
        )
        search.append((float(percentile.mean()), alpha))
    _, chosen = max(search, key=lambda value: (value[0], value[1]))
    model = Ridge(alpha=chosen).fit(transformed[train], y)
    selection = {
        "alpha": chosen,
        "validation_search": [dict(percentile_rank=s, alpha=a) for s, a in search],
    }
    return {"scaler": scaler, "model": model, "center": center, "selection": selection}


def fold_name(heldout):
    """Name the pooled cohort or the individual held-out participant fold."""
    return "within_cohort" if heldout is None else f"leave_person_out_{heldout}"


def prepare(config):
    """Index each fixed-window recording and its sentence split.

    Parameters
    ----------
    config : str or pathlib.Path
        Nuisance experiment JSON naming the fixed-window feature directory,
        eye-retrieval split and GPT-2 targets, reference results and output directory.

    Returns
    -------
    None
        Writes trials_by_recording.json with recording, participant and trial identities.
    """
    inputs = FixedWindowInputs(config)
    save_json(
        inputs.results / "trials_by_recording.json",
        {"recordings": inputs.sources, "subjects": inputs.subjects},
    )


def fit_fold(inputs, data, heldout):
    """Fit EEG preprocessing and the eight ridge arms on a single fold.

    Parameters
    ----------
    inputs : FixedWindowInputs
        Settings and reference arm metrics.
    data : dict
        Training and validation trial arrays; TEST trials are excluded.
    heldout : str or None
        Participant excluded from fitting and selection, or None for within-cohort.

    Returns
    -------
    dict
        Fitted EEG scaler, projection and per-arm ridge predictors.
    """
    train, valid, _ = fold_indices(data, heldout)
    scaler = StandardScaler().fit(data["eeg"][train])
    standardized = np.clip(scaler.transform(data["eeg"]), -10, 10)
    pca = PCA(
        n_components=inputs.config["pca_components"],
        svd_solver="randomized",
        random_state=inputs.config["seed"],
    ).fit(standardized[train])
    features = make_features(data, scaler, pca)
    models = {}
    reference = inputs.reference_folds[heldout]
    if (len(train), len(valid)) != (reference["train_trials"], reference["valid_trials"]):
        raise ValueError("Reference fold has different TRAIN/VAL support")
    for arm in ARMS:
        model = fit_arm(
            features[arm],
            data["targets"],
            data["ids"],
            train,
            valid,
            data["valid_gallery"],
            inputs.config["alphas"],
        )
        if arm in ANCHORS:
            selection = model["selection"]
            old = reference["metrics"][arm]
            if selection["alpha"] != old["alpha"]:
                raise ValueError(
                    f"{fold_name(heldout)} {arm}: selected alpha differs from reference"
                )
            for key in ("alpha", "percentile_rank"):
                np.testing.assert_allclose(
                    [x[key] for x in selection["validation_search"]],
                    [x[key] for x in old["validation_search"]],
                    rtol=0,
                    atol=inputs.config["parity_tolerance"],
                )
        models[arm] = model
    return {"eeg_scaler": scaler, "pca": pca, "models": models}


def profile(config):
    """Fit the within-cohort validation fold for all eight eye-feature conditions.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment JSON with fixed-window features and the four reference arms.

    Returns
    -------
    None
        Writes TRAIN/VAL estimators to profile.joblib and validation selections to
        profile.json. Held-out predictions are deferred to evaluate.
    """
    inputs = FixedWindowInputs(config)
    inputs.results.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        fitted = fit_fold(inputs, inputs.arrays(False), None)
    with NamedTemporaryFile(dir=inputs.results, delete=False) as file:
        joblib.dump((inputs.profile_signature(), fitted), file)
    Path(file.name).replace(inputs.results / "profile.joblib")
    save_json(
        inputs.results / "profile.json",
        {arm: model["selection"] for arm, model in fitted["models"].items()},
    )


def score_fold(inputs, data, heldout, fitted):
    """Score one frozen fold against the 60-sentence TEST gallery.

    Parameters
    ----------
    inputs : FixedWindowInputs
        Dataset and fixed-window reference results.
    data : dict
        Trial arrays with TEST rows available.
    heldout : str or None
        Evaluation participant, or None for the within-cohort evaluation.
    fitted : dict
        Frozen TRAIN/VAL estimators from fit_fold.

    Returns
    -------
    dict of numpy.ndarray
        Sample identities, targets and per-arm retrieval ranks, percentiles and
        tie-adjusted credits. The same arrays are saved to predictions.npz.
    """
    _, _, test = fold_indices(data, heldout, include_test=True)
    features = make_features(data, fitted["eeg_scaler"], fitted["pca"], rows=test)
    ids = [data["metadata"][i]["sample_id"] for i in test]
    packed = {
        "sample_ids": np.array(ids),
        "subjects": data["subjects"][test],
        "target_indices": data["ids"][test],
    }
    mode = "within_cohort" if heldout is None else "leave_person_out"
    metrics = {}
    for arm, model in fitted["models"].items():
        x = np.clip(model["scaler"].transform(features[arm]), -10, 10)
        rank, percentile, credit = cosine_rank(
            model["model"].predict(x),
            data["targets"][data["test_gallery"]] - model["center"],
            np.searchsorted(data["test_gallery"], data["ids"][test]),
        )
        metrics[arm] = summarize(rank, percentile, credit)
        if arm in ANCHORS:
            previous = inputs.reference_ranks[mode]
            np.testing.assert_allclose(
                rank,
                [float(previous[i][f"{arm}_rank"]) for i in ids],
                rtol=0,
                atol=inputs.config["parity_tolerance"],
            )
            for key in ("top1", "top5", "mrr", "percentile_rank"):
                np.testing.assert_allclose(
                    metrics[arm][key],
                    inputs.reference_folds[heldout]["metrics"][arm][key],
                    rtol=0,
                    atol=inputs.config["parity_tolerance"],
                )
        packed.update(
            {
                f"{arm}__{key}": array
                for key, array in {
                    "rank": rank,
                    "percentile": percentile,
                    **credit,
                }.items()
            }
        )
    path = inputs.results / fold_name(heldout)
    path.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path, delete=False) as stream:
        np.savez_compressed(stream, **packed)
    Path(stream.name).replace(path / "predictions.npz")
    save_json(path / "metrics.json", metrics)
    return packed


def group_report(arrays, expected):
    """Compute equal-person summaries and paired EEG increments.

    Parameters
    ----------
    arrays : list of dict
        Per-fold predictions for one evaluation mode. Each TEST trial occurs once.
    expected : dict
        TEST sample ID to (participant, target index).

    Returns
    -------
    dict
        Per-person and equal-person arm metrics, plus paired differences with
        versus without EEG for context, gaze, other eye signals and all eye signals.
    """
    values = {key: np.concatenate([a[key] for a in arrays]) for key in arrays[0]}
    ids = values["sample_ids"].tolist()
    if sorted(ids) != sorted(expected):
        raise ValueError("Missing or repeated test trials")
    for sample, person, target in zip(
        ids, values["subjects"], values["target_indices"], strict=True
    ):
        if (person, target) != expected[sample]:
            raise ValueError(f"Wrong person or target for {sample}")
    by_subject, metrics, contrasts = {}, {}, {}
    for subject in sorted(set(values["subjects"])):
        mask = values["subjects"] == subject
        by_subject[str(subject)] = {}
        for arm in ARMS:
            credit = {
                k: values[f"{arm}__{k}"][mask]
                for k in ("top1", "top5", "mrr", "tied_candidate_count")
            }
            by_subject[str(subject)][arm] = summarize(
                values[f"{arm}__rank"][mask],
                values[f"{arm}__percentile"][mask],
                credit,
            )
    for arm in ARMS:
        metrics[arm] = {
            "equal_participant_mean": {
                key: float(np.mean([p[arm][key] for p in by_subject.values()]))
                for key in ("top1", "top5", "mrr", "percentile_rank")
            }
        }
    for name, (left, right) in COMPARISONS.items():
        paired = [
            {
                "subject": subject,
                **{
                    key: p[right][key] - p[left][key]
                    for key in ("top1", "top5", "mrr", "percentile_rank")
                },
            }
            for subject, p in by_subject.items()
        ]
        contrasts[name] = {
            "participant_values": paired,
            "equal_participant_mean": {
                key: float(np.mean([p[key] for p in paired]))
                for key in ("top1", "top5", "mrr", "percentile_rank")
            },
        }
    return {
        "queries": len(ids),
        "participants": len(by_subject),
        "conditions": len(ARMS),
        "by_subject": by_subject,
        "metrics": metrics,
        "paired_contrasts": contrasts,
    }


COMPARISONS = {
    "EEG_beyond_gaze": ("context_gaze", "context_gaze_eeg"),
    "EEG_beyond_other_eyes": ("context_other_eyes", "context_other_eyes_eeg"),
    "EEG_beyond_all_eyes": ("context_eyes", "context_eyes_eeg"),
    "EEG_beyond_participant_context": ("context", "context_eeg"),
}


def evaluate(config):
    """Fit the eleven folds, score the held-out sentences and summarize paired EEG gains.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment JSON with fixed-window feature caches, GPT-2 embeddings and
        reference metrics. TRAIN fits the scalers, PCA and regressions; VAL selects
        ridge penalties. All models are frozen before the 471 TEST trials are scored.

    Returns
    -------
    dict
        Within-cohort and leave-person-out metrics for all eight conditions and
        four paired contrasts. Summary values weight the ten participants equally.
        Trial predictions, fold models, selections and summary.json are written
        under the configured results directory.
    """
    inputs = FixedWindowInputs(config)
    subjects = [None, *inputs.subjects]
    with threadpool_limits(limits=4):
        training = inputs.arrays(False)
        profile_path = inputs.results / "profile.joblib"
        fitted = {}
        if profile_path.is_file():
            signature, within = joblib.load(profile_path)
            if signature == inputs.profile_signature():
                fitted[None] = within
        for person in subjects:
            if person not in fitted:
                fitted[person] = fit_fold(inputs, training, person)
        del training
        models_dir = inputs.results / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        for person, fold in fitted.items():
            with NamedTemporaryFile(dir=models_dir, delete=False) as model_file:
                joblib.dump(fold, model_file)
            Path(model_file.name).replace(models_dir / f"{fold_name(person)}.joblib")
        selections = {
            fold_name(p): {arm: m["selection"] for arm, m in result["models"].items()}
            for p, result in fitted.items()
        }
        save_json(inputs.results / "selections.json", selections)
        data = inputs.arrays(True)
        predictions = {p: score_fold(inputs, data, p, fitted[p]) for p in subjects}
    expected = {
        r["sample_id"]: (r["subject"], r["target_index"])
        for r in inputs.rows
        if r["split"] == "test"
    }
    reports = {
        "within_cohort": group_report([predictions[None]], expected),
        "leave_person_out": group_report(
            [predictions[p] for p in inputs.subjects], expected
        ),
    }
    summary = {"folds_complete": len(fitted), "reports": reports}
    save_json(inputs.results / "summary.json", summary)
    return summary
