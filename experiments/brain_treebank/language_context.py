"""Conditional predictive value of iEEG for verb/noun classification in Brain Treebank.

Uses the native POS scores from the matched movie-language experiment. Each target
movie supplies disjoint calibration, selection and test windows. Exact-context
donor assignments compare aligned and mismatched EEG on the same eligible rows.
"""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import movie_language as native
from .language_context_scores import (
    calibrated_outputs,
    development_partition,
    donors,
    fit_calibration,
    metrics,
    purge_against,
    select_lambda,
)
from .recordings import read_settings

_CONTEXTS = ("task_only", "oracle_past5")
_CONTRASTS = (
    "full_gain_joint_minus_context",
    "common_gain_joint_minus_context",
    "common_alignment_aligned_minus_mismatch",
)
_METRICS = ("auroc", "accuracy", "log_loss")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


def _archive(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **arrays)
    Path(f.name).replace(path)


def _assert_equal(left, right, message):
    if not np.array_equal(left, right):
        raise ValueError(message)


def _parity(actual, reference, y):
    if actual.shape != reference.shape or not np.all(np.isfinite(actual)):
        raise ValueError("Invalid native score vector")
    if np.max(np.abs(actual - reference)) > 1e-5:
        raise ValueError("Refitted base probability differs from the native reference")
    if abs(metrics(y, actual)["auroc"] - metrics(y, reference)["auroc"]) > 1e-10:
        raise ValueError("Refitted TRAIN AUROC differs from the native reference")


class MovieContextFold:
    """Develop and evaluate one target movie in the Neuroprobe POS task.

    Parameters
    ----------
    config : dict
        Paths to Brain Treebank, the native matched-arm results and cached features;
        classifier parameters and the candidate logit interpolation weights.
    subject : int
        Brain Treebank participant ID.
    trial : int
        Target movie's native trial ID; the other movie supplies training events.

    Attributes
    ----------
    stem : str
        Native POS fold key shared with the matched-arm prediction archive.
    output : pathlib.Path
        Directory for this fold's fitted calibration models and test reports.
    """

    def __init__(self, config, subject, trial):
        self.config = config
        self.subject, self.trial = int(subject), int(trial)
        self.stem = f"s{self.subject}_test{self.trial}_word_part_speech"
        self.matched = Path(config["matched_results"])
        self.cache = Path(config["cache_dir"])
        self.output = Path(config["output_dir"]) / "folds" / self.stem

    def develop(self):
        """Fit TRAIN base classifiers and select score fusion on purged VAL events.

        Returns
        -------
        dict
            Selected interpolation weight and per-candidate VAL log loss for each
            context. Saves the fitted calibrators, validation scores and sample IDs.
            TEST timing metadata are used for overlap removal only.
        """
        from .neuroprobe_lite import CrossSessionFold
        from .neuroprobe_lite.features import MovieSpectrum

        fold = CrossSessionFold(
            self.subject,
            self.trial,
            "word_part_speech",
            self.config["data_dir"],
            selection=self.config.get("neuroprobe_selection"),
        )
        rows = {
            name: native.metadata(getattr(fold, name))
            for name in ("train", "val", "test")
        }
        saved_events = _read(native.saved_fold_events(self.matched, self.stem))
        if any(rows[split] != saved_events[split] for split in ("train", "test")):
            raise ValueError("Current CrossSession fold differs from the matched scores")
        if len(purge_against(rows["train"], rows["val"] + rows["test"])[0]) != len(
            rows["train"]
        ):
            raise ValueError("TRAIN support intersects target-session windows")

        cal, select, partition = development_partition(rows["val"], rows["test"])
        yt = np.array([r["label"] for r in rows["train"]])
        yv = np.array([r["label"] for r in rows["val"]])
        minimum = self.config.get("minimum_validation_rows")
        if minimum is None:  # Older settings predate the configurable support threshold.
            bundled = (
                Path(__file__).resolve().parents[2]
                / "settings/configs/brain_treebank/language_context.json"
            )
            minimum = _read(bundled)["minimum_validation_rows"]
        for idx in (cal, select):
            if len(idx) < minimum or set(yv[idx]) != {0, 1}:
                raise ValueError(
                    f"Each purged VAL partition needs at least {minimum} rows and both classes"
                )

        native_settings = read_settings(self.config.get("movie_settings"))["analysis"]
        spectrum_settings = native_settings["spectrum"]
        spectrum = MovieSpectrum(fold.subject.electrode_labels, spectrum_settings)
        lexical = {}
        arrays = {}
        for split in ("train", "val"):
            dataset = getattr(fold, split)
            lexical[split] = native.past_context(
                dataset, rows[split], past_words=native_settings["past_words"]
            )[0]
            cache = self.cache / f"{self.stem}_{split}.npy"
            values, _ = native.features(
                dataset, spectrum, cache, rows[split], spectrum_settings=spectrum_settings
            )
            arrays[split] = np.array(values, copy=True).reshape(len(values), -1)
        fold.subject.clear_neural_data_cache()

        scaler = StandardScaler(copy=False)
        xt = scaler.fit_transform(arrays.pop("train"))
        xv = scaler.transform(arrays.pop("val"))
        params = self.config["base_model"]
        neural = LogisticRegression(**params).fit(xt, yt)
        pt, pv = neural.predict_proba(xt)[:, 1], neural.predict_proba(xv)[:, 1]
        dic = DictVectorizer(sparse=True, dtype=np.float32)
        words = dic.fit_transform(lexical["train"])
        oracle = LogisticRegression(**params).fit(words, yt)
        if any(int(fit.n_iter_.max()) >= params["max_iter"] for fit in (oracle, neural)):
            raise ValueError("Base classifier failed to converge")
        pc_train = oracle.predict_proba(words)[:, 1]
        pc_val = oracle.predict_proba(dic.transform(lexical["val"]))[:, 1]
        with np.load(
            self.matched / "predictions" / f"{self.stem}.npz", allow_pickle=False
        ) as scores:
            _assert_equal(yt, scores["y_train"], "Native TRAIN labels differ")
            _parity(pt, scores["A_native_train"], yt)
            _parity(pc_train, scores["oracle_past_context_train"], yt)

        prior = float(yt.mean())
        selected, calibrations, records = {}, {}, {}
        for name, pc in (
            ("task_only", np.full(len(yv), prior)),
            ("oracle_past5", pc_val),
        ):
            pair = fit_calibration(
                pc[cal], pv[cal], yv[cal], self.config["calibration_model"]
            )
            lam, candidates = select_lambda(
                pc[select], pv[select], yv[select], pair, self.config["lambda_candidates"]
            )
            calibrations[name], selected[name] = pair, lam
            records[name] = {"lambda": lam, "selection_candidates": candidates}

        self.output.mkdir(parents=True, exist_ok=True)
        model = {
            "train_prior": prior,
            "selected_lambda": selected,
            "calibrations": calibrations,
            "context_model": oracle,
            "context_vectorizer": dic,
            "test_ids": [r["sample_id"] for r in rows["test"]],
        }
        with NamedTemporaryFile("wb", dir=self.output, delete=False) as f:
            joblib.dump(model, f)
        Path(f.name).replace(self.output / "fitted_development.joblib")
        _archive(
            self.output / "development_predictions.npz",
            {
                "train_ids": [r["sample_id"] for r in rows["train"]],
                "val_ids": [r["sample_id"] for r in rows["val"]],
                "y_train": yt,
                "y_val": yv,
                "p_neural_train": pt,
                "p_neural_val": pv,
                "p_oracle_train": pc_train,
                "p_oracle_val": pc_val,
                "calibration_indices": cal,
                "selection_indices": select,
            },
        )
        _write(
            self.output / "development_selection.json",
            {"contexts": records, "partition": partition},
        )
        return records

    def evaluate(self):
        """Apply the saved calibrators to held-out native POS scores.

        Returns
        -------
        dict
            Per-context metrics on the full TEST fold and the common set of recipients
            admitting a nonoverlapping exact-context donor. Writes aligned and mismatched
            probabilities and the donor indices for that same set of recipients.
        """
        from .neuroprobe_lite import CrossSessionFold

        fold = CrossSessionFold(
            self.subject,
            self.trial,
            "word_part_speech",
            self.config["data_dir"],
            selection=self.config.get("neuroprobe_selection"),
        )
        rows = native.metadata(fold.test)
        native_settings = read_settings(self.config.get("movie_settings"))["analysis"]
        lexical, _ = native.past_context(
            fold.test, rows, past_words=native_settings["past_words"]
        )
        fold.subject.clear_neural_data_cache()
        y = np.array([r["label"] for r in rows])
        ids = np.array([r["sample_id"] for r in rows])
        model = joblib.load(self.output / "fitted_development.joblib")
        _assert_equal(ids, model["test_ids"], "Test fold differs from development")
        with np.load(
            self.matched / "predictions" / f"{self.stem}.npz", allow_pickle=False
        ) as archive:
            _assert_equal(ids, archive["test_ids"], "Native TEST trial IDs differ")
            _assert_equal(y, archive["y_test"], "Native TEST labels differ")
            neural, oracle = archive["A_native_test"], archive["oracle_past_context_test"]
        refit = model["context_model"].predict_proba(
            model["context_vectorizer"].transform(lexical)
        )[:, 1]
        if np.max(np.abs(refit - oracle)) > 1e-5:
            raise ValueError(
                "Native TEST lexical scores differ from the TRAIN-only refit"
            )
        result = {}
        for name in _CONTEXTS:
            c = (
                oracle
                if name == "oracle_past5"
                else np.full(len(y), model["train_prior"])
            )
            histories = lexical if name == "oracle_past5" else [{} for _ in rows]
            report, predictions, support = score_context(
                rows,
                histories,
                y,
                c,
                neural,
                model["calibrations"][name],
                model["selected_lambda"][name],
            )
            result[name] = report
            _archive(
                self.output / f"{name}_test_predictions.npz", {"ids": ids, **predictions}
            )
            _write(self.output / f"{name}_test_support.json", support)
        _write(
            self.output / "evaluation_complete.json",
            {"subject": self.subject, "trial": self.trial, "contexts": result},
        )
        return result


def score_context(rows, lexical, y, context, neural, calibration, lam):
    """Score the fixed context and neural score fusion on shared test windows.

    Parameters
    ----------
    rows : list of dict
        Native TEST event records, in score order. The one-second raw support
        starts at each integer ``start_sample`` on the 2048 Hz signal.
    lexical : list of dict
        Full past-word features for each event, or empty dicts for task-only context.
    y : array-like of shape (n_events,)
        Binary POS targets in the native class order.
    context, neural : array-like of shape (n_events,)
        Base context and native EEG probabilities of class 1, respectively.
    calibration : pair of LogisticRegression
        C-only and joint classifiers fitted on the same purged calibration rows.
    lam : float
        Interpolation weight selected on the separate development selection rows.

    Returns
    -------
    report : dict
        Full and common-support metrics with the paired differences.
    predictions : dict
        Trial probabilities, retained recipient indices and their assigned donors.
    support : dict
        Label-blind donor assignments and reasons for exclusions.
    """
    y, context, neural = map(np.asarray, (y, context, neural))
    if not (y.shape == context.shape == neural.shape == (len(rows),)):
        raise ValueError("Scores and labels must match the ordered TEST rows")
    pc, joint = calibrated_outputs(context, neural, calibration, lam)
    mapping, support = donors(rows, lexical)
    keep = np.flatnonzero(mapping >= 0)
    mismatch = np.empty(0)
    if len(keep):
        _, mismatch = calibrated_outputs(
            context[keep], neural[mapping[keep]], calibration, lam
        )
    full = {
        "C": metrics(y, pc),
        "C_plus_N": metrics(y, joint),
        "native_N": metrics(y, neural),
        "base_C": metrics(y, context),
    }
    common = {
        "C": metrics(y[keep], pc[keep]),
        "C_plus_N": metrics(y[keep], joint[keep]),
        "C_plus_mismatched_N": metrics(y[keep], mismatch),
    }

    def difference(arms, left, right):
        return {
            k: None
            if arms[left][k] is None or arms[right][k] is None
            else arms[left][k] - arms[right][k]
            for k in _METRICS
        }

    report = {
        "lambda": lam,
        "full_official_test": full,
        "common_support": common,
        "full_gain_joint_minus_context": difference(full, "C_plus_N", "C"),
        "common_gain_joint_minus_context": difference(common, "C_plus_N", "C"),
        "common_alignment_aligned_minus_mismatch": difference(
            common, "C_plus_N", "C_plus_mismatched_N"
        ),
        "original_n": len(y),
        "common_n": len(keep),
        "alignment_estimable": common["C"]["estimable_auroc"],
        "common_class_counts": {str(k): int((y[keep] == k).sum()) for k in (0, 1)},
        "mismatch_refit": False,
    }
    predictions = {
        "y": y,
        "base_context_probability": context,
        "neural_probability": neural,
        "context_probability": pc,
        "joint_probability": joint,
        "eligible_indices": keep,
        "donor_indices": mapping[keep],
        "mismatch_probability": mismatch,
    }
    return report, predictions, support


def train_subject(config, subject, trial=None):
    """Refit native base scores and train the context calibrators for one subject.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment JSON. Relative input and output paths start at the checkout root.
    subject : int
        Participant in the configured native cross-session fold map.
    trial : int, optional
        Limit development to this held-out movie. Use subject 1 and trial 2 for the
        original development profile. By default prepare both movies.

    Returns
    -------
    None
        Writes fold-level models, validation predictions and calibration selections.
    """
    settings = _read(config)
    trials = settings["fold_trials"][str(subject)]
    if trial is not None:
        if int(trial) not in trials:
            raise ValueError(f"Trial {trial} is outside the configured participant folds")
        trials = [int(trial)]
    for fold_trial in trials:
        MovieContextFold(settings, subject, fold_trial).develop()


def evaluate_subject(config, subject):
    """Evaluate the two frozen target-movie folds for one participant.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment JSON, using the same output directory as training.
    subject : int
        Participant in the configured native cross-session fold map.

    Returns
    -------
    None
        Writes full and matched-recipient metrics and ordered prediction arrays.
    """
    settings = _read(config)
    for trial in settings["fold_trials"][str(subject)]:
        MovieContextFold(settings, subject, trial).evaluate()


def summarize(config):
    """Average both movie folds within each participant before averaging people.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment JSON listing participant/trial IDs and their results directory.

    Returns
    -------
    dict
        Per-participant effects, common-support counts and cohort effects. The
        six-person mean is null when any person lacks both estimable folds.
    """
    settings = _read(config)
    participants = []
    for subject, trials in settings["fold_trials"].items():
        folds = [
            _read(
                MovieContextFold(settings, subject, trial).output
                / "evaluation_complete.json"
            )
            for trial in trials
        ]
        for name in _CONTEXTS:
            effects = {}
            for contrast in _CONTRASTS:
                effects[contrast] = {}
                for metric in _METRICS:
                    values = [fold["contexts"][name][contrast][metric] for fold in folds]
                    effects[contrast][metric] = (
                        float(np.mean(values)) if None not in values else None
                    )
            participants.append(
                {
                    "subject": int(subject),
                    "context": name,
                    "folds": len(folds),
                    "effects": effects,
                    "fold_coverage": [
                        {
                            "trial": trial,
                            **{
                                k: fold["contexts"][name][k]
                                for k in ("original_n", "common_n")
                            },
                        }
                        for trial, fold in zip(trials, folds, strict=True)
                    ],
                }
            )
    cohort = {}
    for name in _CONTEXTS:
        rows = [p for p in participants if p["context"] == name]
        effects = {}
        for contrast in _CONTRASTS:
            effects[contrast] = {}
            for metric in _METRICS:
                observed = [p for p in rows if p["effects"][contrast][metric] is not None]
                mean = (
                    float(np.mean([p["effects"][contrast][metric] for p in observed]))
                    if observed
                    else None
                )
                effects[contrast][metric] = {
                    "six_person_mean": mean if len(observed) == 6 else None,
                    "available_person_mean": mean,
                    "available_subjects": [p["subject"] for p in observed],
                }
        cohort[name] = {"complete_participants": len(rows), "effects": effects}
    summary = {"participants": participants, "cohort": cohort}
    _write(Path(settings["output_dir"]) / "summary.json", summary)
    return summary
