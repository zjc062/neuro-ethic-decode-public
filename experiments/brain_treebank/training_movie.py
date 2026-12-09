"""Match two training movies within participant and evaluate both on the same held-out rows.

Input is the native movie_language fold cache (float32 NPY plus JSON sample metadata)
and its predictions directory. Output includes per-fold probabilities and equal-person effects.
"""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "settings/configs/brain_treebank/training_movie.json"
)
ARMS = ("source_A", "source_B", "native_full_A_anchor")


def _sample_rank(sample_id, seed):
    # This ordering defines the original matched training sets.
    return hashlib.sha256(f"movie_source_v1|{seed}|{sample_id}".encode()).digest()


def _overlaps(row, test, width=2048):
    return (
        row["subject"] == test["subject"]
        and row["trial"] == test["trial"]
        and row["start_sample"] < test["start_sample"] + width
        and test["start_sample"] < row["start_sample"] + width
    )


def support(source_a, full_b, test_b, seed=None):
    """Match the two training recordings by class after excluding overlapping raw windows.

    Parameters
    ----------
    source_a, full_b : list of dict
        Native sample metadata in fold order for all rows of each movie.
        Each row contains subject and trial, a unique sample ID, binary label and
        start sample at 2,048 Hz. The native first half of movie B is eligible
        for matching. Its ordering follows the native split by class.
    test_b : list of dict
        Held-out second half of movie B. A training row whose half-open
        2,048-sample window overlaps a held-out window is excluded.

    Returns
    -------
    dict
        Selected row indices and IDs for both arms in fit order, class counts,
        excluded movie-B rows, original test IDs and estimability status.
    """
    if seed is None:
        seed = _read(DEFAULT_CONFIG)["sample_order_seed"]
    assert len({r["sample_id"] for r in source_a}) == len(source_a)
    assert len({r["sample_id"] for r in full_b}) == len(full_b)
    assert len({r["sample_id"] for r in test_b}) == len(test_b)
    assert len({(r["subject"], r["trial"]) for r in source_a}) == 1
    assert len({(r["subject"], r["trial"]) for r in full_b}) == 1
    assert (
        source_a[0]["subject"] == full_b[0]["subject"]
        and source_a[0]["trial"] != full_b[0]["trial"]
    )
    cut = len(full_b) // 2
    assert full_b[cut:] == test_b, (
        "Opposite-direction native full-B cache does not reproduce original B TEST metadata"
    )
    kept, excluded = [], []
    for i, row in enumerate(full_b[:cut]):
        if any(_overlaps(row, test) for test in test_b):
            excluded.append(row["sample_id"])
        else:
            kept.append((i, row))

    def ranked(rows, label):
        candidates = [
            (_sample_rank(r["sample_id"], seed), r["sample_id"], i)
            for i, r in rows
            if r["label"] == label
        ]
        # Stable class selection keeps the original row order on equal ranks.
        candidates.sort(key=lambda candidate: candidate[0])
        return candidates

    selected_a, selected_b, counts = [], [], {}
    for label in (0, 1):
        a = ranked(enumerate(source_a), label)
        b = ranked(kept, label)
        n = min(len(a), len(b))
        counts[str(label)] = dict(source_a=len(a), source_b_after_purge=len(b), matched=n)
        selected_a.extend(a[:n])
        selected_b.extend(b[:n])
    # Final fit order breaks rank ties by sample ID for both sources.
    selected_a.sort()
    selected_b.sort()
    return dict(
        status="estimable"
        if all(c["matched"] for c in counts.values())
        else "nonestimable_missing_matched_TRAIN_class",
        source_a_indices=[i for _, _, i in selected_a],
        source_b_indices=[i for _, _, i in selected_b],
        counts=counts,
        source_b_first_half_rows=cut,
        source_b_purged_ids=excluded,
        source_a_ids=[sample_id for _, sample_id, _ in selected_a],
        source_b_ids=[sample_id for _, sample_id, _ in selected_b],
        test_ids=[r["sample_id"] for r in test_b],
        test_exclusions=[],
        raw_support="same-record half-open [start_sample,start_sample+2048)",
        selection=f"Matched class counts in seeded sample-ID order (seed {seed})",
    )


def _read(path):
    return json.loads(path.read_text())


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, allow_nan=False, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


class MovieSourceFold:
    """Fit matched movie readouts for one target recording and binary task.

    Parameters
    ----------
    person, trial : int
        Participant ID and target movie trial from the native Brain Treebank folds.
    task : str
        Either ``word_part_speech`` (part of speech) or ``speech`` (speech presence).
    feature_dir : path-like
        Native NPY arrays shaped (samples, contacts, STFT time bins, frequencies)
        and same-stem JSON metadata recording electrode order and sample identities.
    prediction_dir : path-like
        Native reference NPZ directory holding probabilities from the full source-A fit.
    output_dir : path-like
        Output root for per-fold models, predictions and metrics.

    Attributes
    ----------
    matched : dict
        Per-class counts and indices selected for each training source.
    files : dict
        Paths to the other movie's full cache (A), the target movie's full cache
        (B) and that movie's held-out subset (TEST).
    """

    def __init__(
        self, person, trial, task, feature_dir, prediction_dir, output_dir, settings=None
    ):
        self.settings = _read(DEFAULT_CONFIG) if settings is None else settings
        other = next(t for t in self.settings["fold_trials"][str(person)] if t != trial)
        self.stem = f"s{person}_test{trial}_{task}"
        opposite = f"s{person}_test{other}_{task}"
        self.files = {
            "A": Path(feature_dir) / f"{self.stem}_train.npy",
            "B": Path(feature_dir) / f"{opposite}_train.npy",
            "TEST": Path(feature_dir) / f"{self.stem}_test.npy",
        }
        self.reference = Path(prediction_dir) / f"{self.stem}.npz"
        self.folder = Path(output_dir) / "folds" / self.stem
        self.meta = {
            key: _read(path.with_suffix(".json")) for key, path in self.files.items()
        }
        for key in ("electrodes", "shape"):
            values = [
                m[key] if key == "electrodes" else m[key][1:] for m in self.meta.values()
            ]
            if not values[0] == values[1] == values[2]:
                raise ValueError(f"Incompatible {key} for {self.stem}")
        self.matched = support(
            *(self.meta[key]["samples"] for key in ("A", "B", "TEST")),
            seed=self.settings["sample_order_seed"],
        )

    def labels(self, key):
        """Return binary labels in native row order for A, B or TEST."""
        return np.array([row["label"] for row in self.meta[key]["samples"]])

    def features(self, key):
        """Memory-map the sample-first native feature array for A, B or TEST."""
        values = np.load(self.files[key], mmap_mode="r", allow_pickle=False)
        if tuple(self.meta[key]["shape"]) != values.shape or len(values) != len(
            self.meta[key]["samples"]
        ):
            raise ValueError(
                f"Feature shape or sample count differs for {self.files[key]}"
            )
        return values

    def fit(self, key, indices):
        """Fit scaling and the binary L2 logistic readout on selected training rows.

        Parameters
        ----------
        key : str
            Training source, A or B.
        indices : sequence of int or slice
            Native source row indices in the fixed matched order, or all A rows for the anchor.

        Returns
        -------
        tuple
            Fitted StandardScaler and LogisticRegression operating on flattened STFT features.
        """
        features = self.features(key)
        labels = self.labels(key)
        values = np.array(features[indices], dtype=np.float32, copy=True).reshape(
            len(labels[indices]), -1
        )
        scaler = StandardScaler(copy=False)
        values = scaler.fit_transform(values)
        model = LogisticRegression(**self.settings["model"]).fit(values, labels[indices])
        if list(model.classes_) != [0, 1] or model.n_iter_.max() >= model.max_iter:
            raise ValueError("Matched readout failed to fit both classes to convergence")
        return scaler, model

    def fit_matched(self):
        """Return one independently standardized classifier for each matched training source."""
        return {
            "source_A": self.fit("A", self.matched["source_a_indices"]),
            "source_B": self.fit("B", self.matched["source_b_indices"]),
        }

    @staticmethod
    def predict(pair, x):
        """Apply a fitted scaler/model pair to a sample-first batch and return P(label=1)."""
        scaler, model = pair
        values = np.array(x, dtype=np.float32, copy=True).reshape(len(x), -1)
        return model.predict_proba(scaler.transform(values))[:, 1]

    def _training_inputs(self):
        # Distinguish changed caches on rerun, including a new folder with identical row IDs.
        inputs = []
        for key in ("A", "B"):
            for path in (self.files[key], self.files[key].with_suffix(".json")):
                stat = path.stat()
                inputs.append(
                    (
                        stat.st_dev,
                        stat.st_ino,
                        stat.st_size,
                        stat.st_mtime_ns,
                        stat.st_ctime_ns,
                    )
                )
        return inputs

    def save_models(self, path, models):
        """Persist fitted model pairs and training-input identity for local replay."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("wb", dir=self.folder, delete=False) as f:
            joblib.dump((self._training_inputs(), self.matched, models), f)
        Path(f.name).replace(path)

    def load_models(self, path):
        """Read fitted pairs from this run and check that their training inputs match."""
        inputs, matched, models = joblib.load(path)
        # Older models describe selection in different words. Compare the actual rows.
        saved_rows = {k: v for k, v in matched.items() if k != "selection"}
        current_rows = {k: v for k, v in self.matched.items() if k != "selection"}
        if inputs != self._training_inputs() or saved_rows != current_rows:
            raise ValueError(f"Training inputs changed for {self.stem}; repeat the fit")
        if any(
            model.get_params().get(key) != value
            for _, model in models.values()
            for key, value in self.settings["model"].items()
        ):
            raise ValueError(
                f"Training model settings changed for {self.stem}; repeat the fit"
            )
        return models

    def evaluate(self, replay=False):
        """Score both fitted sources on the same held-out movie-B samples.

        Parameters
        ----------
        replay : bool
            Reopen fitted models and compare recomputed test probabilities with the
            saved arrays. During initial evaluation, fit matched models for this fold
            or reuse the subject-1 profile models.

        Returns
        -------
        dict
            Fold status, test row count, and AUROC, accuracy and log loss for the
            matched A and B sources and the published full-A anchor. A missing
            matched training class yields a nonestimable status and all test IDs.
        """
        if self.matched["status"] != "estimable":
            result = {
                "status": self.matched["status"],
                "test_ids": self.matched["test_ids"],
            }
            if replay:
                if _read(self.folder / "complete.json") != result:
                    raise ValueError(f"Nonestimable support changed for {self.stem}")
            else:
                _write(self.folder / "complete.json", result)
            return result

        test = self.features("TEST")
        b = self.features("B")
        if not np.array_equal(b[len(b) // 2 :], test):
            raise ValueError(
                f"Test feature rows differ from movie B cache for {self.stem}"
            )
        labels = self.labels("TEST")
        ids = self.matched["test_ids"]
        with np.load(self.reference, allow_pickle=False) as saved:
            if (
                not np.array_equal(saved["y_test"], labels)
                or saved["test_ids"].tolist() != ids
            ):
                raise ValueError(
                    f"Native TEST identifiers or labels differ for {self.stem}"
                )
            anchor = saved["A_native_test"]
        profile_file = self.folder / "profile_models.joblib"
        if profile_file.exists():
            models = self.load_models(profile_file)
            np.testing.assert_allclose(
                self.predict(models["native_full_A_anchor"], test),
                anchor,
                atol=1e-6,
                rtol=0,
            )
        elif replay:
            models = self.load_models(self.folder / "source_models.joblib")
        else:
            models = self.fit_matched()
            self.save_models(self.folder / "source_models.joblib", models)
        probs = {arm: self.predict(models[arm], test) for arm in ARMS[:2]}
        probs["native_full_A_anchor"] = anchor
        result = dict(
            status="complete",
            test_n=len(labels),
            test_exclusions=[],
            scores={arm: scores(labels, probs[arm]) for arm in ARMS},
        )
        prediction_file = self.folder / "predictions.npz"
        report_file = self.folder / "complete.json"
        if replay:
            with np.load(prediction_file, allow_pickle=False) as previous:
                np.testing.assert_array_equal(previous["y"], labels)
                np.testing.assert_array_equal(previous["test_ids"], ids)
                for arm in ARMS:
                    np.testing.assert_array_equal(previous[arm], probs[arm])
            if _read(report_file) != result:
                raise ValueError(f"Stored report differs from replay for {self.stem}")
        else:
            with NamedTemporaryFile("wb", dir=self.folder, delete=False) as f:
                np.savez_compressed(f, y=labels, test_ids=np.asarray(ids), **probs)
            Path(f.name).replace(prediction_file)
            _write(report_file, result)
        return result


def scores(labels, prob):
    """Compute the three native binary metrics in one evaluation fold.

    Parameters
    ----------
    labels, prob : array-like
        Binary labels and positive-class probabilities of shape (n_samples,).

    Returns
    -------
    dict
        AUROC (None when a class is absent), accuracy at a strict 0.5 cutoff and
        natural-log cross-entropy averaged across samples.
    """
    return {
        "auroc": float(roc_auc_score(labels, prob)) if len(set(labels)) == 2 else None,
        "accuracy": float(accuracy_score(labels, prob > 0.5)),
        "cross_entropy": float(log_loss(labels, prob, labels=[0, 1])),
    }


def profile(feature_dir, prediction_dir, output_dir, config=DEFAULT_CONFIG):
    """Select all fold supports and fit the six train-only reference profile models.

    Parameters
    ----------
    feature_dir : path-like
        Directory of native cache arrays and metadata for all 24 fold/tasks.
    prediction_dir : path-like
        Directory of native per-fold NPZs with full-A training probabilities.
    output_dir : path-like
        Writes the support inventory for six participants, timings in seconds and
        the full-A and matched models for the configured profile fold.
    config : path-like
        Participant/movie pairs, tasks, training-sample seed and classifier settings.
    """
    settings = _read(Path(config))
    profile_fold = settings["profile_fold"]
    inventory, timings = {}, {}
    with threadpool_limits(limits=1):
        for subject, trials in settings["fold_trials"].items():
            person = int(subject)
            for trial in trials:
                for task in settings["tasks"]:
                    fold = MovieSourceFold(
                        person,
                        trial,
                        task,
                        feature_dir,
                        prediction_dir,
                        output_dir,
                        settings,
                    )
                    inventory[fold.stem] = fold.matched
        _write(Path(output_dir) / "support_inventory.json", inventory)
        for task in settings["tasks"]:
            start = monotonic()
            fold = MovieSourceFold(
                profile_fold["subject"],
                profile_fold["trial"],
                task,
                feature_dir,
                prediction_dir,
                output_dir,
                settings,
            )
            if fold.matched["status"] != "estimable":
                raise ValueError(
                    f"Insufficient matched classes in profile fold {fold.stem}"
                )
            full_a = fold.fit("A", slice(None))
            pred = fold.predict(full_a, fold.features("A"))
            with np.load(fold.reference, allow_pickle=False) as native:
                np.testing.assert_array_equal(fold.labels("A"), native["y_train"])
                np.testing.assert_allclose(
                    pred, native["A_native_train"], atol=1e-6, rtol=0
                )
            models = fold.fit_matched()
            models["native_full_A_anchor"] = full_a
            fold.save_models(fold.folder / "profile_models.joblib", models)
            timings[task] = monotonic() - start
    _write(
        Path(output_dir) / "profile.json",
        {"train_seconds": timings, "new_fits": 3 * len(timings)},
    )


def compare_sources(
    person, feature_dir, prediction_dir, output_dir, config=DEFAULT_CONFIG
):
    """Evaluate matched training movies in both directions for each participant's two tasks.

    Parameters
    ----------
    person : int
        Native participant ID in {1, 2, 3, 4, 7, 10}.
    feature_dir : path-like
        Directory of native (samples, contacts, STFT time bins, frequency bins) NPYs
        with the same-stem JSON listing contacts, binary labels and raw start samples.
    prediction_dir : path-like
        Native full-A reference probabilities and corresponding identifiers.
    output_dir : path-like
        Per-fold destination for fitted scalers/models, metrics and probability NPZs.
    config : path-like
        The same training protocol used to produce the profile models.
    """
    settings = _read(Path(config))
    person = int(person)
    with threadpool_limits(limits=1):
        for trial in settings["fold_trials"][str(person)]:
            for task in settings["tasks"]:
                fold = MovieSourceFold(
                    person, trial, task, feature_dir, prediction_dir, output_dir, settings
                )
                fold.evaluate()


def summarize(output_dir, feature_dir=None, prediction_dir=None, config=DEFAULT_CONFIG):
    """Replay fitted readouts when inputs are available, then average directions within person.

    Parameters
    ----------
    output_dir : path-like
        Input fold results and destination for summary.json.
    feature_dir, prediction_dir : path-like, optional
        Specify both to replay fitted models on native TEST features and compare
        every saved probability. Omit both to aggregate archived prediction files.
    config : path-like
        The training protocol that identifies the folds and the replay settings.

    Returns
    -------
    dict
        Per-task person-level AUROCs averaged across both target directions, and
        the equal-person source-B minus source-A AUROC differences. The cohort
        estimate is None if any participant lacks an estimable pair.
    """
    if (feature_dir is None) != (prediction_dir is None):
        raise ValueError("Provide both feature_dir and prediction_dir for model replay")
    root = Path(output_dir)
    settings = _read(Path(config))
    people = {}
    for task in settings["tasks"]:
        people[task] = []
        for subject, trials in settings["fold_trials"].items():
            person = int(subject)
            fold_metrics = []
            for trial in trials:
                folder = root / "folds" / f"s{person}_test{trial}_{task}"
                if feature_dir is not None:
                    fold = MovieSourceFold(
                        person, trial, task, feature_dir, prediction_dir, root, settings
                    )
                    with threadpool_limits(limits=1):
                        report = fold.evaluate(replay=True)
                    if report["status"] == "complete":
                        fold_metrics.append(
                            {arm: report["scores"][arm]["auroc"] for arm in ARMS}
                        )
                    continue
                report = _read(folder / "complete.json")
                if report["status"] != "complete":
                    continue
                with np.load(folder / "predictions.npz", allow_pickle=False) as data:
                    fold_metrics.append(
                        {arm: scores(data["y"], data[arm])["auroc"] for arm in ARMS}
                    )
            if len(fold_metrics) != len(trials) or any(
                v is None for row in fold_metrics for v in row.values()
            ):
                people[task].append({"person": person, "status": "nonestimable"})
                continue
            auroc = {arm: float(np.mean([m[arm] for m in fold_metrics])) for arm in ARMS}
            people[task].append(
                {
                    "person": person,
                    "status": "complete",
                    "auroc": auroc,
                    "effect_B_minus_A": auroc["source_B"] - auroc["source_A"],
                }
            )
    effects = {
        task: float(np.mean([p["effect_B_minus_A"] for p in rows]))
        if all(p["status"] == "complete" for p in rows)
        else None
        for task, rows in people.items()
    }
    value = {
        "people": people,
        "equal_person_effects": effects,
        "estimand": "Matched-count source B versus A on unchanged B TEST; movie+recording shift",
    }
    _write(root / "summary.json", value)
    return value
