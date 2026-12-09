"""Known-onset BrainTreebank preprocessing attribution using Neuroprobe CrossSession Lite."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import input_features_spectral as spectral
from . import movie_language as native

OUTPUTS = {
    "normalization": "M03",
    "temporal": "M03_temporal",
    "frequency": "M03_frequency",
    "phase": "M03_phase",
}
METRICS = ("auroc", "accuracy", "cross_entropy")


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _features(dataset, rows, spectrum, folder):
    """Write row-aligned feature blocks as fold-local memory maps."""
    contacts = spectrum.contacts
    folder.mkdir()
    if not rows:
        raise ValueError("The selected fold has no events")
    features = {}
    for index, row in enumerate(rows):
        raw, label = dataset[index]
        if int(label) != row["label"] or tuple(raw.shape) != (len(contacts), 2048):
            raise ValueError(
                "Neuroprobe epoch disagrees with the selected event or electrode set"
            )
        raw = raw.unsqueeze(0)
        kept = spectrum.rereference(raw)
        z = spectrum.complex(kept)[0]
        if index == 0:
            features = {
                key: np.lib.format.open_memmap(
                    folder / f"{key}.npy", "w+", np.float32, (len(rows), *z.shape)
                )
                for key in ("kept", "released", "removed", "real", "imag")
            }
        features["kept"][index] = z.abs().numpy()
        features["real"][index] = z.real.numpy()
        features["imag"][index] = z.imag.numpy()
        for key, voltage in (("released", raw), ("removed", raw - kept)):
            features[key][index] = spectrum.magnitude(voltage)[0].numpy()
    return features


def _fit(train, evaluation, labels, settings):
    classifier = LogisticRegression(**settings).fit(train, labels)
    if list(classifier.classes_) != [0, 1]:
        raise ValueError("Expected binary Neuroprobe labels 0 and 1")
    return classifier, (
        classifier.predict_proba(train)[:, 1],
        classifier.predict_proba(evaluation)[:, 1],
    )


def _matched_predictions(folder, stem, train_rows, eval_rows, split):
    """Retrieve the exact matched-arm reference if the caller supplies a prior fit."""
    events = json.loads(native.saved_fold_events(folder, stem).read_text())
    if events["train"] != train_rows or (split == "test" and events["test"] != eval_rows):
        raise ValueError("Matched-arm reference contains different trial identities")
    donors = {}
    with np.load(folder / "predictions" / f"{stem}.npz", allow_pickle=False) as files:
        for arm in ("A_native", "B_window"):
            train = files[f"{arm}_train"]
            evaluation = files[f"{arm}_test"] if split == "test" else None
            donors[arm] = (train, evaluation)
    return donors


def _save_arm(folder, arm, predictions, rows, split):
    folder.mkdir(parents=True, exist_ok=True)
    train, evaluation = rows
    y_train = np.array([row["label"] for row in train])
    y_eval = np.array([row["label"] for row in evaluation])
    ptr, pev = predictions
    metrics = {
        "train": native.scores(y_train, ptr),
        "evaluation": native.scores(y_eval, pev),
    }
    tmp = folder / f"{arm}.tmp.npz"
    np.savez_compressed(
        tmp,
        train_ids=np.array([r["sample_id"] for r in train]),
        evaluation_ids=np.array([r["sample_id"] for r in evaluation]),
        y_train=y_train,
        y_evaluation=y_eval,
        p_train=ptr,
        p_evaluation=pev,
    )
    tmp.replace(folder / f"{arm}.npz")
    _write_json(
        folder / f"{arm}.json",
        {"arm": arm, "evaluation_split": split, "metrics": metrics},
    )


def _fit_representations(cfg, train, evaluation, rows, stem, split, output, donors):
    stage = "development" if split == "val" else "evaluation"
    labels = np.array([r["label"] for r in rows[0]])
    train_shape = train["kept"].shape
    full_scaler = StandardScaler(copy=False).fit(
        train["kept"].reshape(train_shape[0], -1)
    )
    baseline = None
    baseline_model = None
    for arm, spec in cfg["normalization_arms"].items():
        donor = {"norm_w0_s1": "A_native", "norm_w1_s0": "B_window"}.get(arm)
        if donor in donors and split == "test":
            predictions = donors[donor]
        else:
            xt = spectral.normalization_features(train, spec)
            xe = spectral.normalization_features(evaluation, spec)
            if spec["train_scale"]:
                scaler = StandardScaler(copy=False)
                xt, xe = scaler.fit_transform(xt), scaler.transform(xe)
            model, predictions = _fit(xt, xe, labels, cfg["model"])
            if donor in donors:
                np.testing.assert_allclose(
                    predictions[0], donors[donor][0], atol=1e-5, rtol=0
                )
            if arm == "norm_w0_s1":
                baseline_model = model
            del xt, xe
        if arm == "norm_w0_s1":
            baseline = predictions
        _save_arm(
            output / OUTPUTS["normalization"] / stage / stem,
            arm,
            predictions,
            rows,
            split,
        )

    for domain in ("temporal", "frequency", "phase"):
        folder = output / OUTPUTS[domain] / stage / stem
        if domain == "phase":
            tr_blocks = {
                "magnitude": train["kept"],
                "real": train["real"],
                "imag": train["imag"],
            }
            ev_blocks = {
                "magnitude": evaluation["kept"],
                "real": evaluation["real"],
                "imag": evaluation["imag"],
            }
            phase_scalers = spectral.fit_phase_scalers(tr_blocks)
        for arm in cfg[f"{domain}_arms"]:
            if arm == "full" or (split == "test" and arm in ("joint_sum", "magnitude")):
                predictions = baseline
            elif domain == "phase":
                xt = spectral.phase_features(tr_blocks, phase_scalers, arm)
                xe = spectral.phase_features(ev_blocks, phase_scalers, arm)
                _, predictions = _fit(xt, xe, labels, cfg["model"])
                if arm == "magnitude":
                    np.testing.assert_allclose(
                        predictions[0], baseline[0], atol=1e-5, rtol=0
                    )
                del xt, xe
            else:
                xt = spectral.spectral_component(train["kept"], full_scaler, arm, domain)
                xe = spectral.spectral_component(
                    evaluation["kept"], full_scaler, arm, domain
                )
                if arm == "joint_sum":
                    predictions = (
                        baseline_model.predict_proba(xt)[:, 1],
                        baseline_model.predict_proba(xe)[:, 1],
                    )
                    for p, ref in zip(predictions, baseline, strict=True):
                        np.testing.assert_allclose(p, ref, atol=1e-5, rtol=0)
                else:
                    _, predictions = _fit(xt, xe, labels, cfg["model"])
                del xt, xe
            _save_arm(folder, arm, predictions, rows, split)


def fit_subject(
    subject, split, config, data_dir, output_dir, cache_dir, matched_dir=None
):
    """Fit fixed spectral readouts in the two Neuroprobe Lite movie directions.

    Parameters
    ----------
    subject : int
        One of the six Brain Treebank Lite participant IDs.
    split : {"val", "test"}
        The validation profile uses the participant 1, movie 2 POS fold. Test
        evaluates both movies and both binary tasks.
    config : str or Path
        JSON defining movie folds, the binary classifier and spectral representations.
    data_dir : str or Path
        Directory containing the recordings, transcripts and aligned event tables.
    output_dir, cache_dir : str or Path
        Destination for fold probabilities and metrics, and temporary space for per-
        event STFT arrays.
    matched_dir : str or Path, optional
        Matched-arm predictions with ordered train and test events, used for the train-scaled and
        window-normalized reference arms.
    """
    from .neuroprobe_lite import CrossSessionFold
    from .neuroprobe_lite.features import MovieSpectrum
    from .recordings import read_settings

    cfg = json.loads(Path(config).read_text())
    if split == "val":
        profile = cfg.get("validation_fold")
        if profile is None:  # Older settings used the bundled validation fold.
            bundled = (
                Path(__file__).resolve().parents[2]
                / "settings/configs/brain_treebank/input_features.json"
            )
            profile = json.loads(bundled.read_text())["validation_fold"]
        if subject is not None and int(subject) != profile["subject"]:
            raise ValueError(f"The validation fold uses subject {profile['subject']}")
        subject = profile["subject"]
        folds = [(profile["trial"], profile["task"])]
        if (
            subject not in cfg["subjects"]
            or profile["trial"] not in cfg["fold_trials"].get(str(subject), [])
            or profile["task"] not in cfg["tasks"]
        ):
            raise ValueError("Validation fold must use a configured trial and task")
    elif split == "test":
        subject = int(subject)
        if subject not in cfg["subjects"]:
            raise ValueError("Choose a configured subject")
        folds = [
            (t, task) for t in cfg["fold_trials"][str(subject)] for task in cfg["tasks"]
        ]
    else:
        raise ValueError("Choose the val or test split")
    output, cache = Path(output_dir), Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    spectrum_settings = read_settings(cfg.get("movie_settings"))["analysis"]["spectrum"]
    for trial, task in folds:
        stem = f"s{subject}_test{trial}_{task}"
        fold = CrossSessionFold(
            subject,
            trial,
            task,
            data_dir,
            cache=True,
            selection=cfg.get("neuroprobe_selection"),
        )
        train, evaluation = fold.train, getattr(fold, split)
        spectrum = MovieSpectrum(fold.subject.electrode_labels, spectrum_settings)
        rows = (native.metadata(train), native.metadata(evaluation))
        train_movies, eval_movies = (
            {(r["subject"], r["trial"]) for r in records} for records in rows
        )
        if train_movies & eval_movies:
            raise ValueError(
                "CrossSession train and evaluation must use different movies"
            )
        with TemporaryDirectory(dir=cache, prefix=f"{stem}-") as working:
            try:
                train_features = _features(
                    train, rows[0], spectrum, Path(working) / "train"
                )
                eval_features = _features(
                    evaluation, rows[1], spectrum, Path(working) / split
                )
            finally:
                fold.subject.clear_neural_data_cache()
            donors = (
                _matched_predictions(Path(matched_dir), stem, *rows, split)
                if matched_dir
                else {}
            )
            _fit_representations(
                cfg, train_features, eval_features, rows, stem, split, output, donors
            )
            del train_features, eval_features


def _normalization_contrasts(arms):
    a = {arm: scores["auroc"] for arm, scores in arms.items()}
    effects = {
        "window_norm_effect_without_scaler": a["norm_w1_s0"] - a["norm_w0_s0"],
        "window_norm_effect_with_scaler": a["norm_w1_s1"] - a["norm_w0_s1"],
        "scaler_effect_without_window_norm": a["norm_w0_s1"] - a["norm_w0_s0"],
        "scaler_effect_with_window_norm": a["norm_w1_s1"] - a["norm_w1_s0"],
        "normalization_interaction": a["norm_w1_s1"]
        - a["norm_w1_s0"]
        - a["norm_w0_s1"]
        + a["norm_w0_s0"],
        "stats_addition": a["norm_retained_plus_stats"] - a["norm_w1_s1"],
        "released_minus_laplacian": a["ref_released"] - a["norm_w0_s1"],
        "removed_minus_laplacian": a["ref_removed"] - a["norm_w0_s1"],
        "joint_minus_laplacian": a["ref_kept_plus_removed"] - a["norm_w0_s1"],
    }
    effects["window_norm_main_effect"] = (
        effects["window_norm_effect_without_scaler"]
        + effects["window_norm_effect_with_scaler"]
    ) / 2
    effects["train_scaler_main_effect"] = (
        effects["scaler_effect_without_window_norm"]
        + effects["scaler_effect_with_window_norm"]
    ) / 2
    return effects


def summarize(config, output_dir, summary_dir=None):
    """Compute paired preprocessing effects over the six participants.

    Parameters
    ----------
    config : str or Path
        Experiment JSON defining participant IDs, movie pairs, tasks and
        representation arms.
    output_dir : str or Path
        Directory of per-arm metrics for both held-out movies.
    summary_dir : str or Path, optional
        Destination for participant and cohort reports. Defaults to output_dir. The
        two movie folds contribute equally within each participant.
    """
    cfg = json.loads(Path(config).read_text())
    output = Path(output_dir)
    destination = Path(summary_dir) if summary_dir else output
    for domain, name in OUTPUTS.items():
        arms = cfg[f"{domain}_arms"]
        people = []
        for subject in cfg["subjects"]:
            for task in cfg["tasks"]:
                trials = cfg["fold_trials"][str(subject)]
                folds = []
                for trial in trials:
                    folder = (
                        output / name / "evaluation" / f"s{subject}_test{trial}_{task}"
                    )
                    folds.append(
                        {
                            arm: json.loads((folder / f"{arm}.json").read_text())[
                                "metrics"
                            ]["evaluation"]
                            for arm in arms
                        }
                    )
                mean = {
                    arm: {m: sum(f[arm][m] for f in folds) / len(folds) for m in METRICS}
                    for arm in arms
                }
                record = {
                    "subject": subject,
                    "task": task,
                    "folds": len(folds),
                    "arms": mean,
                }
                if domain == "normalization":
                    record["auroc_contrasts"] = _normalization_contrasts(mean)
                else:
                    baseline = "magnitude" if domain == "phase" else "full"
                    record["effects"] = {
                        f"{arm}_minus_{baseline}": {
                            m: mean[arm][m] - mean[baseline][m] for m in METRICS
                        }
                        for arm in arms
                        if arm != baseline
                    }
                people.append(record)
        cohort = {}
        for task in cfg["tasks"]:
            rows = [p for p in people if p["task"] == task]
            if domain == "normalization":
                cohort[task] = {
                    "n_complete_participants": len(rows),
                    "arms_auroc": {
                        a: float(np.mean([p["arms"][a]["auroc"] for p in rows]))
                        for a in arms
                    },
                    "contrasts_auroc": {
                        k: float(np.mean([p["auroc_contrasts"][k] for p in rows]))
                        for k in rows[0]["auroc_contrasts"]
                    },
                }
            else:
                cohort[task] = {"n_people": len(rows)}
                for key in ("arms", "effects"):
                    cohort[task][key] = {
                        a: {
                            m: sum(p[key][a][m] for p in rows) / len(rows)
                            for m in METRICS
                        }
                        for a in rows[0][key]
                    }
        if domain == "normalization":
            report = {"participant_results": people, "equal_participant_means": cohort}
        else:
            report = {"participants": people, "cohort": cohort}
        _write_json(destination / name / "summary.json", report)
