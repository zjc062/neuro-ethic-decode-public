"""Compare eight EEG waveform representations on the frozen THINGS-EEG2 ridge task."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from experiments.things_eeg2.retrieval import support_overlap
from experiments.things_eeg2.scoring import ImageRetrievalScores

from .. import trials_path
from . import DEFAULT_CONFIG, load_config
from .waveforms import ARMS, antialias_kernel, raw_to_features, shared_scale_transform


def _unit(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def _read_queries(folder, records, split, repeat):
    name = (
        "development_queries.json"
        if split == "development"
        else f"{split}_R{repeat}_queries.json"
    )
    queries = json.loads((folder / "ridge" / name).read_text())
    groups = np.asarray([q["epoch_rows"] for q in queries], dtype=np.int64)
    target = np.asarray([q["target_column"] for q in queries], dtype=np.int64)
    if groups.shape != (800 // repeat, repeat) or len(np.unique(groups)) != 800:
        raise ValueError(f"Expected four distinct trials per image across {name}")
    if np.any(groups < 0) or np.any(groups >= len(records)):
        raise ValueError(f"Out-of-range trial row in {name}")
    if np.any(target < 0) or np.any(target >= 200):
        raise ValueError(f"Out-of-range gallery column in {name}")
    selected = records.iloc[groups.ravel()]
    partition = "dev" if split == "development" else split
    if not (selected.partition == partition).all():
        raise ValueError(f"Trial partition differs from {split}")
    if not np.array_equal(
        selected.query_id.to_numpy().reshape(groups.shape),
        np.asarray([q["trial_ids"] for q in queries]),
    ):
        raise ValueError(f"Trial IDs and row indices disagree in {name}")
    gallery = np.full(200, -1, np.int64)
    image_rows = selected.image_row.to_numpy().reshape(groups.shape)
    gallery[target] = image_rows[:, 0]
    if (
        len(np.unique(gallery)) != 200
        or np.any(gallery < 0)
        or np.any(image_rows != gallery[target, None])
    ):
        raise ValueError(f"Ambiguous image rows in {name}")
    return groups, target, gallery


def _extract(
    cache,
    records,
    rows,
    dataset,
    channels,
    subject,
    reference,
    *,
    filter_settings=None,
    timings=None,
):
    """Stream selected events from raw FIF and cache their eight feature arrays."""
    import mne

    rows = np.unique(rows)
    native_epochs = np.load(reference / "epochs.npy", mmap_mode="r")
    native_features = np.load(reference / "features.npy", mmap_mode="r")
    cache.mkdir()
    arrays = {
        arm: np.lib.format.open_memmap(
            cache / f"{arm}.npy", "w+", np.float32, (len(rows), 1260)
        )
        for arm in ARMS
    }
    kernel = antialias_kernel(filter_settings)
    for (session, split), group in records.iloc[rows].groupby(["session", "split"]):
        tag = {"train": "training", "test": "test"}[split]
        path = dataset / f"sub-{subject:02d}/ses-{session:02d}/raw_eeg_{tag}_raw.fif"
        group = group.sort_values("onset_sample")
        onsets = group.onset_sample.to_numpy(dtype=np.int64)
        load_started = perf_counter()
        with mne.io.read_raw_fif(path, preload=False, verbose="ERROR") as raw:
            picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False, exclude=[])
            if raw.info["sfreq"] != 1000 or [raw.ch_names[i] for i in picks] != channels:
                raise ValueError(
                    f"Recording sample rate or EEG channels changed in {path}"
                )
            events = mne.find_events(raw, stim_channel="STI101", verbose="ERROR")
            codes = dict(zip(events[:, 0] - raw.first_samp, events[:, 2], strict=True))
            if [codes.get(sample) for sample in onsets] != group.stimulus_code.to_list():
                raise ValueError(f"Saved event markers disagree with {path}")
            if onsets[0] < 200 or onsets[-1] + 800 > raw.n_times:
                raise ValueError(f"Incomplete [-200, 800) sample epoch in {path}")
            begin = 0
            while begin < len(onsets):
                end = min(
                    begin + 32, onsets.searchsorted(onsets[begin] + 64000, side="right")
                )
                first = onsets[begin] - 200
                data = raw.get_data(picks=picks, start=first, stop=onsets[end - 1] + 800)
                index = onsets[begin:end, None] - first + np.arange(-200, 800)
                operator_started = perf_counter()
                features, epochs, checks = raw_to_features(
                    data[:, index].transpose(1, 0, 2), kernel
                )
                operator_finished = perf_counter()
                epoch_rows = group.epoch_row.to_numpy()[begin:end]
                if timings is not None:
                    timings.append(
                        {
                            "source": str(path),
                            "first_chunk_for_source": begin == 0,
                            "loader_seconds": operator_started - load_started,
                            "operator_seconds": operator_finished - operator_started,
                            "rows": epoch_rows.tolist(),
                            "reconstruction": checks,
                        }
                    )
                if not (
                    np.array_equal(epochs, native_epochs[epoch_rows])
                    and np.array_equal(features["native"], native_features[epoch_rows])
                ):
                    raise ValueError(
                        f"Native waveform or features differ from the reference at {path}"
                    )
                indices = np.searchsorted(rows, epoch_rows)
                for arm, feature in features.items():
                    arrays[arm][indices] = feature
                begin = end
                load_started = perf_counter()
    return arrays, rows


def _check_native_model(model, mean, scale, xdev, gallery, history, frozen, reference):
    """Check the anchor ridge fit on development examples before scoring held-out data."""
    expected = frozen["development"]
    if model.alpha != expected["chosen_alpha"]:
        raise ValueError("Native preprocessing selected a different ridge penalty")
    for got, old in zip(history, expected["history"], strict=True):
        metrics = old["development_R4"]
        if (got["alpha"], got["top1"], got["top5"]) != (
            old["alpha"],
            metrics["top1"],
            metrics["top5"],
        ):
            raise ValueError(
                "Native development retrieval disagrees with the frozen ridge grid"
            )
    with np.load(reference / "ridge/model.npz") as original:
        if not (
            np.array_equal(mean, original["scaler_mean"])
            and np.array_equal(scale, original["scaler_scale"])
        ):
            raise ValueError("Native FIT scaler differs from the original ridge")
        baseline = xdev @ original["coefficient"].T + original["intercept"]
    predicted = model.predict(xdev)
    np.testing.assert_allclose(predicted, baseline, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        _unit(predicted) @ gallery.T, _unit(baseline) @ gallery.T, rtol=0, atol=1e-6
    )


def _fit_arms(
    arrays,
    rows,
    fit_rows,
    development,
    image_features,
    records,
    alphas,
    dest,
    frozen,
    reference,
):
    groups, target, gallery = development
    fit = np.searchsorted(rows, fit_rows)
    dev = np.searchsorted(rows, groups)
    scale = StandardScaler().fit(arrays["native"][fit]).scale_
    labels = np.asarray(
        image_features[records.image_row.to_numpy()[fit_rows]], np.float64
    )
    models, selection = {}, {}
    dev_gallery = image_features[gallery]
    for arm, array in arrays.items():
        x = array[fit]
        mean = StandardScaler().fit(x).mean_
        x = shared_scale_transform(x, mean, scale).astype(np.float64)
        xdev = shared_scale_transform(array[dev].mean(axis=1), mean, scale)
        best_key = None
        history = []
        for alpha in alphas:
            model = Ridge(alpha=alpha, solver="cholesky").fit(x, labels)
            scores = _unit(model.predict(xdev)) @ dev_gallery.T
            truth = scores[np.arange(len(scores)), target]
            rank = (scores >= truth[:, None]).sum(axis=1)
            top1, top5 = float(np.mean(rank == 1)), float(np.mean(rank <= 5))
            history.append({"alpha": alpha, "top1": top1, "top5": top5})
            key = (top1, top5, alpha)
            if best_key is None or key > best_key:
                best_key = key
                models[arm] = mean, scale, model
        best = models[arm][2]
        if arm == "native":
            _check_native_model(
                best, mean, scale, xdev, dev_gallery, history, frozen, reference
            )
        selection[arm] = {"chosen_alpha": best.alpha, "history": history}
        np.savez(
            dest / f"{arm}.npz",
            arm_mean=mean,
            native_scale=scale,
            coefficient=best.coef_,
            intercept=best.intercept_,
        )
    return models, selection, _unit(labels.mean(axis=0, keepdims=True))


def _check_native_scores(path, scores, target, foil, donor, threshold, old_threshold):
    """Compare cosine scores and each decision to the matched reference queries."""
    columns = np.arange(scores.shape[1])
    present = np.where(columns != foil[:, None], scores, -np.inf)
    present_max = present.max(axis=1)
    absent_max = np.max(np.where(columns != target[:, None], scores, -np.inf), axis=1)
    truth = scores[np.arange(len(scores)), target]
    correct = (truth == present_max) & (
        (present == present_max[:, None]).sum(axis=1) == 1
    )
    with np.load(path) as old:
        for current, key in [
            (target, "target"),
            (foil, "omitted_foil"),
            (donor, "pairing_source"),
            (correct, "present_correct"),
        ]:
            np.testing.assert_array_equal(current, old[key])
        baseline = old["full_scores"]
        np.testing.assert_allclose(scores, baseline, rtol=0, atol=1e-6)
        old_truth = baseline[np.arange(len(target)), target]
        rank = (scores >= truth[:, None]).sum(axis=1)
        old_rank = (baseline >= old_truth[:, None]).sum(axis=1)
        for k in (1, 5):
            if np.sum(rank <= k) != np.sum(old_rank <= k):
                raise ValueError(f"Native top-{k} retrieval differs from {path.name}")
        np.testing.assert_array_equal(
            present_max > threshold, old["present_max"] > old_threshold
        )
        np.testing.assert_array_equal(
            absent_max > threshold, old["absent_max"] > old_threshold
        )


def _score_split(
    split,
    query_sets,
    arrays,
    rows,
    models,
    prior,
    image_features,
    reference,
    dest,
    original_thresholds,
    calibration=None,
):
    results = {arm: {} for arm in ARMS}
    for repeat, (groups, target, gallery) in query_sets.items():
        # Read only the frozen recipient menus and permutation. Scores are recomputed.
        with np.load(
            reference / "ridge" / f"{split}_R{repeat}_pairing_control.npz"
        ) as fixed:
            donor, foil = fixed["pairing_source"], fixed["omitted_foil"]
            if not np.array_equal(fixed["target"], target):
                raise ValueError("Frozen menu disagrees with query metadata")
        if donor.shape != target.shape or not np.array_equal(
            np.sort(donor), np.arange(len(target))
        ):
            raise ValueError("Invalid pairing control permutation")
        if np.any(target[donor] == target):
            raise ValueError("Pairing control assigned a query to its own image")
        gallery_features = image_features[gallery]
        for arm in ARMS:
            mean, scale, model = models[arm]
            values = arrays[arm][np.searchsorted(rows, groups)].mean(axis=1)
            aligned = _unit(model.predict(shared_scale_transform(values, mean, scale)))
            variants = {
                "aligned": aligned,
                "pairing_control": aligned[donor],
                "no_eeg_prior": np.repeat(prior, len(target), axis=0),
            }
            reports = {}
            results[arm][str(repeat)] = reports
            for name, embeddings in variants.items():
                scores = embeddings @ gallery_features.T
                evaluator = ImageRetrievalScores(scores, target, foil)
                if calibration is None:
                    cutoff = evaluator.calibration_threshold()
                    reports[name] = {
                        "threshold": cutoff,
                        "calibration": evaluator.acceptance_metrics(cutoff),
                        "calibration_closed": evaluator.closed_metrics(),
                    }
                else:
                    frozen = calibration[arm][str(repeat)]
                    reports[name] = {
                        **frozen[name],
                        "test": evaluator.acceptance_metrics(frozen[name]["threshold"]),
                        "test_closed": evaluator.closed_metrics(),
                        "test_at_aligned_threshold": evaluator.acceptance_metrics(
                            frozen["aligned"]["threshold"]
                        ),
                    }
                if arm == "native":
                    original = reference / "ridge" / f"{split}_R{repeat}_{name}.npz"
                    source_rows = (
                        donor if name == "pairing_control" else np.arange(len(donor))
                    )
                    _check_native_scores(
                        original,
                        scores,
                        target,
                        foil,
                        source_rows,
                        reports[name]["threshold"],
                        original_thresholds[str(repeat)][name]["threshold"],
                    )
                np.savez(
                    dest / f"{arm}_R{repeat}_{name}.npz",
                    full_scores=scores,
                    target=target,
                    omitted_foil=foil,
                )
    return results


def run_subject(
    subject, dataset, reference, clip_features, output, alphas=None, config=DEFAULT_CONFIG
):
    """Fit the eight preprocessing arms and score held-out image retrieval.

    Parameters
    ----------
    subject : int
        THINGS-EEG2 participant identifier (1 through 10).
    dataset : str or pathlib.Path
        Gifford2022Large download root containing the subject's session FIF files.
    reference : str or pathlib.Path
        Directory of prepared frozen-retrieval participants. Each contains the
        trial table and the ridge experiment's saved query IDs and menus.
    clip_features : str or pathlib.Path
        Float32 unit-normalized image target array of shape (16740, 512), ordered
        by the image row in the reference trial table.
    output : str or pathlib.Path
        Parent directory for participant reports, model parameters and scores.
    alphas : sequence of float
        Ridge penalties compared on development four-repeat retrieval. The
        selected models and calibration thresholds are fixed before test EEG.
        Defaults to the values in the workflow settings.
    config : str or pathlib.Path
        Workflow settings containing the waveform filter and ridge penalty grid.
    """
    settings = load_config(config)
    if alphas is None:
        alphas = settings["ridge_alphas"]
    subject = int(subject)
    folder = Path(reference) / f"sub-{subject:02d}"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = output / folder.name
    if result.exists():
        raise FileExistsError(
            f"Choose a new output directory or read the saved report at {result}"
        )
    records = pd.read_csv(trials_path(folder))
    if (
        set(records.subject) != {subject}
        or not records.query_id.is_unique
        or not np.array_equal(records.epoch_row, np.arange(len(records)))
    ):
        raise ValueError(
            "Trials must follow this participant's unique epoch rows in order"
        )
    fit = records.loc[records.fit_eligible, "epoch_row"].to_numpy()
    if not len(fit) or not (records.iloc[fit].partition == "fit").all():
        raise ValueError("Expected fit-eligible rows to belong to FIT")
    channels = json.loads((folder / "prepared.json").read_text())["channels"]
    img = np.load(clip_features, mmap_mode="r")
    if img.shape != (16740, 512) or len(channels) != 63:
        raise ValueError("Expected 16740 CLIP image targets and 63 EEG channels")
    alphas = tuple(float(alpha) for alpha in alphas)
    if not alphas or any(not np.isfinite(alpha) or alpha <= 0 for alpha in alphas):
        raise ValueError("Ridge penalties must be a nonempty set of positive numbers")
    frozen = json.loads((folder / "ridge/frozen_before_test.json").read_text())
    dev = _read_queries(folder, records, "development", 4)
    cal = {r: _read_queries(folder, records, "calibration", r) for r in (1, 4)}
    if not np.array_equal(np.sort(cal[1][0].ravel()), np.sort(cal[4][0].ravel())):
        raise ValueError("R1 and R4 calibration must use the same trials")
    development_rows = np.concatenate([fit, dev[0].ravel(), cal[4][0].ravel()])
    protected = records.iloc[np.concatenate([dev[0].ravel(), cal[4][0].ravel()])]
    if (
        support_overlap(records.iloc[fit], protected).any()
        or support_overlap(
            records.iloc[dev[0].ravel()], records.iloc[cal[4][0].ravel()]
        ).any()
    ):
        raise ValueError("FIT, DEV and calibration overlap in raw EEG samples")
    with TemporaryDirectory(dir=output) as work:
        work = Path(work)
        dest = work / "results"
        for name in ("models", "calibration", "test"):
            (dest / name).mkdir(parents=True)
        arrays, rows = _extract(
            work / "development",
            records,
            development_rows,
            Path(dataset),
            channels,
            subject,
            folder,
            filter_settings=settings["antialias_filter"],
        )
        models, selection, prior = _fit_arms(
            arrays, rows, fit, dev, img, records, alphas, dest / "models", frozen, folder
        )
        thresholds = _score_split(
            "calibration",
            cal,
            arrays,
            rows,
            models,
            prior,
            img,
            folder,
            dest / "calibration",
            frozen["thresholds"],
        )
        (dest / "frozen_before_test.json").write_text(
            json.dumps(
                {"development": selection, "thresholds": thresholds},
                allow_nan=False,
                indent=2,
            )
            + "\n"
        )
        test = {r: _read_queries(folder, records, "test", r) for r in (1, 4)}
        test_rows = np.sort(test[4][0].ravel())
        if not np.array_equal(np.sort(test[1][0].ravel()), test_rows):
            raise ValueError("R1 and R4 evaluation must use the same trials")
        arrays, rows = _extract(
            work / "test",
            records,
            test_rows,
            Path(dataset),
            channels,
            subject,
            folder,
            filter_settings=settings["antialias_filter"],
        )
        arms = _score_split(
            "test",
            test,
            arrays,
            rows,
            models,
            prior,
            img,
            folder,
            dest / "test",
            frozen["thresholds"],
            thresholds,
        )
        report = {
            "status": "complete",
            "subject": subject,
            "arms": arms,
            "paired_exclusions": 0,
            "queries_per_repeat": {"1": 800, "4": 200},
            "limits": [
                "Matched fixed-learner waveform contrasts on previously inspected test data."
            ],
        }
        (dest / "complete.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )
        dest.rename(result)
