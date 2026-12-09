"""Ridge retrieval from matched three-second EEG and eye windows in ZuCo normal reading."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .eye_and_eeg import (
    _cache_arrays,
    cosine_rank,
    eeg_features,
    eye_features,
    log,
    sentence_events,
    summarize,
    write_json,
)
from .eye_and_eeg_alignment import recording_rows
from .fixed_window_settings import read_window_settings


def extract(config):
    """Extract aligned EEG and eye summaries on fixed-length sentence displays.

    Parameters
    ----------
    config : dict
        Locations of the ZuCo recordings, clock table, original retained trials
        and output cache. `window_seconds` is measured in seconds from sentence
        onset. Only displays covering the full interval are eligible.

    Returns
    -------
    metadata : list of dict
        Included trials in recording order, with EEG sample bounds.
    eeg : ndarray, shape (n_trials, 128 * (6 + temporal_bins))
        Six channel-wise log power bands and demeaned temporal-bin means.
        Twelve temporal bins give 2,304 features per trial.
    eyes : ndarray, shape (n_trials, 64)
        Gaze, pupil, missingness and event summaries on the same interval.
    rejected : list of dict
        Excluded baseline trials and their reason.
    source_rows : list of dict
        All baseline trial records used to establish coverage.
    """
    destination = Path(config["output"]) / "features"
    destination.mkdir(parents=True, exist_ok=True)
    old = Path(config["original_cache"]) / "features"
    screening = None
    if config.get("recording_settings"):
        screening = json.loads(Path(config["recording_settings"]).read_text()).get(
            "screening"
        )
    rows = recording_rows(
        config["dataset"],
        config["recording_table"],
        config["expected_recordings"],
        screening=screening,
    )
    cohort = config["expected_cohort"]
    metadata, eeg_arrays, eye_arrays, rejected, source_rows = [], [], [], [], []
    for row in rows:
        stem = f"{row['subject']}_{row['run']}"
        cached = destination / f"{stem}.npz"
        info_path = destination / f"{stem}.json"
        originals = json.loads((old / f"{stem}.json").read_text())
        source_rows.extend(originals)
        if config.get("use_saved_features", False):
            info = json.loads(info_path.read_text())
            if info["sampling_hz"] != cohort["sampling_hz"]:
                raise ValueError(
                    f"Cached sampling frequency for {stem} differs from the configured cohort"
                )
            with np.load(cached, allow_pickle=False) as data:
                ex, ey = data["eeg"], data["eyes"]
            if any(
                row["window_seconds"] != config["window_seconds"]
                or row["window_samples"]
                != round(config["window_seconds"] * info["sampling_hz"])
                for row in info["metadata"]
            ):
                raise ValueError(
                    f"Cached features for {stem} used a different window duration"
                )
            expected_features = cohort["eeg_channels"] * (6 + config["temporal_bins"])
            n = len(info["metadata"])
            if ex.shape != (n, expected_features) or ey.shape != (n, 64):
                raise ValueError(
                    f"Cached feature dimensions differ from the configured window for {stem}"
                )
        else:
            eeg = loadmat(row["eeg_file"], variable_names=["EEG"], simplify_cells=True)[
                "EEG"
            ]
            raw = eeg["data"]
            sfreq = float(eeg["srate"])
            if sfreq != cohort["sampling_hz"]:
                raise ValueError(
                    f"Recording sampling frequency for {stem} differs from the configured cohort"
                )
            labels = [str(ch["labels"]) for ch in np.atleast_1d(eeg["chanlocs"])]
            assert raw.shape[0] == len(labels) == cohort["eeg_channels"]
            assert all(
                re.fullmatch(r"E\d+", label) or label in ("Cz", "VREF")
                for label in labels
            )
            length = int(round(config["window_seconds"] * sfreq))
            assert length / sfreq == config["window_seconds"]
            eye = loadmat(row["eye_file"], simplify_cells=True)
            starts, stops = sentence_events(eye)
            clock = row["clock"]
            slope, intercept = (
                clock["slope_eeg_seconds_per_eye_millisecond"],
                clock["offset_eeg_seconds_at_eye_zero"],
            )
            keep, drop, ex, ey = [], [], [], []
            for source in originals:
                trial = source["trial"]
                begin = int(np.ceil((slope * starts[trial] + intercept) * sfreq - 1e-9))
                end = begin + length
                if end / sfreq > slope * stops[trial] + intercept:
                    drop.append(
                        {
                            **source,
                            "reason": f"display_does_not_fully_cover_{config['window_seconds']:g}s_window",
                        }
                    )
                    continue
                if begin < 0 or end > raw.shape[1]:
                    drop.append({**source, "reason": "fixed_window_outside_recording"})
                    continue
                segment = np.array(raw[:, begin:end], dtype=np.float64)
                powers = eeg_features(segment, sfreq)
                segment -= segment.mean(axis=0, keepdims=True)
                segment -= segment.mean(axis=1, keepdims=True)
                temporal = np.stack(
                    [
                        part.mean(axis=1)
                        for part in np.array_split(
                            segment, config["temporal_bins"], axis=1
                        )
                    ],
                    axis=1,
                ).ravel()
                ex.append(np.concatenate([powers, temporal]).astype("float32"))
                eye_begin = (begin / sfreq - intercept) / slope
                eye_end = (end / sfreq - intercept) / slope
                ey.append(eye_features(eye, eye_begin, np.nextafter(eye_end, -np.inf)))
                keep.append(
                    {
                        **source,
                        "window_start_sample": begin,
                        "window_samples": length,
                        "window_seconds": length / sfreq,
                        "full_duration_used_as_predictor": False,
                    }
                )
            ex, ey = np.stack(ex), np.stack(ey)
            assert np.isfinite(ex).all() and np.isfinite(ey).all()
            info = {
                "metadata": keep,
                "excluded": drop,
                "eeg_channel_labels": labels,
                "sampling_hz": sfreq,
            }
            _cache_arrays(cached, eeg=ex, eyes=ey)
            write_json(info_path, info)
            del eeg, raw, eye
        metadata.extend(info["metadata"])
        rejected.extend(info["excluded"])
        eeg_arrays.append(ex)
        eye_arrays.append(ey)
        log(
            f"FIXED features {stem}: retained={len(info['metadata'])} excluded={len(info['excluded'])}"
        )
    return (
        metadata,
        np.concatenate(eeg_arrays),
        np.concatenate(eye_arrays),
        rejected,
        source_rows,
    )


def derangements(metadata, parts, seed):
    """Assign a different-sentence EEG donor to each trial.

    Parameters
    ----------
    metadata : list of dict
        Trial records with subject, run, trial index and normalized sentence key.
    parts : ndarray of str, shape (n_trials,)
        Training, validation or test partition of each sentence.
    seed : int
        Generator seed for circular shifts of local trial-order blocks.

    Returns
    -------
    permutation : ndarray of int, shape (n_trials,)
        Donor row for each recipient within the same participant and partition.
    design : dict
        Singleton run strata merged and number of cross-run donor assignments.
    """
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(metadata))
    outer = {}
    for index, row in enumerate(metadata):
        outer.setdefault((row["subject"], str(parts[index])), {}).setdefault(
            row["run"], []
        ).append(index)
    singleton_merges = []
    for outer_key, runs in outer.items():
        groups = [indices for indices in runs.values() if len(indices) > 1]
        singles = [indices[0] for indices in runs.values() if len(indices) == 1]
        if singles:
            if not groups:
                groups = [singles]
            else:
                groups[0] = groups[0] + singles
            singleton_merges.append(
                {"subject": outer_key[0], "split": outer_key[1], "rows": len(singles)}
            )
        for indices in groups:
            if len(indices) < 2:
                raise ValueError(f"No valid EEG shuffle stratum: {outer_key}")
            ordered = sorted(
                indices, key=lambda i: (metadata[i]["run"], metadata[i]["trial"])
            )
            for block in np.array_split(ordered, max(1, len(ordered) // 6)):
                shifts = rng.permutation(np.arange(1, len(block)))
                for shift in shifts:
                    donor = np.roll(block, int(shift))
                    if all(
                        metadata[i]["sentence_key"] != metadata[j]["sentence_key"]
                        for i, j in zip(block, donor)
                    ):
                        permutation[block] = donor
                        break
                else:
                    raise ValueError("Unable to form different-target EEG derangement")
    assert np.all(permutation != np.arange(len(metadata)))
    assert all(
        metadata[i]["subject"] == metadata[j]["subject"] and parts[i] == parts[j]
        for i, j in enumerate(permutation)
    )
    return permutation, {
        "singleton_run_strata_merged": singleton_merges,
        "cross_run_rows": sum(
            metadata[i]["run"] != metadata[j]["run"] for i, j in enumerate(permutation)
        ),
    }


def fit(features, targets, ids, train, valid, test, val_gallery, test_gallery, alphas):
    """Fit a ridge decoder and rank held-out sentence embeddings.

    Parameters
    ----------
    features : ndarray, shape (n_trials, n_features)
        Trial features for one model arm.
    targets : ndarray, shape (n_sentences, embedding_dim)
        Frozen sentence embeddings. Their mean on the training trials centers
        every target in this fold.
    ids : ndarray of int, shape (n_trials,)
        Target embedding row for each trial.
    train, valid, test : ndarray of int
        Trial rows in each split. Scaling and coefficients use training rows;
        validation chooses alpha by mean retrieval percentile.
    val_gallery, test_gallery : ndarray of int
        Sorted target indices of the respective candidate galleries.
    alphas : sequence of float
        Positive ridge penalties. Tied validation scores select the larger alpha.

    Returns
    -------
    rank, percentile : ndarray, shape (n_test,)
        One-based tie-averaged ranks and corresponding retrieval percentiles.
    credit : dict of ndarray
        Tie-adjusted top-1, top-5, reciprocal-rank and tie-count values per trial.
    selection : dict
        Selected ridge penalty and validation percentile at each penalty.
    query : ndarray, shape (n_test, embedding_dim)
        Predictions from the selected training fit.
    """
    scaler = StandardScaler().fit(features[train])
    x = np.clip(scaler.transform(features), -10, 10)
    center = targets[ids[train]].mean(0)
    y = targets[ids[train]] - center
    search = []
    best = None
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(x[train], y)
        _, percentile, _ = cosine_rank(
            model.predict(x[valid]),
            targets[val_gallery] - center,
            np.searchsorted(val_gallery, ids[valid]),
        )
        candidate = (float(percentile.mean()), alpha)
        search.append(candidate)
        if best is None or candidate > best:
            best = candidate
            best_model = model
    if best is None:
        raise ValueError("At least one ridge alpha is required")
    _, chosen = best
    query = best_model.predict(x[test])
    rank, percentile, credit = cosine_rank(
        query, targets[test_gallery] - center, np.searchsorted(test_gallery, ids[test])
    )
    return (
        rank,
        percentile,
        credit,
        {
            "alpha": chosen,
            "validation_search": [dict(percentile_rank=s, alpha=a) for s, a in search],
        },
        query,
    )


def paired_effect(values, ids, repetitions, seed):
    """Summarize paired trial differences with a sentence-cluster bootstrap.

    Parameters
    ----------
    values : ndarray, shape (n_trials,)
        Trial-level differences in retrieval percentile between matched arms.
    ids : ndarray of int, shape (n_trials,)
        Sentence identifiers shared by repeated presentations.
    repetitions : int
        Number of resamples of unique sentences with replacement.
    seed : int
        Seed for the bootstrap generator.

    Returns
    -------
    dict
        Trial- and equal-sentence-weighted differences and the percentile 95%
        interval conditional on the observed participants and folds.
    """
    grouped = np.asarray([values[ids == target].mean() for target in np.unique(ids)])
    boot = (
        np.random.default_rng(seed)
        .choice(grouped, (repetitions, len(grouped)), replace=True)
        .mean(1)
    )
    return {
        "trial_weighted_delta": float(values.mean()),
        "sentence_weighted_delta": float(grouped.mean()),
        "sentence_cluster_bootstrap_95ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "uncertainty_scope": "Paired sentence resampling conditional on these participants/folds; not participant-population inference",
    }


def evaluate(config, metadata, eeg, eyes, parts, ids, targets, keys, mode):
    """Fit all feature arms on the same trial support and write one mode report.

    Parameters
    ----------
    config : dict
        Ridge grid, training-only EEG PCA dimension, shuffle seeds, bootstrap
        count and results directory.
    metadata : list of dict
        Trial identities and participant/run memberships in feature-row order.
    eeg, eyes : ndarray, shape (n_trials, n_features)
        Fixed-window EEG and eye features in matched rows.
    parts, ids : ndarray, shape (n_trials,)
        Sentence partition names and sentence embedding indices.
    targets : ndarray, shape (300, embedding_dim)
        Frozen sentence embeddings for the original gallery split.
    keys : list of dict
        Sentence keys in embedding-row order, with training, validation or test
        partition. The validation and test galleries retain 30 and 60 items.
    mode : {'within_cohort', 'leave_person_out'}
        Hold out sentence content in both modes. Held-person folds also exclude
        that participant from training and validation.

    Returns
    -------
    None
        Writes per-fold, participant and overall metrics plus matched trial ranks
        to the mode directory under `results`.
    """
    subjects = sorted({row["subject"] for row in metadata})
    subject_array = np.asarray([row["subject"] for row in metadata])
    context = np.column_stack([subject_array == subject for subject in subjects]).astype(
        "float32"
    )
    val_gallery = np.flatnonzero(np.array([key["split"] for key in keys]) == "valid")
    test_gallery = np.flatnonzero(np.array([key["split"] for key in keys]) == "test")
    permutations, shuffle_metadata = {}, {}
    for seed in config["shuffle_seeds"]:
        permutations[seed], shuffle_metadata[str(seed)] = derangements(
            metadata, parts, seed
        )
    target_dir = Path(config["results"]) / mode
    target_dir.mkdir(parents=True, exist_ok=True)
    write_json(target_dir / "config.json", config)
    write_json(target_dir / "sentence_split.json", keys)
    write_json(target_dir / "shuffle_design.json", shuffle_metadata)
    fold_summaries = []
    accumulated = {}
    query_indices = []
    for heldout in [None] if mode == "within_cohort" else subjects:
        training_people = (
            np.ones(len(metadata), bool) if heldout is None else subject_array != heldout
        )
        test_people = (
            np.ones(len(metadata), bool) if heldout is None else subject_array == heldout
        )
        train = np.flatnonzero((parts == "train") & training_people)
        valid = np.flatnonzero((parts == "valid") & training_people)
        test = np.flatnonzero((parts == "test") & test_people)
        assert len(train) > 100 and len(valid) > 10 and len(test) > 0
        assert not set(ids[train]) & set(ids[test])
        if heldout is not None:
            assert heldout not in set(subject_array[train]) | set(subject_array[valid])
        scaler = StandardScaler().fit(eeg[train])
        standardized = np.clip(scaler.transform(eeg), -10, 10)
        pca = PCA(
            n_components=config["pca_components"],
            svd_solver="randomized",
            random_state=config["seed"],
        ).fit(standardized[train])
        reduced = pca.transform(standardized)
        arms = {
            "context": context,
            "context_eyes": np.column_stack([context, eyes]),
            "context_eeg": np.column_stack([context, reduced]),
            "context_eyes_eeg": np.column_stack([context, eyes, reduced]),
        }
        for seed, permutation in permutations.items():
            arms[f"context_eyes_shuffled_eeg_{seed}"] = np.column_stack(
                [context, eyes, reduced[permutation]]
            )
        fold = {
            "heldout_subject": heldout,
            "train_trials": len(train),
            "valid_trials": len(valid),
            "test_trials": len(test),
            "train_subjects": sorted(set(subject_array[train])),
            "pca_variance_retained": float(pca.explained_variance_ratio_.sum()),
            "metrics": {},
        }
        for name, features in arms.items():
            rank, percentile, credit, selection, query = fit(
                features,
                targets,
                ids,
                train,
                valid,
                test,
                val_gallery,
                test_gallery,
                config["alphas"],
            )
            fold["metrics"][name] = {**summarize(rank, percentile, credit), **selection}
            result = accumulated.setdefault(
                name,
                {"rank": [], "percentile": [], "credit": {key: [] for key in credit}},
            )
            result["rank"].append(rank)
            result["percentile"].append(percentile)
            for key, value in credit.items():
                result["credit"][key].append(value)
            log(
                f"RESULT {mode} subject={heldout} {name}: percentile={percentile.mean():.6f} top1={credit['top1'].mean():.6f}"
            )
        query_indices.extend(test.tolist())
        fold_summaries.append(fold)
    test = np.asarray(query_indices)
    metrics = {}
    for name, value in accumulated.items():
        value["rank"] = np.concatenate(value["rank"])
        value["percentile"] = np.concatenate(value["percentile"])
        value["credit"] = {
            key: np.concatenate(array) for key, array in value["credit"].items()
        }
        metrics[name] = summarize(value["rank"], value["percentile"], value["credit"])
    fusion = accumulated["context_eyes_eeg"]["percentile"]
    eyes_score = accumulated["context_eyes"]["percentile"]
    shuffled = np.stack(
        [value["percentile"] for name, value in accumulated.items() if "shuffled" in name]
    )
    by_subject = {}
    for subject in subjects:
        mask = subject_array[test] == subject
        by_subject[subject] = {
            name: summarize(
                value["rank"][mask],
                value["percentile"][mask],
                {key: a[mask] for key, a in value["credit"].items()},
            )
            for name, value in accumulated.items()
        }
        by_subject[subject]["eeg_increment"] = float((fusion - eyes_score)[mask].mean())
        by_subject[subject]["aligned_minus_shuffle"] = float(
            (fusion - shuffled.mean(0))[mask].mean()
        )
    report = {
        "complete": True,
        "experiment": config["experiment"],
        "mode": mode,
        "data": {
            "trials": len(metadata),
            "test_trials": len(test),
            "participants": subjects,
            "test_gallery": len(test_gallery),
            "valid_gallery": len(val_gallery),
            "eeg_features": eeg.shape[1],
            "eye_features": eyes.shape[1],
            "training_test_content_disjoint": True,
            "heldout_person": mode == "leave_person_out",
        },
        "metrics": metrics,
        "folds": fold_summaries,
        "by_subject": by_subject,
        "primary": paired_effect(
            fusion - eyes_score, ids[test], config["bootstrap_replicates"], config["seed"]
        ),
        "alignment_control": paired_effect(
            fusion - shuffled.mean(0),
            ids[test],
            config["bootstrap_replicates"],
            config["seed"],
        ),
        "shuffle_percentile_range": [
            float(shuffled.mean(1).min()),
            float(shuffled.mean(1).max()),
        ],
        "limitations": [
            config["interpretation"],
            "Fixed window removes explicit/full-window duration predictors, not all eye/muscle/physiological information in EEG.",
            "Only exact normalized content is held out: entities/topics and frozen-language-model pretraining overlap are not controlled.",
            f"No-repeat-averaging, {len(test_gallery)}-known-sentence gallery and known sentence onset; not free-form sentence generation.",
            "Within-cohort and leave-person-out evaluations share trials/targets; their comparison is paired descriptive evidence, not independent replication.",
            "All hyperparameter and preprocessing fitting excludes held-person data in leave-person-out; unknown participant indicator has no fitted participant-specific coefficient.",
        ],
    }
    write_json(target_dir / "metrics.json", report)
    with (target_dir / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["subject", "run", "trial", "sentence_key"]
            + [f"{name}_rank" for name in accumulated],
        )
        writer.writeheader()
        for j, index in enumerate(test):
            writer.writerow(
                {
                    **{
                        key: metadata[index][key]
                        for key in ("subject", "run", "trial", "sentence_key")
                    },
                    **{
                        f"{name}_rank": float(value["rank"][j])
                        for name, value in accumulated.items()
                    },
                }
            )
    if not config.get("write_plots", True):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["context", "context_eyes", "context_eeg", "context_eyes_eeg"]
    ax.bar(
        ["Subject context", "+ eyes", "+ EEG", "+ eyes + EEG"],
        [metrics[name]["percentile_rank"] for name in names],
        color=["#999999", "#d49242", "#5791c7", "#456c50"],
    )
    ax.axhline(0.5, color="black", ls="--", lw=1)
    ax.axhspan(
        *report["shuffle_percentile_range"],
        color="red",
        alpha=0.12,
        label="Five matched EEG shuffles",
    )
    ax.set(
        ylim=(0, 1),
        ylabel="Mean retrieval percentile rank",
        title=f"ZuCo fixed {config['window_seconds']:g}-second windows: {mode.replace('_', ' ')}",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(target_dir / "comparison.png", dpi=180)
    plt.close(fig)
    log(f"COMPLETE {mode}: {target_dir}")


def run_fixed_window(config, modes=("within_cohort", "leave_person_out")):
    """Fit the three-second-window experiment on the ZuCo normal-reading cohort.

    Parameters
    ----------
    config : str, Path or dict
        JSON configuration path or its decoded fields. The eye-EEG baseline
        supplies the trial metadata, aligned recording clocks, 210/30/60 split
        of unique sentences and frozen GPT-2 embeddings.
    modes : str or sequence of str
        Select `within_cohort`, `leave_person_out` or both. All requested
        modes share the same extracted EEG and eye features.

    Returns
    -------
    None
        Saves coverage, excluded trials, reusable per-recording features, and
        each requested mode's metrics and ranked test predictions.
    """
    config = read_window_settings(config)
    if isinstance(modes, str):
        modes = (modes,)
    if not modes or any(
        mode not in {"within_cohort", "leave_person_out"} for mode in modes
    ):
        raise ValueError("Choose within_cohort and/or leave_person_out")
    metadata, eeg, eyes, excluded, source = extract(config)
    keys = json.loads(Path(config["sentence_split"]).read_text())
    lookup = {row["sentence_key"]: i for i, row in enumerate(keys)}
    assert list(lookup) == sorted(lookup)
    ids = np.asarray([lookup[row["sentence_key"]] for row in metadata])
    parts = np.asarray([keys[index]["split"] for index in ids])
    with np.load(
        Path(config["original_cache"]) / "gpt2_targets.npz", allow_pickle=False
    ) as cached:
        targets = cached["embeddings"]
        if "texts" in cached and not np.array_equal(
            cached["texts"], [row["text"] for row in keys]
        ):
            raise ValueError("Sentence split and GPT-2 embedding order disagree")
    if (
        len(targets) != len(keys)
        or Counter(row["split"] for row in keys)
        != config["expected_cohort"]["sentences_by_split"]
    ):
        raise ValueError(
            "Sentence targets and split counts do not match the configured cohort"
        )
    coverage = {
        "original_full_window_cases": len(source),
        "retained_fixed_window_cases": len(metadata),
        "excluded": len(excluded),
        "exclusion_reasons": dict(Counter(row["reason"] for row in excluded)),
        "retained_by_split": dict(Counter(parts)),
        "retained_by_subject": dict(Counter(row["subject"] for row in metadata)),
        "retained_unique_sentences_by_split": {
            part: len(set(ids[parts == part])) for part in ("train", "valid", "test")
        },
        "test_sentences_retained_in_all_participants": len(
            set.intersection(
                *[
                    set(
                        row["sentence_key"]
                        for row, part in zip(metadata, parts)
                        if row["subject"] == subject and part == "test"
                    )
                    for subject in sorted({row["subject"] for row in metadata})
                ]
            )
        ),
        "same_cases_for_every_arm": True,
        "display_duration_used_only_for_eligibility": True,
    }
    write_json(Path(config["results"]) / "coverage.json", coverage)
    write_json(Path(config["results"]) / "excluded_trials.json", excluded)
    log(f"COVERAGE {coverage}")
    for mode in modes:
        evaluate(config, metadata, eeg, eyes, parts, ids, targets, keys, mode)
