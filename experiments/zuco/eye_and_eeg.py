"""Within-cohort ridge retrieval on aligned eye tracking and 128-channel EEG."""

from __future__ import annotations

import csv
import gc
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.io import loadmat
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .eye_and_eeg_alignment import protocol_settings, recording_rows


def log(message):
    """Print a timestamped feature-extraction or fit message.

    Parameters
    ----------
    message : str
        Progress message.
    """
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), message, flush=True)


def write_json(path, value):
    """Write a scientific result or metadata record atomically.

    Parameters
    ----------
    path : path-like
        Output JSON path.
    value : object
        JSON-compatible scalar, record or list; all numbers must be finite.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def _cache_arrays(path, **arrays):
    """Replace a compressed NumPy cache after all arrays have been written.

    Parameters
    ----------
    path : Path
        Archive destination.
    **arrays : array-like
        Named arrays saved in the NPZ archive.
    """
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
        np.savez_compressed(stream, **arrays)
    Path(stream.name).replace(path)


def normalize(text):
    """Normalize sentence content to its split identity.

    Parameters
    ----------
    text : str
        Original sentence text.

    Returns
    -------
    str
        Lowercase NFKC content with punctuation and whitespace collapsed.
    """
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", str(text)).lower()).strip()


def sentence_events(eye):
    """Find sentence onsets and offsets from the eye tracker’s event stream.

    Parameters
    ----------
    eye : dict
        Released eye-tracking MAT fields, including a timestamp/code event matrix.

    Returns
    -------
    onsets, offsets : tuple of ndarray
        Ordered sentence start (codes 10, 12) and stop (11, 13) times in eye-clock
        milliseconds.
    """
    events = np.asarray(eye["event"], float)
    return events[np.isin(events[:, 1], [10, 12]), 0], events[
        np.isin(events[:, 1], [11, 13]), 0
    ]


def get_contents(subject, root, cache):
    """Load sentence text in the order of the released MATLAB table.

    Parameters
    ----------
    subject : str
        Reader identifier.
    root : Path
        Normal-reading task directory containing Matlabfiles/.
    cache : Path
        Directory for the subject’s ordered text list.

    Returns
    -------
    list of str
        All sentences for this reader in presentation order, before recording exclusions.
    """
    destination = cache / f"{subject}_sentences.json"
    if destination.exists():
        return json.loads(destination.read_text())
    source = root / "Matlabfiles" / f"results{subject}_NR.mat"
    log(f"Extracting released sentence text {subject}: {source}")
    data = loadmat(source, variable_names=["sentenceData"], simplify_cells=True)[
        "sentenceData"
    ]
    content = [str(item["content"]) for item in np.atleast_1d(data)]
    del data
    gc.collect()
    write_json(destination, content)
    return content


def eeg_features(segment, sfreq):
    """Compute six bands of common-average-referenced EEG log power.

    Parameters
    ----------
    segment : ndarray of shape (128, n_samples)
        Continuous EEG from one sentence interval. A float64 input can be re-referenced in
        place.
    sfreq : float
        EEG sampling frequency in Hz.

    Returns
    -------
    ndarray of shape (768,)
        Float32 features ordered by frequency band, then channel. Bands in Hz are [1,4),
        [4,8), [8,13), [13,30), [30,45) and [45,80).
    """
    segment = np.asarray(segment, dtype=np.float64)
    if not np.isfinite(segment).all():
        raise ValueError("Nonfinite EEG")
    segment -= segment.mean(axis=0, keepdims=True)
    freq, power = welch(
        segment,
        fs=sfreq,
        nperseg=min(int(2 * sfreq), segment.shape[1]),
        noverlap=None,
        detrend="constant",
        axis=-1,
    )
    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (45, 80)]
    return np.concatenate(
        [
            np.log10(np.maximum(power[:, (freq >= lo) & (freq < hi)].mean(axis=1), 1e-20))
            for lo, hi in bands
        ]
    ).astype("float32")


def eye_features(eye, start, stop):
    """Summarize gaze, pupil size and events over an observed sentence interval.

    Parameters
    ----------
    eye : dict
        Released eye-tracking data, column names and eye-event arrays.
    start, stop : float
        Inclusive limits in eye-clock milliseconds.

    Returns
    -------
    ndarray of shape (64,)
        Float32 validity, mean and SD of gaze/pupil globally and in eight bins, and count,
        total and mean duration (seconds) of fixations, saccades and blinks.
    """
    sample = np.asarray(eye["data"], float)
    cols = list(eye["colheader"])
    window = sample[
        (sample[:, cols.index("TIME")] >= start) & (sample[:, cols.index("TIME")] <= stop)
    ]
    channels = [cols.index(name) for name in ("L_GAZE_X", "L_GAZE_Y", "L_AREA")]
    values = window[:, channels].copy()
    good = (
        np.isfinite(values).all(axis=1)
        & (values[:, :2] != -32768).all(axis=1)
        & (values[:, 2] > 0)
    )
    output = [good.mean() if len(good) else 0.0]
    values[~good] = np.nan
    # Global distribution and 8 duration-normalized time bins: gaze, pupil, missingness.
    for part in [values] + list(np.array_split(values, 8)):
        for index in range(3):
            valid = part[:, index][np.isfinite(part[:, index])]
            output.extend(
                [float(np.mean(valid)), float(np.std(valid))]
                if len(valid)
                else [0.0, 0.0]
            )
    for name in ("fixations", "saccades", "blinks"):
        item = eye["eyeevent"][name]
        names = list(item["colheader"])
        events = np.atleast_2d(np.asarray(item["data"], float))
        if not events.size:
            output.extend([0.0, 0.0, 0.0])
            continue
        begins, ends = (
            events[:, names.index("latency")],
            events[:, names.index("endtime")],
        )
        valid = (
            np.isfinite(begins)
            & np.isfinite(ends)
            & (ends > begins)
            & (begins >= start)
            & (ends <= stop)
        )
        durations = (ends - begins)[valid] / 1000
        output.extend(
            [
                float(len(durations)),
                float(durations.sum()),
                float(durations.mean()) if len(durations) else 0.0,
            ]
        )
    return np.asarray(output, "float32")


def extract(config, output):
    """Align raw eye and EEG recordings and form one feature row per retained trial.

    Parameters
    ----------
    config : dict
        Dataset root, recording table path and expected number of screened recordings.
    output : Path
        Location of the per-recording feature and trial metadata cache.

    Returns
    -------
    metadata : list of dict
        Ordered records containing subject, run, trial, original and normalized text, and
        display duration in seconds.
    eeg, eyes : tuple of ndarray
        Float32 feature matrices of shape (n_trials, 768) and (n_trials, 64) in metadata
        order.
    """
    records = recording_rows(
        config["dataset"],
        config["recording_table"],
        config["expected_recordings"],
        config.get("screening"),
    )
    cache = output / "features"
    cache.mkdir(parents=True, exist_ok=True)
    all_metadata, all_eeg, all_eye = [], [], []
    for subject in sorted({row["subject"] for row in records}):
        selected = [row for row in records if row["subject"] == subject]
        taskroot = Path(selected[0]["eeg_file"]).parents[2]
        # The released sentence table concatenates all ET runs, including excluded runs.
        text_by_run = {}
        if any(
            not (cache / f"{subject}_{r['run']}{ext}").is_file()
            for r in selected
            for ext in (".npz", ".json")
        ):
            contents = get_contents(subject, taskroot, cache)
            index = 0
            for eye_path in sorted(
                (taskroot / "Rawdata" / subject).glob(f"{subject}_NR*_ET.mat")
            ):
                events = loadmat(eye_path, variable_names=["event"], simplify_cells=True)
                onsets, offsets = sentence_events(events)
                if len(onsets) != len(offsets):
                    raise ValueError(f"Mismatched sentence triggers in {eye_path}")
                text_by_run[eye_path.stem.split("_")[1]] = contents[
                    index : index + len(onsets)
                ]
                index += len(onsets)
            if index != len(contents):
                raise ValueError(f"Sentence table and eye events disagree for {subject}")
        for row in selected:
            destination = cache / f"{subject}_{row['run']}.npz"
            metadata_path = destination.with_suffix(".json")
            if destination.exists() and metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                with np.load(destination, allow_pickle=False) as arrays:
                    eeg_x, eye_x = arrays["eeg"], arrays["eye"]
            else:
                eeg = loadmat(
                    row["eeg_file"], variable_names=["EEG"], simplify_cells=True
                )["EEG"]
                raw = eeg["data"]
                sfreq = float(eeg["srate"])
                labels = [str(ch["labels"]) for ch in np.atleast_1d(eeg["chanlocs"])]
                assert raw.shape[0] == 128 and len(labels) == 128, (
                    "Unexpected appended auxiliary channels"
                )
                assert all(
                    re.fullmatch(r"E\d+", label) or label in ("Cz", "VREF")
                    for label in labels
                ), labels
                eye = loadmat(row["eye_file"], simplify_cells=True)
                onsets, offsets = sentence_events(eye)
                text = text_by_run[row["run"]]
                assert len(onsets) == len(text)
                clock = row["clock"]
                slope, intercept = (
                    clock["slope_eeg_seconds_per_eye_millisecond"],
                    clock["offset_eeg_seconds_at_eye_zero"],
                )
                metadata, eeg_x, eye_x = [], [], []
                for trial, (start, stop, target) in enumerate(zip(onsets, offsets, text)):
                    begin = int(round((slope * start + intercept) * sfreq))
                    end = int(round((slope * stop + intercept) * sfreq))
                    if begin < 0 or end > raw.shape[1] or end - begin < sfreq:
                        log(
                            f"Excluding out-of-bounds/short sentence {subject}/{row['run']}/{trial}"
                        )
                        continue
                    eeg_x.append(eeg_features(raw[:, begin:end], sfreq))
                    eye_x.append(eye_features(eye, start, stop))
                    metadata.append(
                        dict(
                            subject=subject,
                            run=row["run"],
                            trial=trial,
                            text=target,
                            sentence_key=normalize(target),
                            duration=(stop - start) / 1000,
                        )
                    )
                eeg_x, eye_x = np.stack(eeg_x), np.stack(eye_x)
                _cache_arrays(destination, eeg=eeg_x, eye=eye_x)
                write_json(metadata_path, metadata)
                del raw, eeg, eye
                gc.collect()
                log(f"Extracted {subject}/{row['run']}: {len(metadata)} trials")
            all_metadata.extend(metadata)
            all_eeg.append(eeg_x)
            all_eye.append(eye_x)
    return all_metadata, np.concatenate(all_eeg), np.concatenate(all_eye)


def embed_targets(texts, output, checkpoint, target_embeddings=None):
    """Embed sentences using the configured frozen language-model layer.

    Parameters
    ----------
    texts : list of str
        Sentences in the gallery order shared by all participants.
    output : Path
        Directory for cached target vectors and the corresponding text order.
    checkpoint : str
        Local model directory or model ID already available in the Hugging Face cache.
    target_embeddings : dict
        Hidden layer index and token limit used for each sentence.

    Returns
    -------
    ndarray of shape (n_sentences, hidden_size)
        Attention-mask-weighted means of contextual token states; 768 features for GPT-2
        base.
    """
    if target_embeddings is None:
        target_embeddings = protocol_settings()["target_embeddings"]
    layer, limit = target_embeddings["hidden_layer"], target_embeddings["max_tokens"]
    path = output / "gpt2_targets.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as cached:
            if ("hidden_layer" in cached) != ("max_tokens" in cached):
                raise ValueError(f"Incomplete target embedding settings in {path}")
            if "hidden_layer" in cached:
                saved_protocol = {
                    "hidden_layer": int(cached["hidden_layer"]),
                    "max_tokens": int(cached["max_tokens"]),
                }
            else:
                saved_protocol = protocol_settings("archived_eye_and_eeg.json")[
                    "target_embeddings"
                ]
            if (
                "texts" in cached
                and "checkpoint" in cached
                and np.array_equal(cached["texts"], texts)
                and str(cached["checkpoint"]) == checkpoint
                and saved_protocol == target_embeddings
            ):
                return cached["embeddings"]
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(checkpoint, local_files_only=True).eval()
    encoded = []
    with torch.inference_mode():
        for begin in range(0, len(texts), 8):
            inputs = tokenizer(
                texts[begin : begin + 8],
                padding=True,
                truncation=True,
                max_length=limit,
                return_tensors="pt",
            )
            states = model(**inputs, output_hidden_states=True).hidden_states[layer]
            mask = inputs["attention_mask"].unsqueeze(-1)
            encoded.append(((states * mask).sum(1) / mask.sum(1)).numpy())
            if begin % 64 == 0:
                log(f"Frozen GPT-2 targets {begin}/{len(texts)}")
    embeddings = np.concatenate(encoded)
    _cache_arrays(
        path,
        embeddings=embeddings,
        texts=np.asarray(texts),
        checkpoint=checkpoint,
        hidden_layer=layer,
        max_tokens=limit,
    )
    return embeddings


def cosine_rank(predictions, targets, labels):
    """Rank the target in a split-specific candidate gallery by cosine similarity.

    Parameters
    ----------
    predictions : ndarray of shape (n_trials, n_features)
        Predicted sentence vectors.
    targets : ndarray of shape (n_candidates, n_features)
        Candidate vectors in gallery order.
    labels : ndarray of shape (n_trials,)
        Zero-based target column for each trial.

    Returns
    -------
    rank, percentile : tuple of ndarray
        One-based midrank and fractional percentile (1 is best) per trial.
    credit : dict of ndarray
        Per-trial top-1, top-5, reciprocal-rank and tie-size contributions under uniform
        tie ordering.
    """
    p = predictions / np.maximum(
        np.linalg.norm(predictions, axis=1, keepdims=True), 1e-12
    )
    t = targets / np.maximum(np.linalg.norm(targets, axis=1, keepdims=True), 1e-12)
    score = p @ t.T
    truth = score[np.arange(len(score)), labels]
    # Midrank gives exact chance expectation even for ties (e.g. context-only).
    better = (score > truth[:, None] + 1e-10).sum(1)
    tied = (np.abs(score - truth[:, None]) <= 1e-10).sum(1)
    rank = 1 + better + 0.5 * (tied - 1)
    harmonic = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, len(targets) + 1))])
    credit = {
        "top1": np.clip((1 - better) / tied, 0, 1),
        "top5": np.clip((5 - better) / tied, 0, 1),
        "mrr": (harmonic[better + tied] - harmonic[better]) / tied,
        "tied_candidate_count": tied,
    }
    return rank, 1 - (rank - 1) / max(1, len(targets) - 1), credit


def summarize(rank, percentile, credit):
    """Aggregate trialwise retrieval contributions over the supplied subset.

    Parameters
    ----------
    rank, percentile : ndarray
        One-dimensional midrank and percentile arrays from cosine_rank.
    credit : dict of ndarray
        Trialwise retrieval contributions sliced to the same rows.

    Returns
    -------
    dict
        Query count and mean performance, including the fraction of ties.
    """
    return dict(
        n=len(rank),
        top1=float(credit["top1"].mean()),
        top5=float(credit["top5"].mean()),
        mrr=float(credit["mrr"].mean()),
        percentile_rank=float(percentile.mean()),
        fraction_with_tied_candidates=float(np.mean(credit["tied_candidate_count"] > 1)),
    )


def matched_permutation(metadata, split, seed):
    """Assign each trial a different-sentence EEG donor matched on recording and timing.

    Parameters
    ----------
    metadata : list of dict
        One record per trial with subject, run, duration and sentence_key.
    split : sequence of str
        Train, validation or test assignment for every trial.
    seed : int
        Seed for circular shifts within adjacent-duration blocks.

    Returns
    -------
    ndarray of int
        Donor row for every recipient, restricted to the same subject, run and partition.
    """
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(metadata))
    groups = {}
    for i, (row, part) in enumerate(zip(metadata, split)):
        groups.setdefault((row["subject"], row["run"], part), []).append(i)
    for key, indices in groups.items():
        if len(indices) < 2:
            raise ValueError(f"Shuffle stratum too small {key}")
        ordered = sorted(indices, key=lambda i: metadata[i]["duration"])
        # Roughly six adjacent-duration trials per group (2-11); no fixed points.
        blocks = np.array_split(ordered, max(1, len(ordered) // 6))
        for block in blocks:
            shift = int(rng.integers(1, len(block)))
            permutation[block] = np.roll(block, shift)
    assert np.all(permutation != np.arange(len(metadata)))
    assert all(
        metadata[i]["sentence_key"] != metadata[j]["sentence_key"]
        for i, j in enumerate(permutation)
    )
    return permutation


def fit_arm(features, y, ids, split, targets, config):
    """Tune a ridge decoder on held-out validation content and refit for testing.

    Parameters
    ----------
    features : ndarray of shape (n_trials, n_predictors)
        The context and optional eye/EEG predictors for one arm.
    y : ndarray of shape (n_trials, n_target_features)
        Target vector for each trial.
    ids, split : ndarray of shape (n_trials,)
        Global sentence indices and train/valid/test labels.
    targets : ndarray of shape (n_sentences, n_target_features)
        Global sentence gallery. Each evaluated split uses its own candidates.
    config : dict
        Ridge penalty grid in alphas.

    Returns
    -------
    rank, percentile, credit, selected : tuple
        Held-out trial metrics and the validation-selected penalty. Final scaling, target
        centering and ridge fit use train plus validation rows.
    """
    train, valid, test = (
        np.flatnonzero(split == part) for part in ("train", "valid", "test")
    )
    scaler = StandardScaler().fit(features[train])
    x = np.clip(scaler.transform(features), -10, 10)
    center = y[train].mean(0)
    gallery_ids = np.unique(ids[valid])
    gallery = targets[gallery_ids] - center
    val_labels = np.searchsorted(gallery_ids, ids[valid])
    candidates = []
    for alpha in config["alphas"]:
        model = Ridge(alpha=alpha).fit(x[train], y[train] - center)
        _, percentile, _ = cosine_rank(model.predict(x[valid]), gallery, val_labels)
        candidates.append((float(percentile.mean()), alpha))
    _, alpha = max(candidates, key=lambda item: (item[0], item[1]))
    combined = np.concatenate([train, valid])
    scaler = StandardScaler().fit(features[combined])
    x = np.clip(scaler.transform(features), -10, 10)
    center = y[combined].mean(0)
    model = Ridge(alpha=alpha).fit(x[combined], y[combined] - center)
    gallery_ids = np.unique(ids[test])
    labels = np.searchsorted(gallery_ids, ids[test])
    rank, percentile, credit = cosine_rank(
        model.predict(x[test]), targets[gallery_ids] - center, labels
    )
    return (
        rank,
        percentile,
        credit,
        dict(
            alpha=alpha,
            validation_search=[dict(percentile_rank=v, alpha=a) for v, a in candidates],
        ),
    )


def fit(config, condition):
    """Fit the within-cohort sentence-retrieval arms and evaluate the held-out content.

    Parameters
    ----------
    config : path-like
        Experiment JSON defining input/cache/output paths, penalty grid, training-only EEG
        PCA, shuffle seeds and bootstrap settings.
    condition : str
        with_duration or without_duration; both use the same globally disjoint content
        split and full sentence intervals.

    Returns
    -------
    dict
        Arm and participant metrics for the held-out trials, bootstrap intervals over
        sentences, and cohort counts. Also writes split assignments and trial ranks to the
        configured results directory.
    """
    settings = json.loads(Path(config).read_text())
    defaults = protocol_settings()
    for name in ("screening", "sentence_split", "target_embeddings"):
        settings.setdefault(name, defaults[name])
    conditions = settings.pop("conditions")
    config = {**settings, **conditions[condition], "experiment": condition}
    output, results = Path(config["output"]), Path(config["results"])
    output.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "config.json", config)
    feature_cache = Path(config.get("feature_cache", output))
    metadata, eeg, eyes = extract(config, feature_cache)
    keys = sorted({row["sentence_key"] for row in metadata})
    texts = {row["sentence_key"]: row["text"] for row in metadata}
    targets = embed_targets(
        [texts[key] for key in keys],
        feature_cache,
        config["checkpoint"],
        config["target_embeddings"],
    )
    lookup = {key: i for i, key in enumerate(keys)}
    ids = np.asarray([lookup[row["sentence_key"]] for row in metadata])
    rng = np.random.default_rng(config["seed"])
    order = rng.permutation(len(keys))
    proportions = config["sentence_split"]
    ntest = round(len(keys) * proportions["test_fraction"])
    nvalid = round(len(keys) * proportions["validation_fraction"])
    if min(ntest, nvalid, len(keys) - ntest - nvalid) < 1:
        raise ValueError("The sentence split needs at least one target in each partition")
    parts = np.full(len(keys), "train", dtype="<U5")
    parts[order[:ntest]], parts[order[ntest : ntest + nvalid]] = "test", "valid"
    split = parts[ids]
    write_json(
        results / "sentence_split.json",
        [
            dict(sentence_key=key, text=texts[key], split=part)
            for key, part in zip(keys, parts)
        ],
    )
    subjects = sorted({row["subject"] for row in metadata})
    include_duration = config.get("context_duration", True)
    context = np.zeros(
        (len(metadata), len(subjects) + int(include_duration)), dtype="float32"
    )
    for i, row in enumerate(metadata):
        context[i, subjects.index(row["subject"])] = 1
        if include_duration:
            context[i, -1] = np.log(row["duration"])
    train = split == "train"
    # Dimensionality reduction learns only TRAIN EEG, never validation/test EEG.
    eeg_scaler = StandardScaler().fit(eeg[train])
    eeg_z = np.clip(eeg_scaler.transform(eeg), -10, 10)
    pca = PCA(n_components=config["eeg_pca_components"], random_state=config["seed"]).fit(
        eeg_z[train]
    )
    eeg_reduced = pca.transform(eeg_z)
    arms = {
        "context": context,
        "context_eyes": np.column_stack([context, eyes]),
        "context_eeg": np.column_stack([context, eeg_reduced]),
        "context_eyes_eeg": np.column_stack([context, eyes, eeg_reduced]),
    }
    permutations = {}
    for seed in config["shuffle_seeds"]:
        permutation = matched_permutation(metadata, split, seed)
        permutations[str(seed)] = permutation.tolist()
        arms[f"context_eyes_shuffled_eeg_{seed}"] = np.column_stack(
            [context, eyes, eeg_reduced[permutation]]
        )
    write_json(output / "shuffle_permutations.json", permutations)
    test = np.flatnonzero(split == "test")
    metrics, ranks, percentiles, topk_credits = {}, {}, {}, {}
    for name, x in arms.items():
        rank, percentile, credit, selected = fit_arm(
            x, targets[ids], ids, split, targets, config
        )
        ranks[name], percentiles[name] = rank, percentile
        topk_credits[name] = credit
        metrics[name] = {**summarize(rank, percentile, credit), **selected}
        log(f"RESULT {name}: {metrics[name]}")
    delta = percentiles["context_eyes_eeg"] - percentiles["context_eyes"]
    test_ids = ids[test]
    sentence_delta = np.array([delta[test_ids == i].mean() for i in np.unique(test_ids)])
    boot = (
        np.random.default_rng(config["seed"])
        .choice(
            sentence_delta,
            (config["bootstrap_replicates"], len(sentence_delta)),
            replace=True,
        )
        .mean(1)
    )
    shuffled_percentiles = np.stack(
        [percentiles[name] for name in arms if "shuffled" in name]
    )
    alignment_delta = percentiles["context_eyes_eeg"] - shuffled_percentiles.mean(0)
    alignment_sentence_delta = np.array(
        [alignment_delta[test_ids == i].mean() for i in np.unique(test_ids)]
    )
    alignment_boot = (
        np.random.default_rng(config["seed"])
        .choice(
            alignment_sentence_delta,
            (config["bootstrap_replicates"], len(alignment_sentence_delta)),
            replace=True,
        )
        .mean(1)
    )
    by_subject = {}
    for subject in subjects:
        mask = np.asarray([metadata[i]["subject"] == subject for i in test])
        by_subject[subject] = {
            name: summarize(
                ranks[name][mask],
                percentiles[name][mask],
                {key: value[mask] for key, value in topk_credits[name].items()},
            )
            for name in arms
        }
        by_subject[subject]["eeg_increment_percentile_rank"] = float(delta[mask].mean())
        by_subject[subject]["aligned_vs_mean_shuffle_percentile_rank"] = float(
            alignment_delta[mask].mean()
        )
    report = dict(
        experiment=config["experiment"],
        complete=True,
        data=dict(
            recordings=config["expected_recordings"],
            trials=len(metadata),
            subjects=subjects,
            unique_sentences=len(keys),
            split_sentences=dict(Counter(parts)),
            split_trials=dict(Counter(split)),
            candidate_gallery_size=len(np.unique(test_ids)),
            eeg_features=eeg.shape[1],
            eye_features=eyes.shape[1],
            pca_variance_retained=float(pca.explained_variance_ratio_.sum()),
        ),
        metrics=metrics,
        by_subject=by_subject,
        primary=dict(
            contrast="context_eyes_eeg minus context_eyes",
            trial_weighted_delta=float(delta.mean()),
            sentence_weighted_delta=float(sentence_delta.mean()),
            sentence_cluster_bootstrap_95ci=np.quantile(boot, [0.025, 0.975]).tolist(),
            uncertainty_scope="Descriptive held-out sentence resampling within these participants, not new-participant population inference",
        ),
        alignment_control=dict(
            contrast="context_eyes_eeg minus mean of five matched-shuffled EEG arms",
            trial_weighted_delta=float(alignment_delta.mean()),
            sentence_weighted_delta=float(alignment_sentence_delta.mean()),
            sentence_cluster_bootstrap_95ci=np.quantile(
                alignment_boot, [0.025, 0.975]
            ).tolist(),
            shuffle_percentile_rank_range=[
                float(shuffled_percentiles.mean(1).min()),
                float(shuffled_percentiles.mean(1).max()),
            ],
            uncertainty_scope="Descriptive paired sentence resampling conditional on these same participants; not participant-population inference",
            matching="Derangement within participant/run/train-valid-test partition and adjacent-duration groups; no fixed points or same-target swaps",
        ),
        scoring=dict(
            tie_policy="Midrank percentile; top-k and MRR use exact expectation under uniform random ordering of tied candidates",
            chance_percentile_rank=0.5,
            chance_top1=1 / len(np.unique(test_ids)),
            chance_top5=5 / len(np.unique(test_ids)),
        ),
        limitations=[
            config["interpretation"],
            config["access"],
            "Raw EEG log-bandpower features can retain ocular/muscle/physiological artifacts; eye summaries do not exhaust nuisance information.",
            "Content split is exact normalized sentence disjoint, not entity/topic/story disjoint; fixed presentation order and slow drift can remain confounds.",
            "Frozen GPT-2 pretraining overlap is unknown; target embeddings are not generated sentence reconstructions.",
            "Five matched EEG shuffle draws are exploratory controls, not a calibrated conditional randomization test.",
            "Validation selects ridge alpha; this initial exploratory design and single content split are not a final preregistered result.",
        ],
    )
    write_json(results / "metrics.json", report)
    with (results / "test_predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["subject", "run", "trial", "sentence_key"]
            + [f"{name}_rank" for name in arms],
        )
        writer.writeheader()
        for j, i in enumerate(test):
            writer.writerow(
                {
                    **{
                        key: metadata[i][key]
                        for key in ("subject", "run", "trial", "sentence_key")
                    },
                    **{f"{name}_rank": float(ranks[name][j]) for name in arms},
                }
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    names = list(arms)[:4]
    ax[0].bar(
        ["Context", "+ eyes", "+ EEG", "+ eyes + EEG"],
        [metrics[name]["percentile_rank"] for name in names],
        color=["#999999", "#e6a84a", "#5791c7", "#456c50"],
    )
    ax[0].axhline(0.5, color="black", ls="--", lw=1, label="chance rank expectation")
    shuffle = [metrics[name]["percentile_rank"] for name in arms if "shuffled" in name]
    ax[0].axhspan(
        min(shuffle),
        max(shuffle),
        color="red",
        alpha=0.12,
        label="5 matched EEG shuffles",
    )
    ax[0].set(
        ylabel="Mean retrieval percentile rank (higher better)",
        ylim=(0, 1),
        title="New-content / known-participant baseline",
    )
    ax[0].legend(fontsize=8)
    ax[1].scatter(
        [by_subject[s]["eeg_increment_percentile_rank"] for s in subjects], subjects
    )
    ax[1].axvline(0, color="black", lw=1)
    ax[1].set(
        xlabel="Adding EEG beyond eyes + context", title="Paired participant effects"
    )
    fig.tight_layout()
    fig.savefig(results / "retrieval_comparison.png", dpi=180)
    plt.close(fig)
    return report
