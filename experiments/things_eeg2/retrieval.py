"""THINGS-EEG2: prepare leakage-separated images and EEG epochs, fit ridge, score retrieval."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from . import (
    archived_checkpoints_match,
    current_config_paths,
    feature_images_path,
    published_selection_key,
    stimulus_splits_path,
    trials_path,
)


def read_json(path: str | Path):
    """Read a UTF-8 JSON document from a path relative to the working directory."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_retrieval_config(config: str | Path | dict) -> dict:
    """Accept retrieval settings as a JSON path or an already loaded mapping."""
    return config if isinstance(config, dict) else read_json(config)


def retrieval_training_settings(config: str | Path | dict | None) -> dict:
    """Read training and summary settings separately from archived EEG preparation records."""
    if config is None:
        config = (
            Path(__file__).resolve().parents[2]
            / "settings/configs/things_eeg2/retrieval_training.json"
        )
    return load_retrieval_config(config)


def same_retrieval_config(saved: dict | None, current: dict) -> bool:
    """Check the complete settings, accepting equivalent archived config paths."""
    return saved == current or (
        isinstance(saved, dict)
        and archived_checkpoints_match(saved, current)
        and current_config_paths(saved) == current_config_paths(current)
    )


def emit(value):
    """Write one progress record as a line of JSON."""
    print(json.dumps(value, default=str), flush=True)


def save_json(path, value):
    """Write a JSON artifact and atomically replace its previous contents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, indent=2, default=str, allow_nan=False)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        stream.write(serialized + "\n")
    Path(stream.name).replace(path)


digest = published_selection_key


def unit(x):
    """Normalize each embedding to unit length along its last axis.

    Parameters
    ----------
    x : array-like
        Embeddings with feature dimensions on the last axis.

    Returns
    -------
    numpy.ndarray
        Float32 vectors of the same shape. Zero vectors remain zero.
    """
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def paths(config, subject):
    """Create and return the artifact and result directories for one participant."""
    scratch = Path(config["scratch"]) / f"sub-{subject:02d}"
    results = Path(config["results"]) / f"sub-{subject:02d}"
    scratch.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    return scratch, results


def load_stimuli(config):
    """Assign CLIP stimulus rows to the fixed THINGS concept splits.

    Parameters
    ----------
    config : dict
        CLIP feature directory, seed and fit/development/calibration concept counts.

    Returns
    -------
    pandas.DataFrame
        One row per image, including its target feature row, concept, partition
        and split-qualified stimulus ID. Official test images remain in test.
    """
    records = read_json(feature_images_path(Path(config["clip"])))
    stimuli = pd.DataFrame(records)
    assert len(stimuli) == 16740 and stimuli.image_key.is_unique
    concepts = sorted(
        stimuli.loc[stimuli.split == "train", "concept"].unique(),
        key=lambda s: published_selection_key(f"{config['seed']}|concept|{s}"),
    )
    assert len(concepts) == sum(config["concept_counts"].values()) == 1654
    assignments = {}
    start = 0
    for part in ("fit", "dev", "calibration"):
        count = config["concept_counts"][part]
        assignments.update({s: part for s in concepts[start : start + count]})
        start += count
    stimuli["partition"] = [
        assignments[c] if s == "train" else "test"
        for c, s in zip(stimuli.concept, stimuli.split)
    ]
    stimuli["stimulus_id"] = [
        f"{s}:{int(i):05d}" for s, i in zip(stimuli.split, stimuli.stimulus_code)
    ]
    assert not (
        set(stimuli.loc[stimuli.split == "train", "concept"].str[6:])
        & set(stimuli.loc[stimuli.split == "test", "concept"].str[6:])
    )
    return stimuli


def support_overlap(candidates, protected, window_samples=1000):
    """Identify one-second EEG windows overlapping protected trial windows.

    Parameters
    ----------
    candidates, protected : pandas.DataFrame
        Trial rows with file identifier ``source`` and ``onset_sample`` at 1 kHz.
        Different source recordings are independent.
    window_samples : int
        Width of each half-open epoch in samples at the recording rate.

    Returns
    -------
    numpy.ndarray
        Boolean mask in the order of ``candidates``.
    """
    result = np.zeros(len(candidates), bool)
    for source in candidates.source.unique():
        positions = np.flatnonzero(candidates.source.to_numpy() == source)
        guard = np.sort(
            protected.loc[protected.source == source, "onset_sample"].to_numpy()
        )
        if len(guard) == 0:
            continue
        onsets = candidates.iloc[positions].onset_sample.to_numpy()
        left = np.searchsorted(guard, onsets - window_samples, side="right")
        right = np.searchsorted(guard, onsets + window_samples, side="left")
        result[positions] = right > left
    return result


def protected_galleries(config, stimuli, records, window_samples=1000):
    """Choose calibration and development stimuli with disjoint raw EEG support.

    Parameters
    ----------
    config : dict
        Retrieval settings containing the deterministic selection seed.
    stimuli : pandas.DataFrame
        Image table with the split assignments from ``load_stimuli``.
    records : pandas.DataFrame
        EEG events with stimulus identifiers, source files and sample onsets.
    window_samples : int
        Number of raw samples in the epoch around each event.

    Returns
    -------
    tuple of pandas.DataFrame
        Calibration and development galleries, each ordered by concept and
        containing one image per concept.
    """
    calibration = gallery_for(config, stimuli, "calibration")
    protected_cal = records[records.stimulus_id.isin(calibration.stimulus_id)]
    development_rows = []
    for concept, choices in stimuli[stimuli.partition == "dev"].groupby(
        "concept", sort=True
    ):
        ordered = sorted(
            choices.to_dict("records"),
            key=lambda r: published_selection_key(
                f"{config['seed']}|gallery|{r['image_key']}"
            ),
        )
        for row in ordered:
            trial_rows = records[records.stimulus_id == row["stimulus_id"]]
            if (
                len(trial_rows) == 4
                and not support_overlap(trial_rows, protected_cal, window_samples).any()
            ):
                development_rows.append(row)
                break
        else:
            raise RuntimeError(
                f"No four-trial development image without calibration raw-support overlap: {concept}"
            )
    development = (
        pd.DataFrame(development_rows).sort_values("concept").reset_index(drop=True)
    )
    assert len(development) == config.get("gallery_size", 200)
    return calibration, development


def _subject_config(config: str | Path | dict, subject: int) -> dict:
    if type(subject) is not int:
        raise ValueError("subject must be an integer")
    config = load_retrieval_config(config)
    if subject not in config["subjects"]:
        raise ValueError(f"Subject {subject} is outside the configured cohort")
    return config


def prepare(config: str | Path | dict, subject: int):
    """Prepare EEG epochs, linear features and trial assignments for one participant.

    Parameters
    ----------
    config : str, pathlib.Path or dict
        Retrieval settings. The dataset root contains the subject/session FIF
        files. The CLIP directory lists the images in feature-row order.
    subject : int
        One-based participant identifier in the configured cohort.

    Notes
    -----
    Reads channels in the recorded order, averages ten 1-kHz samples at a
    time and subtracts each trial's pre-stimulus mean. Writes float32
    ``epochs.npy`` with shape (trials, 63, 100), in microvolts, and
    ``features.npy`` with shape (trials, 63 × time bins). In ``trials.csv``,
    each EEG trial has an epoch row, stimulus ID and split assignment.
    ``stimulus_splits.csv`` records the partition for each image stimulus.
    """
    config = _subject_config(config, subject)
    scratch, results = paths(config, subject)
    if (scratch / "prepared.json").exists():
        prior = read_json(scratch / "prepared.json")
        if not same_retrieval_config(prior["config"], config):
            raise ValueError(f"Different preparation settings already exist in {scratch}")
        emit(dict(stage="PREPARE_CACHE_HIT", subject=subject))
        return
    import mne

    started = time.time()
    stimuli = load_stimuli(config)
    stimuli.to_csv(scratch / "stimulus_splits.csv", index=False)
    save_json(
        scratch / "frozen_protocol.json",
        dict(config=config, frozen_before_signal_access=True),
    )
    lookup = {(r.split, int(r.stimulus_code)): r for r in stimuli.itertuples()}
    expected_repeats = stimuli.set_index("stimulus_id")["split"].map(
        {"train": 4, "test": 80}
    )
    total_rows = int(expected_repeats.sum())
    epoch_file = scratch / "epochs.npy"
    output_hz = config["epoch_hz"]
    start_s, stop_s = config["epoch_start_s"], config["epoch_stop_s_exclusive"]
    epoch_length = round((stop_s - start_s) * output_hz)
    baseline_length = round(-start_s * output_hz)
    bins = config["linear_time_bins"]
    if (
        output_hz <= 0
        or bins < 1
        or not 0 < baseline_length < epoch_length
        or epoch_length % bins
    ):
        raise ValueError(
            "EEG epochs must span the trigger and divide into the configured time bins"
        )
    epochs = np.lib.format.open_memmap(
        epoch_file, mode="w+", dtype=np.float32, shape=(total_rows, 63, epoch_length)
    )
    features = np.lib.format.open_memmap(
        scratch / "features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, 63 * bins),
    )
    all_records: list[dict[str, str | int | float]] = []
    recording_rows = []
    expected_channels = None
    for session in range(1, 5):
        for split in ("train", "test"):
            tag = "training" if split == "train" else "test"
            source = (
                Path(config["dataset"])
                / f"sub-{subject:02d}"
                / f"ses-{session:02d}"
                / f"raw_eeg_{tag}_raw.fif"
            )
            raw = mne.io.read_raw_fif(source, preload=False, verbose="ERROR")
            sfreq = float(raw.info["sfreq"])
            assert sfreq == 1000.0
            events = mne.find_events(raw, stim_channel="STI101", verbose="ERROR")
            eeg_picks = mne.pick_types(
                raw.info, eeg=True, eog=False, stim=False, exclude=[]
            )
            channels = [raw.ch_names[i] for i in eeg_picks]
            assert len(channels) == 63
            if expected_channels is None:
                expected_channels = channels
            assert channels == expected_channels
            start_sample, stop_sample = round(start_s * sfreq), round(stop_s * sfreq)
            samples_per_bin = round(sfreq / output_hz)
            if (
                samples_per_bin * output_hz != sfreq
                or stop_sample - start_sample != epoch_length * samples_per_bin
            ):
                raise ValueError(
                    "Configured EEG epoch and rate must divide the raw samples exactly"
                )
            offsets = np.arange(start_sample, stop_sample)
            retained = []
            invalid_codes: Counter[int] = Counter()
            edge_drops = 0
            for sample, _, code in events:
                if (split, int(code)) not in lookup:
                    invalid_codes[int(code)] += 1
                    continue
                local_sample = int(sample) - raw.first_samp
                if (
                    local_sample + start_sample < 0
                    or local_sample + stop_sample > raw.n_times
                ):
                    edge_drops += 1
                    continue
                retained.append((local_sample, int(code)))
            original_n = len(retained)
            per_code: dict[int, list[tuple[int, int]]] = {}
            for item in retained:
                per_code.setdefault(item[1], []).append(item)
            max_repeats = 2 if split == "train" else 20
            retained = []
            for code, candidates in per_code.items():
                assert len(candidates) >= max_repeats, (
                    subject,
                    session,
                    split,
                    code,
                    len(candidates),
                )
                if len(candidates) > max_repeats:
                    candidates.sort(
                        key=lambda z: published_selection_key(
                            f"{config['seed']}|available|{subject}|{session}|{split}|{z[0]}"
                        )
                    )
                retained.extend(candidates[:max_repeats])
            retained.sort()
            first_row = len(all_records)
            for begin in range(0, len(retained), 128):
                current = retained[begin : begin + 128]
                samples = np.array([x[0] for x in current], np.int64)
                first, last = (
                    int(samples.min()) + start_sample,
                    int(samples.max()) + stop_sample,
                )
                signal = raw.get_data(picks=eeg_picks, start=first, stop=last)
                indices = samples[:, None] - first + offsets[None]
                data = (
                    signal[:, indices]
                    .transpose(1, 0, 2)
                    .reshape(len(samples), 63, epoch_length, samples_per_bin)
                    .mean(axis=3)
                )
                data *= 1e6
                data -= data[:, :, :baseline_length].mean(axis=2, keepdims=True)
                assert np.isfinite(data).all()
                block = np.ascontiguousarray(data, dtype=np.float32)
                rows = slice(first_row + begin, first_row + begin + len(block))
                epochs[rows] = block
                features[rows] = (
                    block.reshape(len(block), 63, bins, -1)
                    .mean(axis=-1)
                    .reshape(len(block), -1)
                )
            for sample, code in retained:
                stim = lookup[(split, code)]
                all_records.append(
                    dict(
                        epoch_row=len(all_records),
                        query_id=f"sub-{subject:02d}_ses-{session:02d}_{split}_sample-{sample}",
                        subject=subject,
                        session=session,
                        split=split,
                        partition=stim.partition,
                        stimulus_id=stim.stimulus_id,
                        stimulus_code=code,
                        concept=stim.concept,
                        image_key=stim.image_key,
                        image_row=int(stim.row),
                        onset_sample=sample,
                        onset_s=sample / sfreq,
                        source=str(source),
                        raw_sfreq=sfreq,
                        epoch_file=str(epoch_file),
                        local_epoch_row=len(all_records),
                    )
                )
            recording_rows.append(
                dict(
                    session=session,
                    split=split,
                    n=len(retained),
                    excluded_codes=dict(invalid_codes),
                    edge_drops=edge_drops,
                    additional_presentations_not_selected=original_n - len(retained),
                )
            )
            raw.close()
            emit(
                dict(
                    stage="prepared_recording",
                    subject=subject,
                    **recording_rows[-1],
                    elapsed_s=time.time() - started,
                )
            )
    records = pd.DataFrame(all_records)
    records["repeat_index"] = records.groupby("stimulus_id", sort=False).cumcount()
    counts = records.groupby("stimulus_id").size().reindex(expected_repeats.index)
    assert counts.eq(expected_repeats).all(), counts[
        counts.ne(expected_repeats)
    ].to_dict()
    epochs.flush()
    features.flush()
    window_samples = round((stop_s - start_s) * records.raw_sfreq.iat[0])
    calibration_gallery, development_gallery = protected_galleries(
        config, stimuli, records, window_samples
    )
    protected = records[
        records.stimulus_id.isin(
            set(calibration_gallery.stimulus_id) | set(development_gallery.stimulus_id)
        )
    ]
    overlapping = support_overlap(records, protected, window_samples)
    fitting = records.partition.to_numpy() == "fit"
    records["fit_eligible"] = fitting & ~overlapping
    records["used_development"] = records.stimulus_id.isin(
        development_gallery.stimulus_id
    )
    records["used_calibration"] = records.stimulus_id.isin(
        calibration_gallery.stimulus_id
    )
    records.to_csv(scratch / "trials.csv", index=False)
    calibration_gallery.to_csv(scratch / "calibration_gallery.csv", index=False)
    development_gallery.to_csv(scratch / "development_gallery.csv", index=False)
    output = dict(
        config=config,
        subject=subject,
        channels=expected_channels,
        total_trials=len(records),
        partition_counts=records.partition.value_counts().to_dict(),
        recording_counts=recording_rows,
        epoch_shape=list(epochs.shape),
        fit_before_purge=int(fitting.sum()),
        fit_after_purge=int(records.fit_eligible.sum()),
        selected_development_trials=int(records.used_development.sum()),
        selected_calibration_trials=int(records.used_calibration.sum()),
        fit_vs_used_dev_cal_raw_support_overlap=0,
        used_dev_vs_cal_raw_support_overlap=0,
        epoch_files=[str(epoch_file)],
        elapsed_s=time.time() - started,
    )
    save_json(scratch / "prepared.json", output)
    save_json(results / "prepared.json", output)
    emit(
        dict(
            stage="PREPARE_COMPLETE",
            subject=subject,
            total_trials=len(records),
            elapsed_s=time.time() - started,
        )
    )


def load_prepared(config, subject):
    """Open prepared trial assignments and CLIP embeddings without loading all epochs.

    Parameters
    ----------
    config : dict
        Same settings used to prepare the participant.
    subject : int
        One-based participant identifier.

    Returns
    -------
    tuple
        Artifact directory, results directory, trial table, stimulus table and
        memory-mapped unit image embeddings of shape (16740, 512).
    """
    scratch, results = paths(config, subject)
    prepared = read_json(scratch / "prepared.json")
    if not same_retrieval_config(prepared["config"], config):
        raise ValueError(f"Prepared inputs in {scratch} use different settings")
    records = pd.read_csv(trials_path(scratch))
    # Read the partition selected during preparation instead of selecting the concepts again.
    splits_file = stimulus_splits_path(scratch)
    if splits_file.is_file():
        stimuli = pd.read_csv(splits_file, keep_default_na=False)
    else:
        stimuli = load_stimuli(config)
    image_features = np.load(Path(config["clip"]) / "features.npy", mmap_mode="r")
    assert image_features.shape == (16740, 512)
    return scratch, results, records, stimuli, image_features


def gallery_for(config, stimuli, partition):
    """Select one image per concept in a held-out partition.

    Parameters
    ----------
    config : dict
        Selection seed shared across participants.
    stimuli : pandas.DataFrame
        Stimulus table with one split assignment per image.
    partition : str
        ``dev``, ``calibration`` or ``test``. Official test images are used as
        supplied. Preparation checks development images for raw EEG overlap.

    Returns
    -------
    pandas.DataFrame
        The 200 selected image records sorted by concept in gallery-column order.
    """
    rows = stimuli[stimuli.partition == partition].copy()
    if partition != "test":
        rows = rows.sort_values(
            "image_key",
            key=lambda keys: keys.map(
                lambda key: published_selection_key(f"{config['seed']}|gallery|{key}")
            ),
        ).drop_duplicates("concept")
    rows = rows.sort_values("concept").reset_index(drop=True)
    assert len(rows) == config.get("gallery_size", 200) and rows.concept.is_unique
    return rows


def make_queries(config, records, gallery, repeat_count, session_templates=None):
    """Build queries for one repeat count using ``make_query_sets``.

    Parameters
    ----------
    config, records, gallery
        Seed, trial table and ordered gallery used by ``make_query_sets``.
    repeat_count : int
        One for individual epochs or four for their average.
    session_templates : list of list of int, optional
        Four calibration session IDs per gallery column for matched held-out trials.

    Returns
    -------
    tuple
        Query records for this repeat count and their session templates.
    """
    by_repeat, templates = make_query_sets(
        config, records, gallery, (repeat_count,), session_templates
    )
    return by_repeat[repeat_count], templates


def make_query_sets(config, records, gallery, repeat_counts, session_templates=None):
    """Select four trials per image and group the same rows at each repeat count.

    Parameters
    ----------
    config : dict
        Selection seed for within-session ordering.
    records : pandas.DataFrame
        Trial table with stimulus, participant, session, query and epoch-row IDs.
    gallery : pandas.DataFrame
        Ordered stimulus records for the 200 candidates.
    repeat_counts : sequence of int
        Requested query repetition counts, drawn from 1 and 4.
    session_templates : list of list of int, optional
        Session composition of the calibration rows for each corresponding test
        gallery column. Calibration uses all four trials per stimulus.

    Returns
    -------
    tuple
        Mapping from repeat count to query records, and selected session IDs in
        gallery order. Each query carries its source epochs and target column.
    """
    repeat_counts = tuple(repeat_counts)
    if not set(repeat_counts).issubset({1, 4}):
        raise ValueError("The reference groups one or four EEG trials per image")
    selected = {repeat: [] for repeat in repeat_counts}
    by_stimulus = records[records.stimulus_id.isin(gallery.stimulus_id)].groupby(
        "stimulus_id", sort=False
    )
    templates = []
    for column, stim in enumerate(gallery.itertuples()):
        rows = by_stimulus.get_group(stim.stimulus_id).copy()
        rows["order"] = rows.query_id.map(
            lambda q: published_selection_key(f"{config['seed']}|repeat|{q}")
        )
        if session_templates is None:
            assert len(rows) == 4, (stim.stimulus_id, len(rows))
            chosen = rows.sort_values(["session", "order"])
        else:
            pieces = []
            for session, count in Counter(session_templates[column]).items():
                candidates = rows[rows.session == session].sort_values("order")
                assert len(candidates) >= count
                pieces.append(candidates.head(count))
            chosen = pd.concat(pieces).sort_values(["session", "order"])
            assert len(chosen) == 4
        template = list(map(int, chosen.session))
        templates.append(template)
        for repeat_count in repeat_counts:
            packs = [[i] for i in range(4)] if repeat_count == 1 else [list(range(4))]
            for repetition, indices in enumerate(packs):
                part = chosen.iloc[indices]
                selected[repeat_count].append(
                    dict(
                        query_id=f"{stim.stimulus_id}:R{repeat_count}:{repetition}",
                        target_column=column,
                        stimulus_id=stim.stimulus_id,
                        concept=stim.concept,
                        image_key=stim.image_key,
                        repeat_count=repeat_count,
                        epoch_rows=list(map(int, part.epoch_row)),
                        trial_ids=list(part.query_id),
                        sessions=list(map(int, part.session)),
                        session_signature=",".join(map(str, sorted(part.session))),
                        subject=int(part.subject.iloc[0]),
                    )
                )
    return selected, templates


def query_inputs(arrays, queries):
    """Average the source EEG rows for each query before model prediction.

    Parameters
    ----------
    arrays : array-like
        Trial-major epoch or feature array, indexed by the saved epoch-row IDs.
    queries : sequence of dict
        Query records with one or more ``epoch_rows``.

    Returns
    -------
    numpy.ndarray
        Float32 query-major array, retaining the trailing dimensions of ``arrays``.
    """
    return np.stack(
        [np.asarray(arrays[q["epoch_rows"]]).mean(axis=0) for q in queries]
    ).astype(np.float32)


def closed_metrics(scores, target):
    """Rank each true candidate over the full gallery using the worst tied rank.

    Parameters
    ----------
    scores : numpy.ndarray
        Similarities of shape (queries, candidates).
    target : array-like of int
        True zero-based gallery column for each query.

    Returns
    -------
    dict
        Query count, top-1 and top-5 accuracy, mean rank and mean target score.
    """
    truth_score = scores[np.arange(len(scores)), target]
    rank = (scores >= truth_score[:, None]).sum(axis=1)
    return dict(
        n=len(scores),
        top1=float(np.mean(rank == 1)),
        top5=float(np.mean(rank <= 5)),
        mean_rank=float(rank.mean()),
        mean_target_score=float(truth_score.mean()),
    )


def d05_columns(config, queries):
    """Construct size-matched candidate menus for the target-present and absent tasks.

    Parameters
    ----------
    config : dict
        Seed used to choose a reproducible distractor for each stimulus.
    queries : sequence of dict
        Stimulus identifiers and true columns in a 200-image gallery.

    Returns
    -------
    tuple of numpy.ndarray
        The true and omitted-foil column per query and the selected column
        indices for each of the two 199-image menus.
    """
    target = np.array([q["target_column"] for q in queries], np.int64)
    stimuli = [q["stimulus_id"] for q in queries]
    gallery_size = config.get("gallery_size", 200)
    if gallery_size < 2 or np.any((target < 0) | (target >= gallery_size)):
        raise ValueError("Each target must index a gallery of at least two images")
    offsets = {
        stimulus: 1
        + int(published_selection_key(f"{config['seed']}|foil|{stimulus}"), 16)
        % (gallery_size - 1)
        for stimulus in set(stimuli)
    }
    foil = (target + [offsets[stimulus] for stimulus in stimuli]) % gallery_size
    columns = np.arange(gallery_size)
    present_cols = np.stack([columns[columns != f] for f in foil])
    absent_cols = np.stack([columns[columns != t] for t in target])
    return target, foil, present_cols, absent_cols


def d05_arrays(config, scores, queries, *, columns=None):
    """Extract candidate-menu scores while preserving the original gallery columns.

    Parameters
    ----------
    config, queries
        Selection settings and query metadata consumed by ``d05_columns``.
    scores : numpy.ndarray
        Finite cosine scores of shape (queries, 200).
    columns : tuple, optional
        Precomputed ``d05_columns`` shared across evaluation conditions.

    Returns
    -------
    dict
        Query-level target, foil, menu column and score arrays, menu maxima,
        and whether the target uniquely won the present menu.
    """
    if columns is None:
        columns = d05_columns(config, queries)
    target, foil, present_cols, absent_cols = columns
    present = np.take_along_axis(scores, present_cols, axis=1)
    absent = np.take_along_axis(scores, absent_cols, axis=1)
    assert present.shape == absent.shape == (len(scores), scores.shape[1] - 1)
    prediction = present_cols[np.arange(len(scores)), np.argmax(present, axis=1)]
    maximum = present.max(axis=1)
    unique = (present == maximum[:, None]).sum(axis=1) == 1
    correct = (prediction == target) & unique
    return dict(
        target=target,
        omitted_foil=foil,
        present_columns=present_cols,
        absent_columns=absent_cols,
        present_scores=present,
        absent_scores=absent,
        present_max=maximum,
        absent_max=absent.max(axis=1),
        present_correct=correct,
    )


def operating_metrics(arrays, threshold):
    """Summarize acceptance on the target-present and target-absent menus.

    Parameters
    ----------
    arrays : dict
        Query-level maxima and correctness from ``d05_arrays``.
    threshold : float
        Calibration-only cutoff on maximum cosine similarity. Equality is rejected.

    Returns
    -------
    dict
        Acceptance and error counts, rates and conditional accuracy. Conditional
        accuracy is undefined when no present-menu query is accepted.
    """
    accepted = arrays["present_max"] > threshold
    absent_accepted = arrays["absent_max"] > threshold
    correct = arrays["present_correct"]
    n = len(accepted)
    return dict(
        n=n,
        threshold=float(threshold),
        present_accepted_n=int(accepted.sum()),
        present_correct_accepted_n=int((accepted & correct).sum()),
        present_wrong_accepted_n=int((accepted & ~correct).sum()),
        absent_accepted_n=int(absent_accepted.sum()),
        present_correct_accepted_rate=float(np.mean(accepted & correct)),
        present_wrong_accepted_rate=float(np.mean(accepted & ~correct)),
        present_acceptance=float(accepted.mean()),
        absent_false_acceptance=float(absent_accepted.mean()),
        present_accuracy_if_accepted=float(correct[accepted].mean())
        if accepted.any()
        else None,
        present_forced_accuracy=float(correct.mean()),
    )


def derangement(config, queries):
    """Assign each query a distinct-stimulus prediction within its session stratum.

    Parameters
    ----------
    config : dict
        Seed controlling the deterministic search order for cyclic shifts.
    queries : sequence of dict
        Records with session signature, stimulus identifier, query identifier and
        target column. Grouped R4 trials are matched on their session composition.

    Returns
    -------
    numpy.ndarray
        Permutation mapping each recipient query to its donor prediction row.
    """
    source = np.arange(len(queries))
    groups = {}
    for index, q in enumerate(queries):
        groups.setdefault(q["session_signature"], []).append(index)
    for signature, indices in groups.items():
        indices = np.array(
            sorted(
                indices, key=lambda i: (queries[i]["stimulus_id"], queries[i]["query_id"])
            )
        )
        target = np.array([queries[i]["target_column"] for i in indices])
        offsets = list(range(1, len(indices)))
        offsets.sort(
            key=lambda n: published_selection_key(
                f"{config['seed']}|pairing|{signature}|{n}"
            )
        )
        for offset in offsets:
            moved = np.roll(indices, offset)
            if np.all(target != np.array([queries[i]["target_column"] for i in moved])):
                source[indices] = moved
                break
        else:
            raise RuntimeError(
                f"Cannot derange without changing session stratum {signature}"
            )
    assert len(np.unique(source)) == len(source)
    assert all(
        q["target_column"] != queries[j]["target_column"] for q, j in zip(queries, source)
    )
    return source


def evaluate(
    config,
    subject,
    name,
    predictor,
    arrays,
    records,
    stimuli,
    image_features,
    prior_embedding,
    development,
    provenance,
    *,
    prepared_dir=None,
):
    """Score all calibration conditions before evaluating the matched held-out queries.

    Parameters
    ----------
    config : dict
        Retrieval seed, artifact paths and target calibration false-acceptance rate.
    subject : int
        One-based participant identifier.
    name : str
        Model name used for its output directory and report.
    predictor : callable
        Maps a batch of averaged EEG features or epochs to image embeddings.
    arrays : array-like
        Trial-major EEG features indexed by ``records.epoch_row``.
    records, stimuli : pandas.DataFrame
        Prepared trial assignments and a table of image splits.
    image_features : numpy.ndarray
        Row-aligned, unit-length CLIP targets of shape (images, 512).
    prior_embedding : numpy.ndarray
        Mean CLIP embedding over fit-eligible training trials.
    development, provenance : dict
        Development selection and model information included in the report.
    prepared_dir : pathlib.Path, optional
        Directory holding the calibration gallery chosen during preparation.

    Returns
    -------
    dict
        Six condition reports for R1/R4 and the aligned, pairing and no-EEG
        predictions. Also writes the original calibration/test NPZ bundles,
        query metadata and gallery tables for downstream analyses.
    """
    scratch, results = paths(config, subject)
    destination = scratch / name
    destination.mkdir(exist_ok=True)
    saved_gallery = (
        prepared_dir / "calibration_gallery.csv" if prepared_dir is not None else None
    )
    if saved_gallery is not None and saved_gallery.is_file():
        calibration_gallery = pd.read_csv(saved_gallery, keep_default_na=False).drop(
            columns="selection_order", errors="ignore"
        )
    else:
        calibration_gallery = gallery_for(config, stimuli, "calibration")
    from .scoring import ImageRetrievalScores

    frozen = {}
    output = dict(
        config=config,
        subject=subject,
        model=name,
        development=development,
        provenance=provenance,
        conditions={},
    )
    templates = None
    for split in ("calibration", "test"):
        gallery = (
            calibration_gallery
            if split == "calibration"
            else gallery_for(config, stimuli, split)
        )
        groups, templates = make_query_sets(config, records, gallery, (1, 4), templates)
        gallery_embeddings = np.asarray(image_features[gallery.row.to_numpy()])
        gallery.to_csv(destination / f"{split}_gallery.csv", index=False)
        for repeat_count, queries in groups.items():
            predicted = unit(predictor(query_inputs(arrays, queries)))
            paired = derangement(config, queries)
            variants = dict(
                aligned=predicted,
                pairing_control=predicted[paired],
                no_eeg_prior=np.repeat(unit(prior_embedding[None]), len(queries), axis=0),
            )
            columns = d05_columns(config, queries)
            repeat = str(repeat_count)
            reports = {}
            for variant, embeddings in variants.items():
                scores = embeddings @ gallery_embeddings.T
                packed = d05_arrays(config, scores, queries, columns=columns)
                scored = ImageRetrievalScores(
                    scores, packed["target"], packed["omitted_foil"]
                )
                if split == "calibration":
                    threshold = float(
                        np.quantile(
                            packed["absent_max"],
                            1 - config["calibration_absent_far"],
                            method="higher",
                        )
                    )
                    reports[variant] = dict(
                        threshold=threshold,
                        calibration=scored.acceptance_metrics(threshold),
                        calibration_closed=scored.closed_metrics(),
                    )
                else:
                    calibration = frozen[repeat][variant]
                    reports[variant] = dict(
                        **calibration,
                        **scored.test_report(calibration["threshold"]),
                        test_at_aligned_threshold=scored.acceptance_metrics(
                            frozen[repeat]["aligned"]["threshold"]
                        ),
                    )
                np.savez(
                    destination / f"{split}_R{repeat_count}_{variant}.npz",
                    query_embeddings=embeddings,
                    gallery_embeddings=gallery_embeddings,
                    full_scores=scores,
                    pairing_source=paired
                    if variant == "pairing_control"
                    else np.arange(len(queries)),
                    **packed,
                )
            save_json(destination / f"{split}_R{repeat_count}_queries.json", queries)
            if split == "calibration":
                frozen[repeat] = reports
            else:
                output["conditions"][repeat] = reports
        if split == "calibration":
            save_json(
                destination / "frozen_before_test.json",
                dict(
                    config=config,
                    thresholds=frozen,
                    development=development,
                    provenance=provenance,
                ),
            )
    output["artifact_directory"] = str(destination)
    output["limitations"] = [
        "Our fitted model, not released NICE/NeuralBench results.",
        "Same-person, unseen concepts; stimulus/repeat dependence is retained, not treated as independent people.",
        "R1 uses four prespecified repetitions/image, R4 averages those same EEG trials. Not 80-repeat inference.",
        "Matched 199-item D05 galleries describe concept/file identities in this release, not exhaustive semantic equivalence.",
        "RSVP epochs may contain responses to neighboring stimuli; EEG associations are not brain-only causal evidence.",
        "Box averaging is a lightweight feature baseline, not full published NICE preprocessing.",
        "Pairing control is evaluation-only and conditioned on the fitted model, not shuffled-label retraining.",
    ]
    save_json(results / f"{name}_results.json", output)
    emit(
        dict(
            stage="EVALUATION_COMPLETE",
            subject=subject,
            model=name,
            results=str(results / f"{name}_results.json"),
            metrics={
                r: {
                    v: dict(
                        top1=d["test_closed"]["top1"],
                        correct_accepted=d["test"]["present_correct_accepted_rate"],
                        absent_far=d["test"]["absent_false_acceptance"],
                    )
                    for v, d in variants.items()
                }
                for r, variants in output["conditions"].items()
            },
        )
    )
    return output


def ridge(config: str | Path | dict, subject: int):
    """Fit ridge regression on one participant and select regularization on development.

    Parameters
    ----------
    config : str, pathlib.Path or dict
        Prepared-data paths, seed and candidate ridge penalties. Channel/time
        features are standardized using fit-eligible trials only.
    subject : int
        One-based identifier of the prepared participant.

    Notes
    -----
    Fits 512 CLIP target coordinates using Cholesky ridge regression. Selection
    uses development R4 top-1, then top-5, then the larger penalty on a tie.
    Writes model parameters, selection history and the held-out retrieval report.
    """
    config = _subject_config(config, subject)
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scratch, results, records, stimuli, image_features = load_prepared(config, subject)
    features = np.load(scratch / "features.npy", mmap_mode="r")
    fit = records.fit_eligible.to_numpy(dtype=bool)
    x = np.asarray(features[fit])
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x).astype(np.float64)
    y = np.asarray(image_features[records.loc[fit, "image_row"].to_numpy()], np.float64)
    dev_gallery = pd.read_csv(scratch / "development_gallery.csv")
    dev_queries, _ = make_queries(config, records, dev_gallery, 4)
    x_dev = scaler.transform(query_inputs(features, dev_queries))
    dev_targets = image_features[dev_gallery.row.to_numpy()]
    history, best, best_rank = [], None, (-1, -1, -1)
    for alpha in config["ridge_alphas"]:
        fitted = Ridge(alpha=alpha, solver="cholesky").fit(x, y)
        metrics = closed_metrics(
            unit(fitted.predict(x_dev)) @ dev_targets.T,
            np.array([q["target_column"] for q in dev_queries]),
        )
        row = dict(alpha=alpha, development_R4=metrics)
        history.append(row)
        emit(dict(stage="ridge_development", subject=subject, **row))
        rank = (metrics["top1"], metrics["top5"], alpha)
        if rank > best_rank:
            best, best_rank = fitted, rank
    assert best is not None
    development = dict(
        selection=config["ridge_selection"],
        chosen_alpha=best.alpha,
        history=history,
        fitting_trials=int(fit.sum()),
    )
    destination = scratch / "ridge"
    destination.mkdir(exist_ok=True)
    np.savez(
        destination / "model.npz",
        coefficient=best.coef_,
        intercept=best.intercept_,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
    )
    dev_gallery.to_csv(destination / "development_gallery.csv", index=False)
    save_json(destination / "development_queries.json", dev_queries)
    evaluate(
        config,
        subject,
        "ridge",
        lambda z: best.predict(scaler.transform(z)),
        features,
        records,
        stimuli,
        image_features,
        y.mean(axis=0),
        development,
        dict(
            architecture=f"{features.shape[1]} time-bin features -> training-standardized ridge -> {image_features.shape[1]} CLIP dimensions",
            fit_concepts=config["concept_counts"]["fit"],
            dev_concepts=config["concept_counts"]["dev"],
            calibration_concepts=config["concept_counts"]["calibration"],
            trained_on_test=False,
            trained_on_calibration=False,
        ),
        prepared_dir=scratch,
    )
