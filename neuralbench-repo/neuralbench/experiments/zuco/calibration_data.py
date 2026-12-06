"""Export native ZuCo windows and the held-person calibration sampling design."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..artifact_paths import renamed_keyword
from . import sentence_windows_path


def _save_json(path, data):
    """Write a strict JSON object inside the staging directory."""
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _merged_intervals(intervals):
    """Merge overlapping intervals on one recording timeline, in seconds."""
    merged = []
    for start, stop in sorted(intervals):
        if stop <= start:
            raise ValueError("Non-positive signal interval")
        if merged and start <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([float(start), float(stop)])
    return merged


def _overlap_mask(starts, stops, forbidden):
    """Half-open signal supports overlap only when they share nonzero time."""
    out = np.zeros(len(starts), dtype=bool)
    if not forbidden:
        return out
    bounds = np.asarray(_merged_intervals(forbidden))
    candidate = np.searchsorted(bounds[:, 1], starts, side="right")
    valid = candidate < len(bounds)
    out[valid] = bounds[candidate[valid], 0] < stops[valid] - 1e-12
    return out


def digest(value):
    """Order a scientific sampling key with the original seeded tie breaker.

    Parameters
    ----------
    value : str
        UTF-8 key identifying a seed, sampling operation, participant or text.

    Returns
    -------
    str
        Hexadecimal sorting key used to reproduce the original row assignments.
    """
    return hashlib.sha256(value.encode()).hexdigest()


@renamed_keyword("manifest", "sentence_windows")
def grouped_rows(sentence_windows, indices):
    """Group eligible array rows by their exact sentence text.

    Parameters
    ----------
    sentence_windows : pandas.DataFrame
        Native window table with integer row index and a text column.
    indices : sequence of int
        Permitted row indices into the table.

    Returns
    -------
    dict of str to list of int
        Window indices for each text, preserving input order.
    """
    groups = {}
    for index in indices:
        groups.setdefault(str(sentence_windows.at[int(index), "text"]), []).append(
            int(index)
        )
    return groups


def group_schedule(groups, k, seed, steps=None):
    """Build deterministic adaptation batches with one window per text.

    Parameters
    ----------
    groups : dict of str to list of int
        Eligible array rows grouped by exact sentence text.
    k : int
        Number of distinct texts per batch.
    seed : int
        Seed for within-text row order and additional batches.
    steps : int, optional
        Total batches including recycling. By default, stop after covering all rows.

    Returns
    -------
    schedule : numpy.ndarray
        Integer row indices shaped (steps, k).
    coverage_steps : int
        Batches required for the initial pass over all eligible windows.
    """
    rng = np.random.default_rng(seed)
    names = sorted(groups, key=lambda name: digest(f"{seed}|queue|{name}"))
    if not 1 <= k <= len(names):
        raise ValueError("A batch needs at least k distinct training texts")
    queues = {
        name: list(
            np.asarray(groups[name], dtype=int)[rng.permutation(len(groups[name]))]
        )
        for name in names
    }
    heap = [(-len(queues[name]), position, name) for position, name in enumerate(names)]
    heapq.heapify(heap)
    result = []
    recycled = {name: 0 for name in names}
    while heap:
        entries = [heapq.heappop(heap) for _ in range(min(k, len(heap)))]
        row = []
        chosen = set()
        for count, position, name in entries:
            row.append(queues[name].pop())
            chosen.add(name)
            if count + 1 < 0:
                heapq.heappush(heap, (count + 1, position, name))
        for name in names:
            if len(row) == k:
                break
            if name not in chosen:
                row.append(groups[name][recycled[name] % len(groups[name])])
                recycled[name] += 1
        result.append(row)
    coverage_steps = len(result)
    if steps is not None:
        assert coverage_steps <= steps
        for _ in range(coverage_steps, steps):
            selected = rng.choice(names, size=k, replace=False)
            row = []
            for name in selected:
                row.append(groups[name][recycled[name] % len(groups[name])])
                recycled[name] += 1
            result.append(row)
    array = np.asarray(result, dtype=np.int64)
    expected = {i for values in groups.values() for i in values}
    assert set(array.ravel()) == expected
    lookup = {i: name for name, values in groups.items() for i in values}
    assert all(len({lookup[i] for i in row}) == k for row in array)
    return array, coverage_steps


def _exposure(sentence_windows, indices):
    """Count texts, trials and summed/union minutes on separate recording timelines."""
    part = sentence_windows.loc[indices]
    duration = 0.0
    for _, group in part.groupby("timeline"):
        intervals = _merged_intervals(
            list(zip(group.window_start, group.window_start + group.window_duration))
        )
        duration += sum(b - a for a, b in intervals)
    return dict(
        sentence_text_groups=int(part.text.nunique()),
        original_sentence_trials=int(part.trial_id.nunique()),
        actual_segments=len(part),
        sum_segment_minutes=float(part.window_duration.sum() / 60),
        union_segment_support_minutes=float(duration / 60),
    )


@renamed_keyword("manifest", "sentence_windows")
@renamed_keyword("write_manifest", "write_sentence_windows")
def freeze_contract(
    config,
    sentence_windows,
    root,
    pilot_subject=None,
    write_sentence_windows=True,
    schedule_root=None,
):
    """Select a held participant, protect validation/test signals and freeze schedules.

    Parameters
    ----------
    config : dict
        Seed, percentages, maximum target slots and minimum optimizer steps.
    sentence_windows : pandas.DataFrame
        Window table indexed by array row. It carries text, subject, timeline,
        split, event and trial IDs, window_start and window_duration in seconds.
        This function annotates each row with its fit eligibility.
    root : pathlib.Path
        Directory for the exported contract, window table and binary schedules.
    pilot_subject : str, optional
        Eligible held participant. The default uses the lexicographically first.
    write_sentence_windows : bool
        Whether to write the annotated window table to sentence_windows.csv.
    schedule_root : pathlib.Path, optional
        Final directory recorded in the JSON when files are being staged.

    Returns
    -------
    dict
        Pilot and source memberships, unique test-text gallery, exposures and
        schedules for nested calibration fractions. Each batch holds 64 distinct
        texts. Source validation excludes the pilot and target test uses the pilot.
    """
    schedule_root = root if schedule_root is None else schedule_root
    sentence_windows["fit_eligible"] = False
    sentence_windows["fit_exclusion"] = "not_native_train"
    for _, group in sentence_windows.groupby("timeline", sort=False):
        train = group.loc[group.split == "train"]
        protect = group.loc[group.split.isin(["val", "test"])]
        collision = _overlap_mask(
            train.window_start.to_numpy(),
            (train.window_start + train.window_duration).to_numpy(),
            list(
                zip(protect.window_start, protect.window_start + protect.window_duration)
            ),
        )
        sentence_windows.loc[train.index, "fit_eligible"] = ~collision
        sentence_windows.loc[train.index, "fit_exclusion"] = np.where(
            collision, "protected_val_test_support_overlap", ""
        )
    if (sentence_windows.groupby("text").split.nunique() != 1).any():
        raise ValueError("Sentence text crosses native splits")
    participants = sorted(sentence_windows.subject.unique())
    candidate = []
    for person in participants:
        target = sentence_windows.index[
            (sentence_windows.subject == person) & sentence_windows.fit_eligible
        ].to_numpy()
        source = sentence_windows.index[
            (sentence_windows.subject != person) & sentence_windows.fit_eligible
        ].to_numpy()
        val = sentence_windows.index[
            (sentence_windows.subject != person) & (sentence_windows.split == "val")
        ].to_numpy()
        test = sentence_windows.index[
            (sentence_windows.subject == person) & (sentence_windows.split == "test")
        ].to_numpy()
        if (
            len(target)
            and len(val)
            and len(test)
            and sentence_windows.loc[source, "text"].nunique() >= 64
        ):
            candidate.append((person, target, source, val, test))
    if not candidate:
        raise RuntimeError("No metadata-eligible held-person pilot")
    if pilot_subject is not None:
        selected = [entry for entry in candidate if entry[0] == pilot_subject]
        assert len(selected) == 1, "Requested held person is not metadata-eligible"
        person, target, source, val, test = selected[0]
    else:
        person, target, source, val, test = candidate[0]
    groups = grouped_rows(sentence_windows, target)
    names = sorted(
        groups, key=lambda text: digest(f"{config['seed']}|calibration|{person}|{text}")
    )
    subsets = {
        p: (
            [
                row
                for text in names[: math.ceil(len(names) * p / 100)]
                for row in groups[text]
            ]
            if p
            else []
        )
        for p in config["fractions_percent"]
    }
    k = min(
        config["adaptation"]["max_target_slots"],
        len(grouped_rows(sentence_windows, subsets[1])),
    )
    first = {
        p: group_schedule(grouped_rows(sentence_windows, rows), k, config["seed"] + p)
        for p, rows in subsets.items()
        if p
    }
    steps = max(config["adaptation"]["minimum_steps"], max(n for _, n in first.values()))
    assert steps >= math.ceil(len(target) / k) and steps >= max(map(len, groups.values()))
    sourcegroups = grouped_rows(sentence_windows, source)
    source_names = sorted(sourcegroups)
    rows_text = sentence_windows.text.astype(str).to_dict()
    schedules = {}
    for percent, selected in subsets.items():
        target_schedule = (
            group_schedule(
                grouped_rows(sentence_windows, selected),
                k,
                config["seed"] + percent,
                steps,
            )[0]
            if percent
            else np.empty((steps, 0), np.int64)
        )
        full = []
        for step, selected_target in enumerate(target_schedule):
            forbidden = {rows_text[int(row)] for row in selected_target}
            # Pair replay across fractions before necessary duplicate-text exclusions.
            # Priorities and each text's row draw depend only on the common seed/step.
            replay_rng = np.random.default_rng(
                np.random.SeedSequence([config["seed"], 606, step])
            )
            priority = np.asarray(source_names)[replay_rng.permutation(len(source_names))]
            texts = [text for text in priority if text not in forbidden][
                : 64 - len(selected_target)
            ]
            assert len(texts) == 64 - len(selected_target)
            sampled = [
                sourcegroups[text][
                    int(digest(f"{config['seed']}|source-row|{step}|{text}"), 16)
                    % len(sourcegroups[text])
                ]
                for text in texts
            ]
            row = np.asarray(list(selected_target) + sampled, np.int64)
            assert len({rows_text[int(i)] for i in row}) == 64
            batch_rng = np.random.default_rng(
                np.random.SeedSequence([config["seed"], 607, step])
            )
            full.append(row[batch_rng.permutation(64)])
        schedule = np.stack(full)
        np.save(root / f"adapt_schedule_{percent:03d}.npy", schedule)
        target_exposure = int(
            (sentence_windows.loc[schedule.ravel(), "subject"] == person).sum()
        )
        assert target_exposure == (steps * k if percent else 0)
        actual_target = set(schedule.ravel()) & set(target)
        assert actual_target == set(selected)
        schedules[str(percent)] = dict(
            path=str(schedule_root / f"adapt_schedule_{percent:03d}.npy"),
            selected_rows=selected,
            selected_event_ids=sentence_windows.loc[selected, "event_id"].tolist(),
            exposure=_exposure(sentence_windows, selected),
            steps=steps,
            batch_size=64,
            total_example_exposures=64 * steps,
            target_example_exposures=target_exposure,
            source_example_exposures=steps * 64 - target_exposure,
        )
    gallery = (
        sentence_windows.loc[sentence_windows.split == "test"]
        .sort_values(["text", "event_id"])
        .drop_duplicates("text")
    )
    contract = dict(
        pilot_subject=person,
        all_participants=participants,
        eligible_pilots=[p[0] for p in candidate],
        source_train_rows=source.tolist(),
        source_val_rows=val.tolist(),
        target_test_rows=test.tolist(),
        target_test_event_ids=sentence_windows.loc[test, "event_id"].tolist(),
        gallery_rows=gallery.index.tolist(),
        gallery_texts=gallery.text.tolist(),
        k=k,
        adaptation_steps=steps,
        calibration=schedules,
        source_training_exposure=_exposure(sentence_windows, source),
        target_full_calibration_exposure=_exposure(sentence_windows, target),
        target_test_exposure=_exposure(sentence_windows, test),
        fit_exclusions=sentence_windows.loc[
            sentence_windows.split == "train", "fit_exclusion"
        ]
        .value_counts()
        .to_dict(),
        config=config,
        frozen_before_any_target_test_prediction=True,
    )
    assert not set(sentence_windows.loc[source, "subject"]) & {person}
    assert not set(sentence_windows.loc[source, "text"]) & set(gallery.text)
    assert not set(sentence_windows.loc[target, "text"]) & set(gallery.text)
    if write_sentence_windows:
        sentence_windows.to_csv(root / "sentence_windows.csv", index=False)
    _save_json(root / "contract.json", contract)
    return contract


def fit_target_scaler(y, indices):
    """Fit the native target standardizer in source-only blocks of 64 windows.

    Parameters
    ----------
    y : numpy.ndarray
        Float32 sentence vectors shaped (n_windows, 768), in window-table order.
    indices : sequence of int
        Fit-eligible rows from source participants, in their native order.

    Returns
    -------
    neuraltrain.utils.StandardScaler
        Fitted target scaler. A remaining singleton is folded into the preceding block.
    """
    import torch

    from neuraltrain.utils import StandardScaler

    scaler = StandardScaler(dim=1)
    indices = np.asarray(indices)
    ends = list(range(0, len(indices), 64)) + [len(indices)]
    if len(indices) % 64 == 1 and len(ends) > 2:
        ends.pop(-2)
    for a, b in zip(ends[:-1], ends[1:]):
        scaler.partial_fit(torch.from_numpy(np.array(y[indices[a:b]], copy=True)))
    assert torch.isfinite(scaler._scale).all() and (scaler._scale > 0).all()
    return scaler


def _window_rows(loaders, reference):
    """Match native split windows to saved trigger IDs and assign tensor row indices."""
    import pandas as pd

    from ..eeg_language.prediction_export import window_table
    from ..eeg_language.window_tables import window_table_path

    frames = []
    offset = 0
    for split in ("train", "val", "test"):
        frame = window_table(loaders[split].dataset)
        frame["source_trigger_index"] = frame.index.astype(str)
        expected = pd.read_csv(
            window_table_path(reference / f"{split}_windows.csv", split),
            usecols=["event_id"],
        )
        if frame.event_id.tolist() != expected.event_id.tolist():
            raise ValueError(f"{split} windows disagree with the sentence reference")
        frame["trial_id"] = frame.timeline.astype(str) + ":" + frame.source_trigger_index
        frame["split"] = split
        frame["array_row"] = np.arange(offset, offset + len(frame))
        offset += len(frame)
        frames.append(
            frame[
                [
                    "event_id",
                    "trial_id",
                    "source_trigger_index",
                    "subject",
                    "timeline",
                    "text",
                    "split",
                    "window_start",
                    "window_duration",
                    "array_row",
                ]
            ]
        )
    sentence_windows = pd.concat(frames, ignore_index=True)
    if sentence_windows.event_id.duplicated().any():
        raise ValueError("Duplicate native EEG window IDs across splits")
    return sentence_windows


def _export_arrays(loaders, root, row_count, seed):
    """Write paired EEG and text tensors in train, validation and test window order."""
    import torch

    x_array = y_array = None
    offset = 0
    for split in ("train", "val", "test"):
        dataset = loaders[split].dataset
        ordered = torch.utils.data.DataLoader(
            dataset,
            batch_size=64,
            shuffle=False,
            num_workers=0,
            collate_fn=dataset.collate_fn,
            generator=torch.Generator().manual_seed(seed),
        )
        for batch in ordered:
            x = batch.data["neuro"].cpu().numpy()
            y = batch.data["target"].cpu().numpy()
            if y.ndim == 3 and y.shape[1] == 1:
                y = y[:, 0]
            if x.ndim != 3 or x.shape[-1] != 360 or y.shape != (len(x), 768):
                raise ValueError(
                    f"Unexpected native EEG or target dimensions: {x.shape}, {y.shape}"
                )
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite native sentence tensor")
            if x_array is None:
                x_array = np.lib.format.open_memmap(
                    root / "X.npy",
                    mode="w+",
                    dtype=np.float32,
                    shape=(row_count, *x.shape[1:]),
                )
                y_array = np.lib.format.open_memmap(
                    root / "Y.npy", mode="w+", dtype=np.float32, shape=(row_count, 768)
                )
            end = offset + len(x)
            x_array[offset:end] = x
            y_array[offset:end] = y
            offset = end
    if x_array is None or offset != row_count:
        raise ValueError("Exported tensor rows differ from the window table")
    x_array.flush()
    y_array.flush()
    return x_array, y_array


def prepare(
    dataset_dir="data/Hollenstein2018Zuco",
    reference_dir="results/sentence_reference",
    output_dir="storage/runs/zuco/sentence_calibration/prepared",
    seed=33,
    fractions_percent=(0, 1, 5, 10, 25, 100),
    max_target_slots=8,
    minimum_steps=20,
):
    """Export native ZuCo windows for held-person sentence calibration.

    Parameters
    ----------
    dataset_dir : str or pathlib.Path
        Root containing the Hollenstein2018Zuco study recordings.
    reference_dir : str or pathlib.Path
        Output from sentence_reference preparation. The event pickle must come
        from a trusted preparation run. Split CSVs identify each source window.
    output_dir : str or pathlib.Path
        Directory for float32 EEG (windows, channels, 360 samples at 120 Hz),
        GPT-2 sentence vectors (windows, 768), row table, schedules and scaler.
    seed : int
        Seed for pilot calibration text ranking and deterministic batch scheduling.
    fractions_percent : sequence of int
        Nested percentages of eligible held-person training texts.
    max_target_slots : int
        Upper bound on held-person window slots per 64-text adaptation batch.
    minimum_steps : int
        Lower bound on the common number of adaptation batches for all fractions.

    Returns
    -------
    dict
        Paths and array shapes for the exported calibration data. Only eligible
        source training rows contribute to the target scaler.
    """
    root = Path(output_dir)
    reference = Path(reference_dir)
    config = {
        "dataset_dir": str(dataset_dir),
        "reference_dir": str(reference_dir),
        "seed": seed,
        "fractions_percent": list(fractions_percent),
        "adaptation": {
            "max_target_slots": max_target_slots,
            "minimum_steps": minimum_steps,
        },
    }
    fractions = config["fractions_percent"]
    if not {0, 1, 100}.issubset(fractions) or any(not 0 <= p <= 100 for p in fractions):
        raise ValueError(
            "Calibration percentages must include 0, 1 and 100 and lie in [0, 100]"
        )
    if (root / "prepared.json").is_file():
        saved = json.loads((root / "prepared.json").read_text())
        if saved["config"] != config:
            raise ValueError(
                "An export with different settings already exists at output_dir"
            )
        saved["sentence_windows"] = str(sentence_windows_path(saved))
        return saved

    import pandas as pd

    from neuralbench.experiments.eeg_language.sentence import build_sentence_reference

    experiment = build_sentence_reference(
        dataset_dir=dataset_dir, output_dir=reference_dir
    )
    # Reuse the sentence_reference source events and verify every window against its export.
    events = pd.read_pickle(reference / "events.pkl")
    loaders = experiment.data.prepare(events=events)
    sentence_windows = _window_rows(loaders, reference)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sentence-calibration-", dir=root.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        contract = freeze_contract(config, sentence_windows, stage, schedule_root=root)
        x, y = _export_arrays(loaders, stage, len(sentence_windows), seed)
        scaler = fit_target_scaler(y, contract["source_train_rows"])
        np.savez(
            stage / "target_scaler.npz",
            mean=scaler._mean.numpy(),
            scale=scaler._scale.numpy(),
            n_source_examples=scaler._n_samples_seen,
        )
        saved = {
            "complete": True,
            "config": config,
            "shapes": {"X": list(x.shape), "Y": list(y.shape)},
            "sentence_windows": str(root / "sentence_windows.csv"),
            "contract": str(root / "contract.json"),
            "X": str(root / "X.npy"),
            "Y": str(root / "Y.npy"),
            "target_scaler": str(root / "target_scaler.npz"),
        }
        _save_json(stage / "prepared.json", saved)
        stage.rename(root)
    return saved
