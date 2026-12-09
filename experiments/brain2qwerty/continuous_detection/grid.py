"""Prepare fixed-clock MEG windows and observable press support for a SpanishBCBL record."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from neuralset.dataloader import SegmentDataset

    from ..decoder_training.study import Pinet2024Meg


import json
import math
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ...artifact_paths import renamed_path

_DEFAULT_CONFIG = "settings/configs/brain2qwerty/continuous_detection_grid.json"


def load_grid_settings(path: str | Path) -> dict:
    """Read grid inputs, including settings formerly fixed in code."""
    config = json.loads(Path(path).read_text())
    keys = ("expected_sentences", "press_guard_seconds")
    if any(key not in config for key in keys):
        defaults = json.loads(
            (Path(__file__).resolve().parents[3] / _DEFAULT_CONFIG).read_text()
        )
        for key in keys:
            config.setdefault(key, defaults[key])
    return config


def merge(spans: Iterable[Sequence[float]]) -> list[list[float]]:
    """Merge overlapping or touching half-open time intervals.

    Parameters
    ----------
    spans : iterable of pairs of float
        Start and stop times in seconds on the recording clock.

    Returns
    -------
    list of list of float
        Disjoint, sorted intervals with positive duration.
    """
    answer: list[list[float]] = []
    for lo, hi in sorted((lo, hi) for lo, hi in spans):
        assert math.isfinite(lo) and math.isfinite(hi) and hi >= lo
        if hi == lo:
            continue
        if answer and lo <= answer[-1][1]:
            answer[-1][1] = max(hi, answer[-1][1])
        else:
            answer.append([lo, hi])
    return answer


def subtract(lo: float, hi: float, spans: Iterable[Sequence[float]]) -> list[list[float]]:
    """Find the observable pieces of one interval.

    Parameters
    ----------
    lo, hi : float
        Start and stop time in seconds.
    spans : iterable of pairs of float
        Time intervals to exclude.

    Returns
    -------
    list of list of float
        Parts of [lo, hi) outside the merged exclusions.
    """
    result, cursor = [], lo
    for a, b in merge(spans):
        a, b = max(a, lo), min(b, hi)
        if b <= lo or a >= hi:
            continue
        if a > cursor:
            result.append([cursor, a])
        cursor = max(cursor, b)
    if cursor < hi:
        result.append([cursor, hi])
    return result


def in_spans(value: float, spans: Iterable[Sequence[float]]) -> bool:
    """Test membership in half-open recording intervals.

    Parameters
    ----------
    value : float
        Time in seconds.
    spans : iterable of pairs of float
        Intervals on the same recording clock.

    Returns
    -------
    bool
        Whether a span contains the supplied time.
    """
    return any(lo <= value < hi for lo, hi in spans)


def grid(
    start: float, stop: float, stride: float, before: float, after: float
) -> list[float]:
    """Place complete neural windows on a clock anchored at trial perception.

    Parameters
    ----------
    start, stop : float
        Acquisition-aligned trial boundaries in seconds.
    stride : float
        Spacing in seconds between window centers.
    before, after : float
        Extent in seconds on each side of a center.

    Returns
    -------
    list of float
        Center times for windows fully contained within the boundaries.
    """
    count = max(0, int(math.floor((stop - start) / stride + 1e-9)) + 1)
    return [
        start + k * stride
        for k in range(count)
        if start + k * stride - before >= start - 1e-10
        and start + k * stride + after <= stop + 1e-10
    ]


def trial_blocks(
    log: list[dict],
    aligned_log_times: dict,
    raw_start: float,
    raw_stop: float,
    split_by_trial: dict,
) -> list[dict]:
    """Recover trial boundaries from first perception events in the original log.

    Parameters
    ----------
    log : list of dict
        Source rows with index, trial_id and is_percep fields.
    aligned_log_times : dict
        Original log index to acquisition time in seconds.
    raw_start, raw_stop : float
        Recording bounds in seconds.
    split_by_trial : dict
        Original trial identifiers mapped to native sentence identities and splits.

    Returns
    -------
    list of dict
        One record per trial with start, stop, split, eligibility and exclusion reason.
        Missing perception boundaries exclude neighboring ambiguous support.
    """
    first: dict[int, int] = {}
    first_log: dict[int, int] = {}
    for row in log:
        first_log.setdefault(row["trial_id"], row["index"])
        if row["is_percep"]:
            first.setdefault(row["trial_id"], row["index"])
    assert first, "No perception-defined blocks"
    order = sorted(first_log, key=lambda trial: first_log[trial])
    blocks = []
    for index, trial in enumerate(order):
        source = first.get(trial)
        has_next = index + 1 < len(order)
        next_source = first.get(order[index + 1]) if has_next else None
        start = aligned_log_times.get(source)
        stop = aligned_log_times.get(next_source) if has_next else raw_stop
        reason = None
        if start is None or stop is None:
            reason = "missing_first_perception_boundary"
        elif not raw_start <= start < stop <= raw_stop:
            raise ValueError("Perception block outside recording or nonpositive")
        elif trial in (0, 1):
            reason = "native_practice_trial"
        elif trial not in split_by_trial:
            reason = "unmapped_or_zero_retained_native_keys"
        mapping = split_by_trial.get(trial, {})
        blocks.append(
            dict(
                trial_id=trial,
                first_trial_log_index=first_log[trial],
                first_perception_log_index=source,
                next_first_perception_log_index=next_source,
                start=start,
                stop=stop,
                split=mapping.get("split"),
                sentence_uid=mapping.get("sentence_uid"),
                eligible=reason is None,
                exclusion_reason=reason,
            )
        )
    return blocks


def exposure(
    block: dict,
    observed: list[dict],
    unknown: list[list[float]],
    *,
    stride: float,
    before: float,
    after: float,
    tolerance: float,
) -> dict:
    """Partition valid prediction and key-free exposure in one eligible trial.

    Parameters
    ----------
    block : dict
        Acquisition-aligned trial boundaries, trial identity and eligibility.
    observed : list of dict
        Presses with recording time, trial identity and native key code.
    unknown : list of pairs of float
        Intervals in seconds excluded because recording and log events disagree.
    stride, before, after, tolerance : float
        Fixed-grid spacing, query extents and key-matching tolerance in seconds.

    Returns
    -------
    dict
        Valid grid centers, observed presses, exposure spans and durations in seconds.
        Supported and unsupported observed presses are counted separately.
    """
    assert block["eligible"]
    lo, hi = block["start"] + before, block["stop"] - after
    if hi <= lo:
        return dict(
            status="nonestimable_short_perception_block",
            grid=[],
            truths=[],
            scored_spans=[],
            key_free_spans=[],
            exposure_seconds=0.0,
        )
    candidates = grid(block["start"], block["stop"], stride, before, after)
    # An observed key assigned by the original log to another trial is not a
    # negative example. Its entire candidate-window neighborhood is unknown.
    foreign = [
        p
        for p in observed
        if block["start"] <= p["time"] < block["stop"]
        and p["trial_id"] != block["trial_id"]
    ]
    forbidden = merge(
        unknown
        + [
            [p["time"] - after - tolerance, p["time"] + before + tolerance]
            for p in foreign
        ]
    )
    spans = subtract(lo, hi, forbidden)
    truth = [p for p in observed if in_spans(p["time"], spans)]
    assert all(p["trial_id"] == block["trial_id"] for p in truth)
    valid_grid = [t for t in candidates if in_spans(t, spans)]
    key_guard = [[p["time"] - tolerance, p["time"] + tolerance] for p in observed]
    free = [piece for a, b in spans for piece in subtract(a, b, key_guard)]
    return dict(
        status="ready",
        grid=valid_grid,
        truths=truth,
        scored_spans=spans,
        key_free_spans=free,
        exposure_seconds=sum(b - a for a, b in spans),
        observed_key_free_seconds=sum(b - a for a, b in free),
        candidate_grid_before_unknown_exclusion=len(candidates),
        excluded_candidate_grid=len(candidates) - len(valid_grid),
        unknown_or_foreign_seconds=hi - lo - sum(b - a for a, b in spans),
        foreign_trial_press_guards=len(foreign),
        supported_truths=sum(p["code"] >= 0 for p in truth),
        unsupported_truths=sum(p["code"] < 0 for p in truth),
    )


def native_data(cfg: dict) -> tuple:
    """Open native extractors and verify the keystroke identities across the full cohort.

    Parameters
    ----------
    cfg : dict
        Grid settings specifying the native configuration, dataset root, cache,
        split parquet table and subject/session/task recording metadata.

    Returns
    -------
    tuple
        Native Brain2Qwerty experiment, loaders keyed by train/val/test and mapping
        from trial number to sentence UID and split on the selected recording.
        The split table includes held-out identities. This function reads metadata
        and prepares native extractors without evaluating held-out query tensors.
    """
    import pandas as pd

    from ..decoder_training.experiment import KeystrokeExperiment

    native = json.loads(Path(cfg["native_config"]).read_text())
    data = native["data"]
    data["study"]["path"] = str(Path(cfg["dataset_root"]).resolve())
    for cache in (
        data["study"]["infra"],
        data["study"]["infra_timelines"],
        data["neuro"]["infra"],
    ):
        cache.update(folder=str(Path(cfg["cache_dir"]).resolve()), mode="read-only")
    data["neuro"]["mne_cpus"] = 1
    xp = KeystrokeExperiment(**native)
    loaders = xp.data.build()
    columns = ["button_UID", "sentence_UID", "timeline", "split"]
    split_path = (
        cfg["keystroke_splits"] if "keystroke_splits" in cfg else cfg["split_manifest"]
    )
    split_path = renamed_path(
        split_path, "keystroke_splits.parquet", "full_cohort_split_manifest.parquet"
    )
    expected = pd.read_parquet(split_path, columns=columns).astype(str)
    records = []
    for split, loader in loaders.items():
        dataset = cast("SegmentDataset", loader.dataset)
        if len(dataset) != cfg["native_counts"][split]:
            raise ValueError(f"Unexpected number of native {split} keystrokes")
        for seg in dataset.segments:
            trigger = seg.trigger
            if trigger is None:
                raise ValueError(f"Missing trigger for native {split} keystroke")
            item = trigger.to_dict()
            item.update(trigger.extra)
            records.append({key: str(item[key]) for key in columns})
    current = pd.DataFrame(records, columns=columns).set_index("button_UID").sort_index()
    frozen = expected.set_index("button_UID").sort_index()
    if (
        not frozen.index.is_unique
        or expected.sentence_UID.nunique() != cfg["expected_sentences"]
        or set(loaders) != set(cfg["native_counts"])
        or not current.equals(frozen)
    ):
        raise ValueError(
            "The full-cohort native key identities and splits differ from the reference"
        )
    selected = expected[expected.timeline == cfg["record"]["timeline"]]
    split_by_trial = {}
    for uid, rows in selected.groupby("sentence_UID", sort=True):
        assert rows.split.nunique() == 1
        suffix = (
            "_"
            + cfg["record"]["subject"]
            + "_"
            + str(cfg["record"]["session"])
            + "_"
            + cfg["record"]["task"]
        )
        assert uid.endswith(suffix)
        raw_trial = float(uid[: -len(suffix)])
        trial = int(raw_trial)
        assert trial == raw_trial
        assert trial not in split_by_trial
        split_by_trial[trial] = dict(sentence_uid=uid, split=str(rows.split.iloc[0]))
    assert set(r["split"] for r in split_by_trial.values()) >= {"train", "val"}
    return xp, loaders, split_by_trial


def observed_source(cfg: dict, source: Pinet2024Meg, split_by_trial: dict) -> tuple:
    """Align acquisition triggers with key presses and perception boundaries.

    Parameters
    ----------
    cfg : dict
        Source subject, session and task metadata and unknown-event guard in seconds.
    source : Pinet2024Meg
        Native Brain2Qwerty study used to read the raw recording and behavioral log.
    split_by_trial : dict
        Selected recording's native sentence identities and split assignments.

    Returns
    -------
    tuple
        Trial blocks, observed presses, unknown intervals and alignment counts.
        Key codes are exposed only for eligible training and validation trials.
    """
    import numpy as np

    from neuralset import utils as nutils

    from ..decoder_training.decoding import BUTTON_MAPPING
    from ..decoder_training.keylog import clean_button

    r = cfg["record"]
    timeline = {k: r[k] for k in ("subject", "session", "task")}
    # Native parser uses raw logged presses, before cue matching and metadata filtering.
    log = (
        source.keyboard_log(timeline)
        .read()
        .query("is_percep or pressed")
        .reset_index(drop=True)
    )
    with closing(source._load_raw(timeline)) as raw:
        acquisition = source.acquisition_events(raw)
        raw_start = raw.first_samp / raw.info["sfreq"]
        raw_stop = raw_start + raw.n_times / raw.info["sfreq"]
    i, j = map(
        lambda a: np.asarray(a, dtype=int),
        nutils.match_list(acquisition.trigger.values, log.trigger.values),
    )
    if not len(i) or not np.all(np.diff(i) > 0) or not np.all(np.diff(j) > 0):
        raise ValueError(
            "Acquisition and log matches must be nonempty and strictly increasing"
        )
    missing_log = np.setdiff1d(np.arange(len(log)), j)
    extra = np.setdiff1d(np.arange(len(acquisition)), i)
    if len(missing_log) >= 650:
        raise ValueError("Native missing-log alignment limit exceeded")
    aligned = {int(b): float(acquisition.start.iloc[a]) for a, b in zip(i, j)}
    schedule_log = [
        dict(index=k, trial_id=int(trial), is_percep=bool(perception))
        for k, (trial, perception) in enumerate(zip(log["trial_id"], log["is_percep"]))
    ]
    blocks = trial_blocks(schedule_log, aligned, raw_start, raw_stop, split_by_trial)
    permitted_trials = {
        b["trial_id"] for b in blocks if b["eligible"] and b["split"] in ("train", "val")
    }
    guard = cfg["unknown_guard_seconds"]
    unknown = [
        [float(t) - guard, float(t) + guard] for t in acquisition.start.iloc[extra]
    ]
    unlocated = dict(press=0, perception=0)
    for pos in missing_log:
        row = log.iloc[pos]
        if not (row.is_percep or (row.is_key and row.pressed)):
            continue
        unlocated["press" if row.is_key else "perception"] += 1
        anchor = int(np.searchsorted(j, pos))
        lo = float(acquisition.start.iloc[i[anchor - 1]]) if anchor else raw_start
        hi = float(acquisition.start.iloc[i[anchor]]) if anchor < len(i) else raw_stop
        unknown.append([lo - guard, hi + guard])
    observed = []
    for a, b in zip(i, j):
        row = log.iloc[b]
        if not (row.is_key and row.pressed):
            continue
        trial = int(row.trial_id)
        # TEST/out-of-scope key identities remain inaccessible; their times can guard borders.
        permitted = trial in permitted_trials
        code = BUTTON_MAPPING.get(clean_button(str(row.key)), -1) if permitted else -1
        observed.append(
            dict(
                time=float(acquisition.start.iloc[a]),
                trial_id=trial,
                code=int(code),
                event_id=f"{r['timeline']}:acquired-{a}",
                key_identity_accessed=permitted,
            )
        )
    return (
        blocks,
        observed,
        merge(unknown),
        dict(
            raw_start=raw_start,
            raw_stop=raw_stop,
            matched_acquisition=len(i),
            extra_acquisition=len(extra),
            missing_log=len(missing_log),
            unlocated=unlocated,
            observed_presses=len(observed),
            key_codes_access_scope="eligible TRAIN/VAL only",
        ),
    )


def prepare_grid_windows(
    config: str | Path = _DEFAULT_CONFIG,
) -> dict:
    """Export native MEG windows on a fixed perception-anchored clock.

    Parameters
    ----------
    config : str or pathlib.Path
        Path to a grid settings JSON. Input and output paths are relative to the
        working directory. Supply the complete native cohort split table and
        signal cache from the corresponding Brain2Qwerty preparation.

    Returns
    -------
    dict
        Per-split counts and exposure durations in seconds. The output directory
        contains grid_times_and_events.json and profile_grid_windows.npz. The
        neuro array has shape (windows, channels, time samples), ordered by train
        then validation. Each entry in grid_rows gives the center of one window.
        The reference exports 32 windows per split from 50-Hz signals, spanning
        0.2 s before and 0.3 s after each center.
    """
    import numpy as np
    import torch

    cfg = load_grid_settings(config)
    output = Path(cfg["output"])
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if (
        cfg["stride_seconds"] <= 0
        or cfg["unknown_guard_seconds"] < 0
        or min(cfg["retained_keys_per_split"], cfg["grid_windows_per_split"]) < 1
    ):
        raise ValueError("Invalid stride, guard, or number of windows")
    xp, loaders, split_by_trial = native_data(cfg)
    blocks, observed, unknown, alignment = observed_source(
        cfg, xp.data.study, split_by_trial
    )
    cells = []
    for block in blocks:
        if not block["eligible"] or block["split"] not in ("train", "val"):
            continue
        cell = exposure(
            block,
            observed,
            unknown,
            stride=cfg["stride_seconds"],
            before=-xp.data.start,
            after=xp.data.start + xp.data.duration,
            tolerance=cfg["press_guard_seconds"],
        )
        assert all(t["key_identity_accessed"] for t in cell["truths"])
        cells.append(dict(block=block, **cell))
    parity = []
    grid_rows = []
    values = []
    for split in ("train", "val"):
        dataset = loaders[split].dataset
        selected = [
            (k, seg)
            for k, seg in enumerate(dataset.segments)
            if str(seg.trigger.timeline) == cfg["record"]["timeline"]
        ][: cfg["retained_keys_per_split"]]
        if len(selected) < cfg["retained_keys_per_split"]:
            raise ValueError(f"Too few retained {split} keystrokes")
        for k, seg in selected:
            native = dataset[k].data["neuro"][0]
            meg = [e for e in seg.ns_events if e.type == "Meg"]
            assert len(meg) == 1
            direct = xp.data.neuro(meg, start=seg.start, duration=seg.duration)
            if not torch.equal(native, direct):
                raise ValueError("Native segment and direct extractor tensors differ")
            parity.append(
                dict(
                    split=split,
                    button_uid=str(seg.trigger.extra["button_UID"]),
                    shape=list(native.shape),
                    bitwise_equal=True,
                )
            )
        meg = [e for e in selected[0][1].ns_events if e.type == "Meg"]
        schedule = [
            (cell["block"]["sentence_uid"], t)
            for cell in cells
            if cell["block"]["split"] == split
            for t in cell["grid"]
        ]
        chosen = schedule[: cfg["grid_windows_per_split"]]
        if len(chosen) < cfg["grid_windows_per_split"]:
            raise ValueError(f"Too few eligible fixed-grid {split} queries")
        for uid, t in chosen:
            direct = xp.data.neuro(
                meg, start=t + xp.data.start, duration=xp.data.duration
            )
            if direct.shape != native.shape or not torch.isfinite(direct).all():
                raise ValueError("Invalid fixed-grid MEG window")
            values.append(direct.numpy())
            grid_rows.append(
                dict(
                    split=split,
                    sentence_uid=uid,
                    time=t,
                    query_start=t + xp.data.start,
                    query_duration=xp.data.duration,
                )
            )
    support = dict(
        record=cfg["record"],
        blocks=blocks,
        cells=cells,
        unknown_intervals=unknown,
        alignment=alignment,
        retained_key_tensor_parity=parity,
        grid_rows=grid_rows,
        native_extractor_recipe=json.loads(Path(cfg["native_config"]).read_text())[
            "data"
        ]["neuro"],
        source_split_join=f"immutable original {cfg['expected_sentences']} sentence_UID table; full native key/split identity parity",
        access={"splits": ["train", "val"], "TEST_query_tensors_or_scoring": False},
    )
    summary = dict(
        retained_key_parity_rows=len(parity),
        fixed_grid_query_rows=len(values),
        splits={
            split: dict(
                blocks=sum(c["block"]["split"] == split for c in cells),
                grid_rows=sum(
                    len(c["grid"]) for c in cells if c["block"]["split"] == split
                ),
                observed_positive_keys=sum(
                    len(c["truths"]) for c in cells if c["block"]["split"] == split
                ),
                exposure_seconds=sum(
                    c["exposure_seconds"] for c in cells if c["block"]["split"] == split
                ),
            )
            for split in ("train", "val")
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as folder:
        dest = Path(folder)
        (dest / "grid_times_and_events.json").write_text(
            json.dumps(support, indent=2, allow_nan=False)
        )
        np.savez_compressed(dest / "profile_grid_windows.npz", neuro=np.stack(values))
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        dest.rename(output)
    return summary
