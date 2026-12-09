"""ZuCo chronological training, validation, prefix and test supports."""

import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from ...artifact_paths import renamed_keyword


def read(path):
    """Read a JSON configuration or result.

    Parameters
    ----------
    path : path-like
        JSON file.

    Returns
    -------
    dict or list
        Decoded document.
    """
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=1)
def original_settings():
    """Settings used by archived calibration runs before these values were recorded."""
    path = (
        Path(__file__).resolve().parents[3]
        / "settings/configs/zuco/calibration_legacy_defaults.json"
    )
    return read(path)


def training_settings(config):
    """Return optimizer and stopping settings for current or archived participant folds."""
    if "training" in config:
        return config["training"]
    return original_settings()["training"]


def same_config(saved, current):
    """Compare saved trial selection, preprocessing and training settings."""
    original = original_settings()
    return {**original, **saved} == {**original, **current}


def save_json(path, value):
    """Write one complete scientific record atomically.

    Parameters
    ----------
    path : path-like
        Destination.
    value : dict or list
        Finite JSON-serializable record.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, path)


def support(frame):
    """Measure physical exposure within selected timelines.

    Parameters
    ----------
    frame : pandas.DataFrame
        Selected rows with timeline, text, trial_id, window_start and window_duration in seconds.

    Returns
    -------
    dict
        Windows, unique texts/trials, duration sum, union duration and collection span in seconds.
    """
    intervals = []
    for _, part in frame.groupby("timeline"):
        current = []
        for a, b in sorted(
            zip(part.window_start, part.window_start + part.window_duration)
        ):
            if current and a <= current[-1][1]:
                current[-1][1] = max(b, current[-1][1])
            else:
                current.append([float(a), float(b)])
        intervals.extend(current)
    # Accumulate in the interval order used by the original exposure calculation.
    union_seconds = 0.0
    for start, stop in intervals:
        union_seconds += stop - start
    return {
        "windows": len(frame),
        "text_groups": int(frame.text.nunique()),
        "original_trials": int(frame.trial_id.nunique()),
        "sum_window_seconds": float(frame.window_duration.sum()),
        "union_raw_support_seconds": union_seconds,
        "collection_span_seconds": (
            float(
                (frame.window_start + frame.window_duration).max()
                - frame.window_start.min()
            )
            if len(frame)
            else 0.0
        ),
    }


@renamed_keyword("manifest", "sentence_windows")
def freeze(config, sentence_windows, eeg_events):
    """Select the first metadata-eligible recording for each held participant.

    Parameters
    ----------
    config : dict
        Fraction of each recording available as prefix and minimum TRAIN/TEST support.
    sentence_windows : pandas.DataFrame
        Native text-held-out split, unique event IDs and ordered window rows.
    eeg_events : pandas.DataFrame
        One raw EEG event per timeline, with start and duration in seconds.

    Returns
    -------
    dict
        Per-participant source TRAIN/VAL and personal prefix/later TEST row identities.
    """
    assert sentence_windows.event_id.is_unique
    assert (sentence_windows.groupby("text").split.nunique() == 1).all()
    records = eeg_events.set_index("timeline")
    if not records.index.is_unique:
        raise ValueError("Expected one raw record per timeline")
    persons = sorted(sentence_windows.subject.unique())
    contracts = []
    coverage = []
    for person in persons:
        candidates = []
        for timeline, part in sentence_windows.loc[
            sentence_windows.subject == person
        ].groupby("timeline", sort=True):
            event = records.loc[timeline]
            cutoff = float(event.start) + config["prefix_record_fraction"] * float(
                event.duration
            )
            end = part.window_start + part.window_duration
            prefix = part.loc[
                (part.split == "train") & part.fit_eligible & (end <= cutoff)
            ]
            test = part.loc[(part.split == "test") & (part.window_start >= cutoff)]
            eligible = (
                prefix.text.nunique() >= config["minimum_prefix_text_groups"]
                and len(test) >= config["minimum_later_test_windows"]
            )
            coverage.append(
                {
                    "subject": person,
                    "timeline": timeline,
                    "cutoff": cutoff,
                    "prefix_text_groups": int(prefix.text.nunique()),
                    "later_test_windows": len(test),
                    "eligible": bool(eligible),
                }
            )
            if eligible:
                candidates.append((timeline, cutoff, prefix, test))
        if not candidates:
            contracts.append(
                {
                    "subject": person,
                    "eligible": False,
                    "reason": "no_timeline_with_frozen_minimum_prefix_and_later_test",
                }
            )
            continue
        timeline, cutoff, prefix, test = candidates[0]
        source = sentence_windows.loc[
            (sentence_windows.subject != person) & sentence_windows.fit_eligible
        ]
        val = sentence_windows.loc[
            (sentence_windows.subject != person) & (sentence_windows.split == "val")
        ]
        assert not set(source.subject) & {person}
        assert not set(prefix.text) & set(test.text)
        assert (prefix.window_start + prefix.window_duration <= cutoff).all()
        assert (test.window_start >= cutoff).all()
        assert source.text.nunique() >= 64 and len(val)
        contracts.append(
            {
                "subject": person,
                "eligible": True,
                "timeline": timeline,
                "prefix_cutoff": cutoff,
                "prefix_rows": prefix.array_row.tolist(),
                "prefix_event_ids": prefix.event_id.tolist(),
                "test_rows": test.array_row.tolist(),
                "test_event_ids": test.event_id.tolist(),
                "source_train_rows": source.array_row.tolist(),
                "source_val_rows": val.array_row.tolist(),
                "prefix_exposure": support(prefix),
                "test_exposure": support(test),
                "prefix_span_definition": "Selected native TRAIN windows wholly inside first quarter of this raw record; identical EEG windows for unlabeled/labeled arms, labels hidden in unlabeled arm.",
                "chronology": "Within the selected raw record only; no calendar order inferred across tasks/blocks/runs.",
            }
        )
    result = {
        "config": config,
        "contracts": contracts,
        "timeline_eligibility": coverage,
        "participants_total": len(persons),
        "participants_eligible": sum(c["eligible"] for c in contracts),
        "candidate_selection": "Lexicographically first eligible timeline per person; frozen metadata-only criteria.",
        "all_arms_same_test_ids": True,
        "test_outcomes_read": False,
    }
    return result


@renamed_keyword("manifest", "sentence_windows")
def check_access(contract, arm, fit_rows, sentence_windows, purpose="input_transform"):
    """Check a fitting operation against its allowed trial support.

    Parameters
    ----------
    contract : dict
        Single-participant access design.
    arm : str
        Source-only, unlabeled-prefix, labeled-prefix or retrospective condition.
    fit_rows : sequence of int
        Unique row indices used for the operation.
    sentence_windows : pandas.DataFrame
        Native windows, including split and physical start/duration in seconds.
    purpose : str
        Input, target, model or retrospective EEG transformation.
    """
    arms = {
        "no_extra_target",
        "earlier_unlabeled_prefix",
        "same_prefix_labeled",
        "whole_record_offline_reference",
    }
    purposes = {
        "input_transform",
        "model_training",
        "target_scaler",
        "offline_target_input_transform",
    }
    if arm not in arms or purpose not in purposes:
        raise ValueError("Unknown arm or fit purpose")
    ids = set(int(i) for i in fit_rows)
    if len(ids) != len(fit_rows):
        raise ValueError("Fit inputs require unique row IDs; exposure belongs in sampler")
    if not ids <= set(sentence_windows.array_row):
        raise ValueError("Unknown fitted row ID")
    if purpose == "offline_target_input_transform":
        if arm != "whole_record_offline_reference":
            raise ValueError("Offline access requires explicit reference arm")
        permitted = set(
            sentence_windows.loc[
                (sentence_windows.subject == contract["subject"])
                & (sentence_windows.timeline == contract["timeline"]),
                "array_row",
            ]
        )
        if not ids <= permitted:
            raise ValueError("Offline reference exceeds selected raw record")
        return
    allowed = set(contract["source_train_rows"])
    if purpose == "input_transform" and arm in {
        "earlier_unlabeled_prefix",
        "same_prefix_labeled",
    }:
        allowed.update(contract["prefix_rows"])
    if purpose == "model_training" and arm == "same_prefix_labeled":
        allowed.update(contract["prefix_rows"])
    if not ids <= allowed:
        raise ValueError("Fit rows exceed permitted source TRAIN/prefix scope")
    rows = sentence_windows.loc[sentence_windows.array_row.isin(ids)]
    target_rows = set(rows.loc[rows.subject == contract["subject"], "array_row"])
    if ids & set(contract["test_rows"]):
        raise ValueError("Future test rows entered a fitted transform")
    if target_rows:
        part = rows.loc[rows.array_row.isin(target_rows)]
        if not (
            part.window_start + part.window_duration <= contract["prefix_cutoff"]
        ).all():
            raise ValueError("Future raw support entered the prefix")
