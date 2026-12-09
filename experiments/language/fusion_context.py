"""Build an auditable annotation-derived past-context interface (no model calls).

The input table lists EEG windows for a single split.  Features contain
opaque query IDs and text; identities, time guards and source provenance stay in
a separate audit file.  Gold past text is explicitly an oracle condition.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TypedDict

from ..artifact_paths import renamed_keyword
from .window_tables import window_table_path

REGIME = "oracle_past_transcript"
REGIMES = {REGIME, "task_only"}
# Literal task-controller labels already present in TRAIN/VAL metadata.  Do not
# invent an instruction or expose block/run identifiers as answer lookup keys.
SENTENCE_TASK_PREFIXES = {
    "task1-SR": "Task: task1-SR.",
    "task2-NR": "Task: task2-NR.",
    "task3-TSR": "Task: task3-TSR.",
}
ALIASES = {
    "word_family": "word_family",
    "speech": "speech_nemar31",
    "speech_nemar31": "speech_nemar31",
    "sentence": "sentence",
}


class _SourceEvent(TypedDict):
    source_id: str
    event_id: str
    start: float
    stop: float
    text: str
    group: tuple[str, ...]


def opaque_query_id(event_id: str) -> str:
    """Return the pseudonymous key used by archived language-model scores.

    Native event IDs include recording and timing information that the predictor
    must not see. The separate audit table retains the mapping to the EEG rows.
    """
    return hashlib.sha256(event_id.encode("utf-8")).hexdigest()[:24]


def _required(row: dict, key: str) -> str:
    value = row.get(key, "")
    if value is None or not str(value).strip():
        raise ValueError(f"Missing required window table field: {key}")
    return str(value)


def _number(row: dict, key: str) -> float:
    try:
        value = float(_required(row, key))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric window table field: {key}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite window table field: {key}")
    return value


def _source_identity(row: dict) -> str:
    """Identify an original event, not its potentially repeated EEG windows."""
    if row.get("source_event_id", "").strip():
        return str(row["source_event_id"])
    index = next(
        (row[k] for k in ("Index", "index", "Unnamed: 0") if row.get(k, "").strip()), None
    )
    if index is None:
        # The native query ID appends window start/duration as float.hex().
        pieces = row["event_id"].rsplit(":", 3)
        if len(pieces) != 4 or pieces[0] != row["timeline"]:
            raise ValueError(
                "Original event index/source_event_id required for deduplication"
            )
        try:
            if not all(math.isfinite(float.fromhex(v)) for v in pieces[-2:]):
                raise ValueError
        except ValueError as exc:
            raise ValueError("Invalid native window identity") from exc
        index = pieces[1]
    return f"{row['timeline']}:{index}"


def _group(row: dict[str, str], task: str) -> tuple[str, ...]:
    common = (row["split"], row["subject"], row["timeline"], row.get("task", ""))
    if task == "sentence":
        return common
    return common + (
        _required(row, "sequence_id"),
        row.get("condition", ""),
        row.get("audio_segment", ""),
    )


def _atomic_json(path: Path, value: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_window_rows(path: str | Path) -> list[dict[str, str]]:
    """Read the ordered EEG windows for one benchmark split.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV with original event IDs, participant IDs, annotations and window
        intervals.

    Returns
    -------
    list of dict
        One row per EEG window in source order. Numeric fields retain their string
        representation.
    """
    with window_table_path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


read_manifest_rows = read_window_rows  # Earlier name for callers reading saved runs.


@renamed_keyword("manifest_path", "window_table")
def build_context(
    task: str,
    window_table: str | Path,
    output_dir: str | Path,
    regime: str = REGIME,
    *,
    rows: list[dict[str, str]] | None = None,
) -> dict:
    """Construct candidate-independent histories from completed, same-split annotations.

    Parameters
    ----------
    task : str
        Word family, speech or sentence decoding task.
    window_table : str or pathlib.Path
        CSV listing EEG windows and original annotation times in seconds.
    output_dir : str or pathlib.Path
        Directory for model features, event provenance and coverage.
    regime : str
        Use oracle_past_transcript or the supplied task_only sentence label.
    rows : list of dict, optional
        Preloaded rows in window table order, reusable across access regimes.

    Returns
    -------
    dict
        Coverage and input identities. Each EEG window gets a query ID, including
        windows with empty histories.
    """
    if task not in ALIASES:
        raise ValueError(f"Unsupported context task: {task}")
    if regime not in REGIMES:
        raise ValueError(f"Unsupported context-access regime: {regime}")
    task = ALIASES[task]
    window_table = window_table_path(window_table)
    output_dir = Path(output_dir)
    if rows is None:
        rows = read_window_rows(window_table)
    if not rows:
        raise ValueError("Empty EEG window table")

    splits: set[str] = set()
    event_ids: set[str] = set()
    query_ids: set[str] = set()
    groups: defaultdict[tuple[str, ...], list[_SourceEvent]] = defaultdict(list)
    sources: dict[tuple[str, str, str], _SourceEvent] = {}
    expected_type = "Sentence" if task == "sentence" else "Word"
    queries = []
    for row in rows:
        for name in ("event_id", "subject", "timeline", "split", "type", "text"):
            _required(row, name)
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {row['split']}")
        splits.add(row["split"])
        if row["type"] != expected_type:
            raise ValueError(f"Expected only {expected_type} consumer events")
        if (
            regime == "task_only"
            and task == "sentence"
            and row.get("task") not in SENTENCE_TASK_PREFIXES
        ):
            raise ValueError(
                "Unknown Sentence task label; no invented task instruction allowed"
            )
        event_id = row["event_id"]
        query_id = opaque_query_id(event_id)
        if event_id in event_ids or query_id in query_ids:
            raise ValueError("Duplicate event_id or opaque query ID collision")
        event_ids.add(event_id)
        query_ids.add(query_id)
        start, stop = _number(row, "start"), _number(row, "stop")
        if stop < start:
            raise ValueError("Source event ends before it starts")
        group = _group(row, task)
        source_id = _source_identity(row)
        source_key = (row["subject"], row["timeline"], source_id)
        event: _SourceEvent = {
            "source_id": source_id,
            "event_id": event_id,
            "start": start,
            "stop": stop,
            "text": row["text"],
            "group": group,
        }
        if source_key in sources:
            original = sources[source_key]
            if (
                original["start"] != start
                or original["stop"] != stop
                or original["text"] != row["text"]
                or original["group"] != group
            ):
                raise ValueError("Conflicting rows for one original source event")
            # Stable representative even if input consumer rows are reordered.
            original["event_id"] = min(original["event_id"], event_id)
        else:
            sources[source_key] = event
            groups[group].append(event)
        queries.append((row, query_id, group, source_id, start))
    if len(splits) != 1:
        raise ValueError("Context adapter requires exactly one split per window table")
    for events in groups.values():
        events.sort(key=lambda event: (event["start"], event["source_id"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = []
    nonempty, nonempty_context, ongoing_predecessor, past_but_empty = 0, 0, 0, 0
    contexts, subjects = set(), set()
    try:
        handles = []
        for filename in ("features.jsonl", "audit.jsonl"):
            fd, name = tempfile.mkstemp(prefix=f".{filename}.", dir=output_dir)
            temporary.append((name, output_dir / filename))
            handles.append(os.fdopen(fd, "w"))
        with handles[0] as features, handles[1] as audit:
            for row, query_id, group, current_source_id, cutoff in queries:
                past = (
                    [
                        event
                        for event in groups[group]
                        if event["source_id"] != current_source_id
                        and event["start"] < cutoff
                    ]
                    if regime == REGIME
                    else []
                )
                completed = [event for event in past if event["stop"] <= cutoff]
                selected = completed[-1:] if task == "sentence" else completed
                blocked_immediate = bool(past and past[-1]["stop"] > cutoff)
                context = " ".join(event["text"].strip() for event in selected)
                if regime == "task_only":
                    # Word/Speech have no variable task label in this contract;
                    # their constant condition is the empty-history prior P.
                    context = (
                        SENTENCE_TASK_PREFIXES[row["task"]] if task == "sentence" else ""
                    )
                if any(
                    event["source_id"] == current_source_id
                    or event["start"] >= cutoff
                    or event["stop"] > cutoff
                    for event in selected
                ):
                    raise AssertionError("Current/future source passed context guard")
                payload = {
                    "query_id": query_id,
                    "context_text": context,
                    "regime": regime,
                }
                provenance = {
                    "event_id": row["event_id"],
                    "query_id": query_id,
                    "subject": row["subject"],
                    "timeline": row["timeline"],
                    "task": row.get("task", ""),
                    "split": row["split"],
                    "cutoff": cutoff,
                    "cutoff_definition": "current original target event onset (not window start)",
                    "query_source_id": current_source_id,
                    "source_event_ids": [event["event_id"] for event in selected],
                    "source_annotation_ids": [event["source_id"] for event in selected],
                    "source_starts": [event["start"] for event in selected],
                    "source_stops": [event["stop"] for event in selected],
                    "sequence_id": row.get("sequence_id", ""),
                    "audio_segment": row.get("audio_segment", ""),
                    "regime": regime,
                    "history_events": len(selected),
                    "past_events_available": len(past),
                    "past_events_not_completed": len(past) - len(completed),
                    "latest_available_past_event_not_completed": blocked_immediate,
                }
                features.write(
                    json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
                )
                audit.write(
                    json.dumps(provenance, ensure_ascii=False, allow_nan=False) + "\n"
                )
                nonempty += bool(selected)
                nonempty_context += bool(context)
                ongoing_predecessor += blocked_immediate
                past_but_empty += bool(past and not selected)
                contexts.add(context)
                subjects.add(row["subject"])
        for temporary_path, final_path in temporary:
            os.replace(temporary_path, final_path)
    finally:
        for temporary_path, _ in temporary:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)

    limitations = [
        "The supplied window table determines which events from this split can contribute context.",
        "Context cutoff is target onset; the existing EEG input can contain post-onset signal.",
        "No token cap is applied here; the fixed LM scorer applies its candidate-independent prefix cap.",
    ]
    if regime == "task_only":
        rule = (
            "literal known task-controller label only"
            if task == "sentence"
            else "constant task context merged with empty-history prior P"
        )
        limitations.append(
            "Task labels are supplied by the experimental controller; task text is not recovered from the recording."
        )
    elif task == "sentence":
        rule = "latest available completed same-split sentence"
        limitations += [
            "A window table covers one split. Sentences from other folds may have occurred between the selected sentence and the target.",
            "No natural narrative continuity is assumed between successive ZuCo sentences.",
        ]
    else:
        rule = "all completed earlier same-split, same-sequence Word events"
    if regime == REGIME:
        limitations.append(
            "Past text comes from gold annotations: oracle/teacher-forced history, not autonomous decoding."
        )
    if task == "speech_nemar31":
        limitations += [
            "Annotated word durations can overlap subsequent onsets; strict stop<=onset excludes an ongoing predecessor without dropping the query.",
            "The public story may occur in LM pretraining; prior familiarity is not evidence from the recording.",
        ]
    summary = {
        "status": "complete",
        "task": task,
        "regime": regime,
        "context_rule": rule,
        "window_table": str(window_table),
        "split": next(iter(splits)),
        "queries": len(queries),
        "participants": len(subjects),
        "source_events": len(sources),
        "duplicate_source_windows": len(queries) - len(sources),
        "queries_with_history": nonempty,
        "queries_with_empty_history": len(queries) - nonempty,
        "queries_with_nonempty_context": nonempty_context,
        "queries_with_empty_context": len(queries) - nonempty_context,
        "unique_contexts": len(contexts),
        "unique_nonempty_contexts": len(contexts - {""}),
        "queries_with_latest_available_past_event_not_completed": ongoing_predecessor,
        "queries_with_past_events_but_empty_history": past_but_empty,
        "features": str(output_dir / "features.jsonl"),
        "audit": str(output_dir / "audit.jsonl"),
        "summary": str(output_dir / "context_summary.json"),
        "all_consumer_rows_retained": True,
        "predictor_fields": ["query_id", "context_text", "regime"],
        "current_or_future_source_events_used": 0,
        "task_prefix_mapping": SENTENCE_TASK_PREFIXES
        if regime == "task_only" and task == "sentence"
        else {},
        "history_crosses_split_sequence_or_timeline": False,
        "limitations": limitations,
    }
    _atomic_json(output_dir / "context_summary.json", summary)
    return summary
