"""Chronological predicted-word histories.

These analyses consume a fixed candidate menu and frozen neural scores. Event
scheduling excludes text labels, admits only completed earlier events, and resets
history at the original split/person/timeline/task/sequence boundaries. They do
not train a decoder, fit calibration, read outcomes, or load a language model.

The native decoder's gallery aggregation, ClipLoss scoring and Rank readout stay
with their existing NeuroAI consumers; this module owns the additional history
policy rather than substituting a different scoring or tie convention.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

ARMS = ("self_C", "self_CN", "shared_C", "shared_CN")


@dataclass
class HistoryState:
    """Independent emitted-word histories for the three predictor policies.

    Every rollout creates its own state. Candidate indices preserve the original
    first-maximum tie rule, and only the schedule's source identities are stored.

    Attributes
    ----------
    emissions : dict
        Maps each policy's source-event ID to its emitted candidate column.
    """

    emissions: dict[str, dict[str, int]] = field(
        default_factory=lambda: {name: {} for name in ("self_C", "self_CN", "shared")}
    )

    def contexts(self, past: list[dict], candidates: list[str]) -> dict[str, str]:
        """Assemble completed-event prefixes in chronological order.

        Parameters
        ----------
        past : list of dict
            Completed events from this group, sorted by onset and source ID.
        candidates : list of str
            Words in the fixed native gallery.

        Returns
        -------
        dict of str
            Prefix string for each independent history state.
        """
        assert all(p["source_id"] in self.emissions["shared"] for p in past)
        return {
            history: " ".join(
                candidates[self.emissions[history][p["source_id"]]] for p in past
            )
            for history in self.emissions
        }

    def record(self, source_id: str, choices: dict[str, int], neural: np.ndarray) -> None:
        """Advance each policy by one emitted word.

        Parameters
        ----------
        source_id : str
            Unique identity of the current event within this sequence.
        choices : dict of int
            Winning gallery columns for the self-conditioned policies.
        neural : ndarray
            Native EEG scores with one value per gallery word.
        """
        self.emissions["self_C"][source_id] = choices["self_C"]
        self.emissions["self_CN"][source_id] = choices["self_CN"]
        self.emissions["shared"][source_id] = int(np.argmax(neural))


def _required(row: dict, key: str) -> str:
    value = row.get(key, "")
    if value is None or not str(value).strip():
        raise ValueError(f"Missing required event table field: {key}")
    return str(value)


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


def _group(row: dict, task: str) -> tuple:
    common = (row["split"], row["subject"], row["timeline"], row.get("task", ""))
    if task == "sentence":
        return common
    return common + (
        _required(row, "sequence_id"),
        row.get("condition", ""),
        row.get("audio_segment", ""),
    )


def schedule(rows):
    """Build strictly split-local chronological event sequences.

    Parameters
    ----------
    rows : sequence of dict
        Word events for a single split. Onset and stop are seconds.

    Returns
    -------
    list of tuple
        Group keys and ordered events retaining the original event row indices.
        Keys include participant, timeline, task, sequence, condition and segment.
    """
    groups = defaultdict(list)
    sources = set()
    ids = set()
    for index, r in enumerate(rows):
        # Whitelist: gold text and sentence fields never enter predictor state.
        start, stop = float(r["start"]), float(r["stop"])
        assert math.isfinite(start) and math.isfinite(stop) and stop >= start
        sid = _source_identity(r)
        group = _group(r, "word_family")
        assert r["event_id"] not in ids and (group, sid) not in sources
        ids.add(r["event_id"])
        sources.add((group, sid))
        groups[group].append(
            dict(
                index=index, event_id=r["event_id"], source_id=sid, start=start, stop=stop
            )
        )
    assert len({r["split"] for r in rows}) == 1
    return [
        (g, sorted(events, key=lambda e: (e["start"], e["source_id"])))
        for g, events in sorted(groups.items())
    ]


def eligible(events, current):
    """Select completed events from one sequence.

    Parameters
    ----------
    events : list of dict
        Chronological events from one split and group; times in seconds.
    current : dict
        Current event. Both earlier onset and completion by onset are required.

    Returns
    -------
    list of dict
        Eligible predecessors in chronological order.
    """
    return [
        e
        for e in events
        if e["source_id"] != current["source_id"]
        and e["start"] < current["start"]
        and e["stop"] <= current["start"]
    ]


def rollout(events, candidates, neural, score, temperature, weight, scale):
    """Predict words using self-generated and shared neural histories.

    Parameters
    ----------
    events : list of dict
        One group from the split-local schedule.
    candidates : list of str
        Fixed gallery of possible emitted words in native tie-breaking order.
    neural : ndarray
        Full split's (query, candidate) matrix indexed by each event.
    score : callable
        Maps a predicted prefix string to one log score per candidate.
    temperature, weight, scale : float
        Frozen context temperature, fusion coefficient and neural scaling.

    Returns
    -------
    scores : dict of ndarray
        Four (group query, candidate) matrices for self C/CN and shared C/CN.
    audit : list of dict
        Prefix, source identities and emitted candidate columns for each query.
    """
    history = HistoryState()
    result = {a: [] for a in ARMS}
    audit = []
    for e in events:
        past = eligible(events, e)
        contexts = history.contexts(past, candidates)
        context = {
            h: np.asarray(score(text), dtype=np.float64) / temperature
            for h, text in contexts.items()
        }
        n = np.asarray(neural[e["index"]], dtype=np.float64)
        assert n.shape == (len(candidates),) and np.isfinite(n).all()
        z = (n - n.mean()) / scale
        values = dict(
            self_C=context["self_C"],
            self_CN=context["self_CN"] + weight * z,
            shared_C=context["shared"],
            shared_CN=context["shared"] + weight * z,
        )
        choices = {a: int(np.argmax(v)) for a, v in values.items()}
        assert all(v.shape == n.shape and np.isfinite(v).all() for v in values.values())
        history.record(e["source_id"], choices, n)
        audit.append(
            dict(
                event_id=e["event_id"],
                past_event_ids=[p["event_id"] for p in past],
                contexts=contexts,
                choices=choices,
                shared_history_emission=int(np.argmax(n)),
                history_events=len(past),
                past_not_completed=sum(
                    p["start"] < e["start"] and p["stop"] > e["start"] for p in events
                ),
            )
        )
        for a, v in values.items():
            result[a].append(v)
    return {a: np.asarray(v) for a, v in result.items()}, audit


def shared_history(events, candidates, neural):
    """Return every query's complete eligible N-predicted prefix, never labels.

    Parameters
    ----------
    events : list of dict
        One ordered sequence from the split-local schedule.
    candidates : list of str
        Candidate words in native gallery order.
    neural : ndarray
        (query, candidate) score matrix for the complete split.

    Returns
    -------
    list of dict
        Eligible source events, neural emissions and prefixes for each row.

    Notes
    -----
    Calling this on a full group permits profiling a late query without scoring
    its ancestors: the N emissions do not depend on any language-model score.
    """
    n = np.asarray(neural)
    if n.ndim != 2 or n.shape[1] != len(candidates):
        raise ValueError("Neural/menu dimensions differ")
    choices = {}
    for e in events:
        row = n[e["index"]]
        if not np.isfinite(row).all():
            raise ValueError("Nonfinite neural scores")
        choices[e["source_id"]] = int(np.argmax(row))
    result = []
    for e in events:
        past = eligible(events, e)
        result.append(
            dict(
                index=e["index"],
                event_id=e["event_id"],
                past_event_ids=[p["event_id"] for p in past],
                context=" ".join(candidates[choices[p["source_id"]]] for p in past),
                shared_history_emission=choices[e["source_id"]],
                history_events=len(past),
                past_not_completed=sum(
                    p["start"] < e["start"] and p["stop"] > e["start"] for p in events
                ),
            )
        )
    return result
