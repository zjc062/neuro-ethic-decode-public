"""Guarded event targets, FIT/DEV partitions and exposure-aware matching."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence


import bisect
import math

from . import schedules


class _PooledEvents(TypedDict):
    spans: list[list[float]]
    free: list[list[float]]
    truth: list[dict]
    predictions: list[float]


class _ThresholdResult(TypedDict):
    threshold: float
    metrics: dict


class EventSchedule(TypedDict):
    predictions: dict[str, list[float] | None]
    coverage: list[dict]


def merge(spans: Sequence[Sequence[float]]) -> list[list[float]]:
    """Merge overlapping or touching exposure intervals.

    Parameters
    ----------
    spans : sequence of pairs
        Half-open intervals in recording seconds.

    Returns
    -------
    list of pairs
        Sorted disjoint half-open intervals.
    """
    result: list[list[float]] = []
    for lo, hi in sorted((lo, hi) for lo, hi in spans):
        assert math.isfinite(lo) and math.isfinite(hi) and hi > lo
        if result and lo <= result[-1][1]:
            result[-1][1] = max(hi, result[-1][1])
        else:
            result.append([lo, hi])
    return result


def inside(time: float, spans: Sequence[Sequence[float]]) -> bool:
    """Check membership in half-open scored exposure.

    Parameters
    ----------
    time : float
        Time in seconds from the recording origin.
    spans : sequence of pairs
        Half-open intervals in recording seconds.

    Returns
    -------
    bool
        Whether the time is contained in an interval.
    """
    return any(lo <= time < hi for lo, hi in spans)


def overlap(lo: float, hi: float, merged: Sequence[Sequence[float]]) -> bool:
    # Half-open nominal query support: touching endpoints alone do not overlap.
    """Check whether a query shares exposure with a guarded region.

    Parameters
    ----------
    lo, hi : float
        Start and end of the half-open query interval in seconds.
    merged : sequence of pairs
        Merged recording intervals in seconds.

    Returns
    -------
    bool
        Whether the intervals intersect over positive duration.
    """
    return any(lo < b and a < hi for a, b in merged)


def development_query_support(
    groups: list[dict],
    before: float = 0.2,
    after: float = 0.3,
) -> list[list[float]]:
    """Expand DEV exposure by the encoder window, including regions without grid centers.

    Parameters
    ----------
    groups : list of dict
        Clock groups with scored exposure, times and observed presses.
    before, after : float
        Neural window extents in seconds before and after a query.

    Returns
    -------
    list of pairs
        Merged DEV support in seconds used to exclude overlapping FIT queries.
    """
    return merge(
        [
            [lo - before, hi + after]
            for group in groups
            if group["role"] == "DEV"
            for lo, hi in group["support_spans"]
        ]
    )


def timing_basis(
    elapsed: float,
    periods: Sequence[float],
    cap: float,
) -> list[float]:
    """Encode elapsed time from the perception onset.

    Parameters
    ----------
    elapsed : float
        Seconds since the perception onset marking the trial start.
    periods : sequence of float
        Periods in seconds of the sine and cosine pairs.
    cap : float
        Maximum elapsed time for the normalized polynomial terms.

    Returns
    -------
    list of float
        Linear, squared and periodic features shared by both heads.
    """
    assert math.isfinite(elapsed) and elapsed >= 0 and cap > 0
    value = min(elapsed, cap) / cap
    result = [value, value * value]
    for period in periods:
        assert period > 0
        result.extend(
            [
                math.sin(2 * math.pi * elapsed / period),
                math.cos(2 * math.pi * elapsed / period),
            ]
        )
    return result


def prepare_support(
    support: dict,
    *,
    clock_seconds: float,
    development_clocks: Sequence[int],
    before: float,
    after: float,
    timing_periods: Sequence[float],
    timing_cap: float,
) -> dict:
    """Partition training clocks and exclude FIT windows intersecting DEV exposure.

    Parameters
    ----------
    support : dict
        Time intervals and observations used to score TRAIN and VAL.
    clock_seconds : float
        Width of each recording-clock group in seconds.
    development_clocks : sequence of int
        Recording-clock indices from the training split reserved for calibration.
    timing_periods, timing_cap : sequence of float, float
        Periods and elapsed-time cap in seconds for the timing features.
    before, after : float
        Neural window extents in seconds before and after a query.

    Returns
    -------
    dict
        Role-labelled grid rows, clock groups, exposure and eligible FIT mask.
    """
    groups = schedules.clock_schedule(support, clock_seconds)
    by_id = {g["group_id"]: g for g in groups}
    timeline = support["record"]["timeline"]
    origin = support["alignment"]["raw_start"]
    train_ids = {g["group_id"] for g in groups if g["split"] == "train"}
    dev_ids = {f"{timeline}|train|clock-{index}" for index in development_clocks}
    if not dev_ids or not dev_ids < train_ids or len(dev_ids) != len(development_clocks):
        raise ValueError(
            "Development clocks must be distinct, present in this recording, and leave training clocks for fitting"
        )
    rows = []
    for group in groups:
        group["role"] = (
            "VAL"
            if group["split"] == "val"
            else ("DEV" if group["group_id"] in dev_ids else "FIT")
        )
        group["key_free_spans"] = []
    for cell in support["cells"]:
        block = cell["block"]
        split = block["split"]
        assert split in ("train", "val")
        for time in cell["grid"]:
            key = schedules.clock_id(timeline, split, time, origin, clock_seconds)
            assert key in by_id and time in by_id[key]["times"]
            elapsed = time - block["start"]
            rows.append(
                dict(
                    row_id=f"{timeline}|{split}|{float(time).hex()}",
                    group_id=key,
                    timeline=timeline,
                    split=split,
                    role=by_id[key]["role"],
                    time=float(time),
                    trial_id=block["trial_id"],
                    perception_start=block["start"],
                    nominal_query_support=[time - before, time + after],
                    timing=timing_basis(elapsed, timing_periods, timing_cap),
                )
            )
        for lo, hi in cell["key_free_spans"]:
            for group in groups:
                if group["split"] != split:
                    continue
                for a, b in group["support_spans"]:
                    left, right = max(lo, a), min(hi, b)
                    if right > left:
                        group["key_free_spans"].append([left, right])
    assert len({r["row_id"] for r in rows}) == len(rows)
    assert len(rows) == sum(len(g["times"]) for g in groups)
    rows.sort(key=lambda r: (r["split"], r["time"]))
    # Actual DEV query rows alone miss truth-containing exposure with no grid
    # center. Continuous metadata support prevents hidden cross-role positives.
    dev_query_support = development_query_support(groups, before, after)
    removed = []
    for row in rows:
        lo, hi = row["nominal_query_support"]
        row["head_fit_eligible"] = row["role"] == "FIT" and not overlap(
            lo, hi, dev_query_support
        )
        if row["role"] == "FIT" and not row["head_fit_eligible"]:
            removed.append(row["row_id"])
    for group in groups:
        group["support_spans"] = merge(group["support_spans"])
        group["key_free_spans"] = merge(group["key_free_spans"])
        group["exposure_seconds"] = sum(b - a for a, b in group["support_spans"])
        group["observed_key_free_seconds"] = sum(
            b - a for a, b in group["key_free_spans"]
        )
        assert all(inside(t["time"], group["support_spans"]) for t in group["truths"])
    return dict(
        groups=groups,
        rows=rows,
        head_fit_query_overlap_excluded_ids=removed,
        continuous_DEV_query_support=dev_query_support,
        development_group_ids=sorted(dev_ids),
        development_only_heldout_from_head=True,
        encoder_training_included_head_development=True,
        VAL_is_checkpoint_selected=True,
    )


def binary_targets(
    rows: list[dict], groups: list[dict], radius: float = 0.02
) -> list[int]:
    """Label each grid query using observed presses from the same role and recording.

    Parameters
    ----------
    rows : list of dict
        Grid query times with recording identity and head role.
    groups : list of dict
        Clock groups with scored exposure, times and observed presses.
    radius : float
        Inclusive press-label radius in seconds.

    Returns
    -------
    list of int
        One binary label per query in input order.
    """
    assert radius > 0
    truths: dict[tuple[str, str], list[float]] = {}
    for group in groups:
        key = (group["timeline"], group["role"])
        truths.setdefault(key, []).extend(t["time"] for t in group["truths"])
    for key in truths:
        truths[key].sort()
    values = []
    for row in rows:
        times = truths.get((row["timeline"], row["role"]), [])
        index = bisect.bisect_left(times, row["time"] - radius - 1e-12)
        values.append(
            int(index < len(times) and times[index] <= row["time"] + radius + 1e-12)
        )
    return values


def ordered_match(
    predictions: list[float], truths: list[dict], tolerance: float = 0.1
) -> dict:
    """Match sorted predicted and observed onsets by earliest feasible pair.

    Parameters
    ----------
    predictions : list of float
        Unique predicted times in ascending recording seconds.
    truths : list of dict
        Observed event identities and onset times in seconds.
    tolerance : float
        Largest inclusive error for a matched pair, in seconds.

    Returns
    -------
    dict
        Maximum-cardinality matching, false predictions and missed events.
    """
    assert tolerance >= 0
    assert predictions == sorted(predictions) and len(set(predictions)) == len(
        predictions
    )
    assert all(math.isfinite(t) for t in predictions)
    target = sorted(truths, key=lambda r: (r["time"], r["event_id"]))
    assert len({r["event_id"] for r in target}) == len(target)
    assert all(math.isfinite(r["time"]) for r in target)
    i = j = 0
    matched = []
    false = []
    missed = []
    while i < len(predictions) and j < len(target):
        time, truth = predictions[i], target[j]
        if time < truth["time"] - tolerance - 1e-12:
            false.append(i)
            i += 1
        elif truth["time"] < time - tolerance - 1e-12:
            missed.append(truth["event_id"])
            j += 1
        else:
            matched.append(
                dict(
                    prediction_index=i,
                    prediction_time=time,
                    event_id=truth["event_id"],
                    signed_error_seconds=time - truth["time"],
                )
            )
            i += 1
            j += 1
    false.extend(range(i, len(predictions)))
    missed.extend(r["event_id"] for r in target[j:])
    return dict(matches=matched, false_prediction_indices=false, missed_event_ids=missed)


def detect(
    groups: list[dict],
    score_by_group: dict,
    *,
    threshold: float | None = None,
    oracle_count: bool = False,
    min_separation: float = 0.06,
) -> EventSchedule:
    """Select separated event peaks on each fixed clock.

    Parameters
    ----------
    groups : list of dict
        Clock groups with scored exposure, times and observed presses.
    score_by_group : dict
        Press probabilities in the grid order of each group.
    threshold : float or None
        Minimum probability for a selected peak.
    oracle_count : bool
        Select as many separated peaks as the observed press count.
    min_separation : float
        Minimum spacing in seconds between selected peaks.

    Returns
    -------
    dict
        Predicted onset lists and explicit per-group coverage.
    """
    assert (threshold is None) == oracle_count
    answer: dict[str, list[float] | None] = {}
    coverage = []
    assert set(score_by_group) == {g["group_id"] for g in groups}
    for group in groups:
        key = group["group_id"]
        times = group["times"]
        scores = score_by_group[key]
        assert len(times) == len(scores)
        order = schedules.candidate_order(times, scores, min_separation)
        ntrue = len(group["truths"])
        if oracle_count and ntrue > len(order):
            answer[key] = None
            coverage.append(
                dict(
                    group_id=key,
                    status="nonestimable_oracle_count_exceeds_candidates",
                    candidate_count=len(order),
                    observed_count=ntrue,
                )
            )
            continue
        indices = (
            schedules.select_tokens(order, scores, oracle_count=ntrue)
            if oracle_count
            else schedules.select_tokens(order, scores, threshold=threshold)
        )
        answer[key] = [times[i] for i in indices]
        coverage.append(
            dict(
                group_id=key,
                status="complete",
                candidate_count=len(order),
                observed_count=ntrue,
                emitted_count=len(indices),
                empty_output=len(indices) == 0,
            )
        )
    return dict(predictions=answer, coverage=coverage)


def event_metrics(groups: list[dict], predictions: dict, tolerance: float = 0.1) -> dict:
    """Score time-matched events within continuous guarded exposure.

    Parameters
    ----------
    groups : list of dict
        Clock groups with scored exposure, times and observed presses.
    predictions : dict
        Predicted press times in seconds for each group.
    tolerance : float
        Largest inclusive error for a matched pair, in seconds.

    Returns
    -------
    dict
        Counts, F1, timing matches and false emissions per exposed minute.
    """
    assert set(predictions) == {g["group_id"] for g in groups}
    assert all(predictions[g["group_id"]] is not None for g in groups), (
        "Missing candidate coverage; do not silently drop a group"
    )
    pooled: dict[tuple[str, str], _PooledEvents] = {}
    count_error = zero_target_insertions = empty_groups = 0
    for group in groups:
        emitted = predictions[group["group_id"]]
        assert emitted == sorted(emitted) and len(set(emitted)) == len(emitted)
        assert all(inside(t, group["support_spans"]) for t in emitted)
        assert all(
            any(a <= lo and hi <= b for a, b in merge(group["support_spans"]))
            for lo, hi in group["key_free_spans"]
        ), "Key-free exposure exceeds scored support"
        key = (group["timeline"], group["role"])
        item = pooled.setdefault(key, dict(spans=[], free=[], truth=[], predictions=[]))
        item["spans"].extend(group["support_spans"])
        item["free"].extend(group["key_free_spans"])
        item["truth"].extend(group["truths"])
        item["predictions"].extend(emitted)
        count_error += abs(len(emitted) - len(group["truths"]))
        if not group["truths"]:
            zero_target_insertions += len(emitted)
        empty_groups += int(not emitted)
    tp = fp = fn = free_emissions = all_free_emissions = unsupported = 0
    exposure = free_seconds = 0.0
    matches: list[dict] = []
    for (timeline, role), item in pooled.items():
        spans = merge(item["spans"])
        free = merge(item["free"])
        pred = sorted(item["predictions"])
        truth = item["truth"]
        assert len(set(pred)) == len(pred) and len({x["event_id"] for x in truth}) == len(
            truth
        )
        assert all(inside(t["time"], spans) for t in truth)
        exposure += sum(b - a for a, b in spans)
        free_seconds += sum(b - a for a, b in free)
        all_free_emissions += sum(inside(t, free) for t in pred)
        unsupported += sum(t["code"] < 0 for t in truth)
        for lo, hi in spans:
            p = [t for t in pred if lo <= t < hi]
            t = [x for x in truth if lo <= x["time"] < hi]
            result = ordered_match(p, t, tolerance)
            tp += len(result["matches"])
            fp += len(result["false_prediction_indices"])
            fn += len(result["missed_event_ids"])
            # Source key guards are half-open but matching tolerance inclusive:
            # a boundary TP must not be called a false key-free emission.
            free_emissions += sum(
                inside(p[i], free) for i in result["false_prediction_indices"]
            )
            matches.extend(
                dict(m, timeline=timeline, role=role) for m in result["matches"]
            )
    assert exposure > 0
    return dict(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        observed_events=tp + fn,
        emitted_events=tp + fp,
        unsupported_observed_events=unsupported,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        exposure_seconds=exposure,
        false_emissions_per_guarded_minute=fp / (exposure / 60),
        observed_key_free_seconds=free_seconds,
        observed_key_free_emissions=all_free_emissions,
        false_observed_key_free_emissions=free_emissions,
        false_emissions_per_observed_key_free_minute=free_emissions / (free_seconds / 60)
        if free_seconds
        else None,
        absolute_count_error_sum=count_error,
        zero_target_group_insertions=zero_target_insertions,
        empty_output_groups=empty_groups,
        groups=len(groups),
        matches=matches,
    )


def select_threshold(
    groups: list[dict],
    score_by_group: dict,
    thresholds: list[float],
    min_separation: float = 0.06,
    tolerance: float = 0.1,
) -> dict:
    """Select the DEV cutoff by event F1, then false positives and larger cutoff.

    Parameters
    ----------
    groups : list of dict
        Clock groups with scored exposure, times and observed presses.
    score_by_group : dict
        Press probabilities in the grid order of each group.
    thresholds : list of float
        Ascending development probability cutoffs including 0 and 1.
    min_separation : float
        Minimum spacing in seconds between selected peaks.
    tolerance : float
        Largest inclusive error for a matched pair, in seconds.

    Returns
    -------
    dict
        Selected threshold and event metrics at each candidate cutoff.
    """
    assert groups and all(g["role"] == "DEV" for g in groups)
    assert (
        thresholds == sorted(set(thresholds))
        and thresholds[0] == 0
        and thresholds[-1] == 1
    )
    results: list[_ThresholdResult] = []
    for value in thresholds:
        predicted = detect(
            groups, score_by_group, threshold=value, min_separation=min_separation
        )
        metrics = event_metrics(groups, predicted["predictions"], tolerance)
        assert metrics["observed_events"] > 0, "No DEV positives; threshold not estimable"
        results.append(dict(threshold=value, metrics=metrics))
    best = max(
        results,
        key=lambda r: (
            r["metrics"]["f1"],
            -r["metrics"]["false_positives"],
            r["threshold"],
        ),
    )
    return dict(
        selected_threshold=best["threshold"],
        criterion="EventF1, then fewerFP, then higherthreshold",
        development_results=results,
        TEST_access=False,
        VAL_selection=False,
    )


def competence(
    event_neural: dict,
    event_timing: dict,
    *,
    retained_correct: int,
    retained_prior_correct: int,
    retained_total: int,
    full_coverage: bool,
) -> dict:
    """Compare the event and content readouts with their descriptive baselines.

    Parameters
    ----------
    event_neural, event_timing : dict
        VAL event summaries under the combined and timing-only heads.
    retained_correct, retained_prior_correct : int
        Correct retained VAL keys for readout and TRAIN-majority baseline.
    retained_total : int
        Number of retained VAL keys in the observed-onset comparison.
    full_coverage : bool
        Whether all five schedules have outputs for every VAL group.

    Returns
    -------
    dict
        Comparisons of event F1 and retained-key accuracy on fixed VAL support.
    """
    assert retained_total > 0 and 0 <= retained_correct <= retained_total
    assert 0 <= retained_prior_correct <= retained_total
    assert event_neural["observed_events"] == event_timing["observed_events"]
    assert event_neural["exposure_seconds"] == event_timing["exposure_seconds"]
    supported = (
        full_coverage
        and event_neural["observed_events"] > 0
        and event_neural["observed_key_free_seconds"] > 0
    )
    detector = supported and event_neural["f1"] > event_timing["f1"]
    content = full_coverage and retained_correct > retained_prior_correct
    return dict(
        status="descriptive_competence_passed"
        if detector and content
        else "competence_not_established",
        detector_beats_same_access_timing_head=bool(detector),
        oracle_onset_clock_group_content_beats_TRAIN_majority=bool(content),
        independent_generalization_claim=False,
        threshold_chosen_on_VAL=False,
        interpretation="If a gate fails, preserve all outputs and report failure; do not add steps or tune on VAL/TEST.",
    )
