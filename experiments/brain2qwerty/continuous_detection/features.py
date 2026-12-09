"""Frozen native encoding, matched grid/observed queries and content evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from numpy.typing import NDArray


from ...artifact_paths import renamed_keyword
from . import events, schedules
from .heads import probabilities


class _ArmEventReport(TypedDict):
    status: str
    metrics: dict | None


def build_query_schedule(prepared: dict, state: dict) -> dict:
    """Index all grid queries and observed onsets and resolve retained event identities.

    Parameters
    ----------
    prepared : dict
        Guarded grid rows and their FIT, DEV or VAL clock groups.
    state : dict
        Frozen native encoder, recording extractor, retained keys and sensor geometry.

    Returns
    -------
    dict
        Ordered unique query IDs, times and observed-to-native key joins.
    """
    rows = []
    retained_map = {}
    seen_native = set()
    for row in prepared["rows"]:
        rows.append(
            dict(
                query_id="grid|" + row["row_id"],
                kind="grid",
                split=row["split"],
                time=row["time"],
                group_id=row["group_id"],
                row_id=row["row_id"],
            )
        )
    for group in prepared["groups"]:
        for truth in group["truths"]:
            matched = [
                r
                for r in state["retained"]
                if r["split"] == group["split"]
                and r["trial_id"] == truth["trial_id"]
                and abs(r["time"] - truth["time"]) <= 1e-9
            ]
            assert len(matched) <= 1, (
                "Ambiguous native-retained event identity; no favorable tie choice"
            )
            if matched:
                item = matched[0]
                assert item["code"] == truth["code"] and item["code"] >= 0
                assert item["button_uid"] not in seen_native
                seen_native.add(item["button_uid"])
                retained_map[truth["event_id"]] = item
            rows.append(
                dict(
                    query_id="truth|" + truth["event_id"],
                    kind="truth",
                    split=group["split"],
                    time=truth["time"],
                    group_id=group["group_id"],
                    event_id=truth["event_id"],
                )
            )
    # Every native retained key inside the frozen scored support must join once.
    for item in state["retained"]:
        spans = [
            span
            for group in prepared["groups"]
            if group["split"] == item["split"]
            for span in group["support_spans"]
        ]
        if events.inside(item["time"], spans):
            assert item["button_uid"] in seen_native, (
                "Native retained key lacks observed-event join"
            )
    rows.sort(key=lambda row: (row["split"], row["time"], row["kind"], row["query_id"]))
    assert len({r["query_id"] for r in rows}) == len(rows)
    return dict(
        queries=rows,
        retained_event_join=retained_map,
        truth_multiplicity_preserved=True,
        targets_accessed="Frozen first-record TRAIN/VAL only; TEST loader objects never queried",
    )


# Kept for callers using the original name.
query_manifest = build_query_schedule


def encode_queries(state: dict, rows: list[dict], batch_size: int = 32) -> NDArray:
    """Encode clock and onset windows with the frozen MEG encoder.

    Parameters
    ----------
    state : dict
        Frozen native encoder, recording extractor, retained keys and sensor geometry.
    rows : list of dict
        Grid and observed-onset queries in the desired embedding order.
    batch_size : int
        Maximum number of MEG query windows per encoder call.

    Returns
    -------
    ndarray
        Float32 array of shape (n_queries, embedding_width) in query schedule order.
    """
    import numpy as np
    import torch

    from . import readout

    values = []
    with torch.no_grad():
        for begin in range(0, len(rows), batch_size):
            selected = rows[begin : begin + batch_size]
            tensor = torch.stack(
                [
                    state["xp"].data.neuro(
                        state["meg"],
                        start=r["time"] + state["xp"].data.start,
                        duration=state["xp"].data.duration,
                    )
                    for r in selected
                ]
            ).to(state["device"])
            n = len(tensor)
            ids = state["subject_id"].expand(n, *state["subject_id"].shape[1:]).clone()
            positions = (
                state["positions"].expand(n, *state["positions"].shape[1:]).clone()
            )
            batch = readout.batch_for(tensor, ids, positions, "fixed-encoder-only")
            value = readout.encode(state["module"], batch)
            values.append(value.cpu().numpy())
        assert values
    result = np.concatenate(values, axis=0)
    assert len(result) == len(rows) and result.dtype == np.float32
    return result


@renamed_keyword("manifest", "query_schedule")
def head_arrays(
    prepared: dict,
    query_schedule: dict,
    features: NDArray,
    label_radius: float,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Align detector inputs and labels to the scored grid.

    Parameters
    ----------
    prepared : dict
        Guarded grid rows and their FIT, DEV or VAL clock groups.
    query_schedule : dict
        Ordered grid and observed-onset queries with retained-key joins.
    features : ndarray
        Frozen embeddings, shape (n_queries, embedding_width), in query schedule order.

    Returns
    -------
    tuple of ndarray
        Grid embeddings, timing features, press labels and eligible FIT mask.
    """
    import numpy as np

    lookup = {
        r["row_id"]: i
        for i, r in enumerate(query_schedule["queries"])
        if r["kind"] == "grid"
    }
    assert set(lookup) == {r["row_id"] for r in prepared["rows"]}
    indices = [lookup[r["row_id"]] for r in prepared["rows"]]
    return (
        features[indices],
        np.asarray([r["timing"] for r in prepared["rows"]], dtype=np.float64),
        np.asarray(
            events.binary_targets(prepared["rows"], prepared["groups"], label_radius)
        ),
        np.asarray([r["head_fit_eligible"] for r in prepared["rows"]], dtype=bool),
    )


@renamed_keyword("manifest", "query_schedule")
def score_heads(
    models: dict,
    prepared: dict,
    query_schedule: dict,
    features: NDArray,
    label_radius: float,
) -> dict:
    """Evaluate both binary heads on the same grid rows.

    Parameters
    ----------
    models : dict
        Fitted normalization and weights for the combined and timing-only heads.
    prepared : dict
        Guarded grid rows and their FIT, DEV or VAL clock groups.
    query_schedule : dict
        Ordered grid and observed-onset queries with retained-key joins.
    features : ndarray
        Frozen embeddings, shape (n_queries, embedding_width), in query schedule order.

    Returns
    -------
    dict
        Per-arm press probabilities in each clock group.
    """
    import numpy as np

    embedding, timing, _, _ = head_arrays(
        prepared, query_schedule, features, label_radius
    )
    answer = {}
    for arm, values in [
        ("neural_plus_timing", np.concatenate([embedding, timing], axis=1)),
        ("timing_only", timing),
    ]:
        scores = probabilities(models[arm], values)
        lookup = {r["row_id"]: float(p) for r, p in zip(prepared["rows"], scores)}
        grouped: dict[str, list[float]] = {g["group_id"]: [] for g in prepared["groups"]}
        for row in prepared["rows"]:
            grouped[row["group_id"]].append(lookup[row["row_id"]])
        assert all(
            len(grouped[g["group_id"]]) == len(g["times"]) for g in prepared["groups"]
        )
        answer[arm] = grouped
    return answer


@renamed_keyword("manifest", "query_schedule")
def content_outputs(
    state: dict,
    prepared: dict,
    query_schedule: dict,
    features: NDArray,
    heads: dict,
    calibration: dict,
    config: dict,
) -> dict:
    """Decode five VAL schedules with the frozen contextual character readout.

    Parameters
    ----------
    state : dict
        Frozen native encoder, recording extractor, retained keys and sensor geometry.
    prepared : dict
        Guarded grid rows and their FIT, DEV or VAL clock groups.
    query_schedule : dict
        Ordered grid and observed-onset queries with retained-key joins.
    features : ndarray
        Frozen embeddings, shape (n_queries, embedding_width), in query schedule order.
    heads : dict
        Per-group event probabilities from both fitted heads.
    calibration : dict
        Probability thresholds selected on DEV independently for each head.

    Returns
    -------
    dict
        Group-level token edits, event metrics, coverage and comparisons to baselines.
    """
    import torch

    from . import readout

    groups = [g for g in prepared["groups"] if g["role"] == "VAL"]
    query_index = {r["query_id"]: i for i, r in enumerate(query_schedule["queries"])}
    grid_index = {
        (r["group_id"], r["time"]): i
        for i, r in enumerate(query_schedule["queries"])
        if r["kind"] == "grid"
    }
    arms: dict[str, events.EventSchedule] = {
        "observed_onset": dict(
            predictions={g["group_id"]: [t["time"] for t in g["truths"]] for g in groups},
            coverage=[],
        )
    }
    for head in ["neural_plus_timing", "timing_only"]:
        scores = {g["group_id"]: heads[head][g["group_id"]] for g in groups}
        arms[head + "_oracle_count"] = events.detect(
            groups,
            scores,
            oracle_count=True,
            min_separation=config["minimum_peak_separation_seconds"],
        )
        arms[head + "_threshold_count"] = events.detect(
            groups,
            scores,
            threshold=calibration[head]["selected_threshold"],
            min_separation=config["minimum_peak_separation_seconds"],
        )
    tensor = torch.from_numpy(features).to(state["device"])
    answer = {}
    summaries = {}
    for arm, schedule in arms.items():
        decode_groups = []
        for group in groups:
            key = group["group_id"]
            times = schedule["predictions"][key]
            if times is None:
                continue
            if arm == "observed_onset":
                ids = [query_index["truth|" + t["event_id"]] for t in group["truths"]]
            else:
                ids = [grid_index[(key, t)] for t in times]
            assert ids == sorted(ids)
            decode_groups.append(dict(group_id=key, indices=ids))
        logits = readout.decode(
            state["module"], tensor, decode_groups, config["maximum_group_tokens"]
        )
        records = []
        for group in groups:
            key = group["group_id"]
            target = [int(t["code"]) for t in group["truths"]]
            if key not in logits:
                records.append(
                    dict(
                        group_id=key,
                        status="nonestimable_missing_candidate_support",
                        target_codes=target,
                    )
                )
                continue
            predicted = logits[key].argmax(dim=1).cpu().tolist()
            records.append(
                dict(
                    group_id=key,
                    status="complete",
                    target_codes=target,
                    predicted_codes=predicted,
                    event_ids=[t["event_id"] for t in group["truths"]],
                    times=schedule["predictions"][key],
                    metrics=schedules.raw_press_edit(target, predicted),
                    exposure_seconds=group["exposure_seconds"],
                )
            )
        answer[arm] = dict(records=records, coverage=schedule["coverage"])
        full = all(r["status"] == "complete" for r in records)
        summaries[arm] = dict(
            status="complete" if full else "nonestimable_full_support",
            groups=len(groups),
            complete_groups=sum(r["status"] == "complete" for r in records),
            raw_press_token_edits=sum(
                r["metrics"]["raw_press_token_edits"] for r in records
            )
            if full
            else None,
            observed_presses=sum(len(r["target_codes"]) for r in records),
            emitted_tokens=sum(len(r["predicted_codes"]) for r in records)
            if full
            else None,
            absolute_count_error=sum(
                r["metrics"]["absolute_count_error"] for r in records
            )
            if full
            else None,
            zero_target_insertions=sum(
                len(r["predicted_codes"]) for r in records if not r["target_codes"]
            )
            if full
            else None,
            exposure_seconds=sum(g["exposure_seconds"] for g in groups),
        )
        value = summaries[arm]
        value["raw_press_token_edit_rate"] = (
            value["raw_press_token_edits"] / value["observed_presses"]
            if full and value["observed_presses"]
            else None
        )
    join = query_schedule["retained_event_join"]
    train = [r["code"] for r in join.values() if r["split"] == "train"]
    assert train
    counts = [train.count(i) for i in range(29)]
    majority = max(range(29), key=lambda i: (counts[i], -i))
    correct = prior = total = 0
    for record in answer["observed_onset"]["records"]:
        assert record["status"] == "complete"
        for event, prediction, target in zip(
            record["event_ids"], record["predicted_codes"], record["target_codes"]
        ):
            if event in join:
                assert (
                    join[event]["split"] == "val" and join[event]["code"] == target >= 0
                )
                total += 1
                correct += prediction == target
                prior += majority == target
    assert total > 0
    event_results = {}
    event_by_arm: dict[str, _ArmEventReport] = {}
    for head in ["neural_plus_timing", "timing_only"]:
        for count in ["oracle_count", "threshold_count"]:
            name = head + "_" + count
            event_by_arm[name] = (
                dict(
                    status="complete",
                    metrics=events.event_metrics(
                        groups,
                        arms[name]["predictions"],
                        config["event_match_tolerance_seconds"],
                    ),
                )
                if summaries[name]["status"] == "complete"
                else dict(status="nonestimable_full_support", metrics=None)
            )
        threshold_metrics = event_by_arm[head + "_threshold_count"]["metrics"]
        assert threshold_metrics is not None, "Threshold detection covers every VAL group"
        event_results[head] = threshold_metrics
    full_coverage = all(v["status"] == "complete" for v in summaries.values())
    gates = events.competence(
        event_results["neural_plus_timing"],
        event_results["timing_only"],
        retained_correct=correct,
        retained_prior_correct=prior,
        retained_total=total,
        full_coverage=full_coverage,
    )
    return dict(
        arms=answer,
        summary=summaries,
        event_metrics=event_results,
        event_metrics_by_arm=event_by_arm,
        competence=gates,
        content_competence=dict(
            retained_correct=correct,
            prior_correct=prior,
            retained_total=total,
            majority_class=majority,
            TRAIN_class_counts=counts,
        ),
        VAL_is_descriptive=True,
        TEST_access=False,
    )
