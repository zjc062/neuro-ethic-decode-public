"""Recompute the saved nine-arm word-history comparison on overlap-defined supports."""

import csv
import json
from pathlib import Path

import numpy as np

from ..language.fusion_context import opaque_query_id
from ..language.fusion_metrics import fuse, metrics
from ..language.window_tables import window_table_path
from ..things_eeg2.output_reliability import check, read_json
from .word_history_policy import eligible, schedule

RECURRENT = ("self_C", "self_CN", "shared_C", "shared_CN")
ARMS = (*RECURRENT, "oracle_C", "oracle_CN", "N", "P", "nohistory_CN")
STATISTICS = ("top1", "top5", "mrr", "expected_tie_top1", "log_loss", "emitted_top1")


def _overlap(window_tables_dir, expected_overlap, counts):
    """Find half-open TEST intervals intersecting TRAIN or VAL on the same timeline."""
    import pandas as pd

    frames = []
    cols = [
        "event_id",
        "timeline",
        "window_start",
        "window_duration",
        "split",
        "subject",
        "text",
    ]
    for split in ("train", "val", "test"):
        path = window_table_path(Path(window_tables_dir) / f"{split}_windows.csv", split)
        if split == "test":
            # Keep annotation times and the original string IDs used by the rollout.
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        else:
            frame = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)
        check((frame.split == split).all(), f"Incorrect split in {path}")
        frames.append(frame)
    frame = pd.concat([part[cols] for part in frames], ignore_index=True)
    check(
        len(frame) == counts["windows"] and frame.event_id.is_unique,
        "Unexpected event support",
    )
    flags, summaries = {}, {}
    for timeline, group in frame.groupby("timeline", sort=False):
        starts = group.window_start.to_numpy(float)
        stops = starts + group.window_duration.to_numpy(float)
        check(
            np.isfinite(starts).all()
            and np.isfinite(stops).all()
            and (stops > starts).all(),
            "Invalid time interval",
        )
        test = group.split.to_numpy() == "test"
        other = np.flatnonzero(~test)
        merged = []
        for i in other[np.argsort(starts[other], kind="stable")]:
            if merged and starts[i] <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], stops[i])
            else:
                merged.append([starts[i], stops[i]])
        indices = np.flatnonzero(test)
        hit = np.zeros(len(indices), bool)
        if merged and len(indices):
            bounds = np.array(merged)
            candidate = np.searchsorted(bounds[:, 1], starts[indices], side="right")
            valid = candidate < len(bounds)
            hit[valid] = bounds[candidate[valid], 0] < stops[indices[valid]]
        flags.update(zip(group.event_id.to_numpy()[indices], hit))
        summaries[str(timeline)] = dict(
            test_windows=len(hit), direct_overlap_windows=int(hit.sum())
        )
    check(
        len(flags) == counts["test_queries"]
        and sum(flags.values()) == expected_overlap == counts["direct_overlap"],
        "Direct overlap disagrees with family metadata",
    )
    return flags, summaries, frames[-1]


def _archive_member(record, directory):
    """Resolve a registry member within the configured local archive directory."""
    return Path(directory) / Path(record["path"]).name


def _validate_history(audit, names, scheduled_groups, entry):
    """Match saved group rows and every predecessor to the original event schedule."""
    if not names or names[0] not in scheduled_groups:
        raise ValueError(
            "Saved predictions do not start at a scheduled word-history group"
        )
    group_index, key, events = scheduled_groups[names[0]]
    if (
        names != [e["event_id"] for e in events]
        or names != [row.get("event_id") for row in audit]
        or ("group" in entry and tuple(entry["group"]) != key)
        or ("index" in entry and entry["index"] != group_index)
    ):
        raise ValueError("Saved word-history group differs from the TEST event schedule")
    for event, row in zip(events, audit):
        expected = [p["event_id"] for p in eligible(events, event)]
        if row.get("past_event_ids") != expected:
            raise ValueError(
                f"Saved word history differs from eligible predecessors for {event['event_id']}"
            )


def _arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def _summaries(mask, participants, backend, history_overlap, statistics, contrasts):
    selected = participants[mask]
    per_person = []
    for person in sorted(set(selected)):
        rows = mask & (participants == person)
        per_person.append(
            dict(
                subject=str(person),
                rows=int(rows.sum()),
                arms={
                    a: {k: float(v[rows].mean()) for k, v in stats.items()}
                    for a, stats in statistics.items()
                },
            )
        )
    arms = {
        a: {k: float(np.mean([p["arms"][a][k] for p in per_person])) for k in STATISTICS}
        for a in ARMS
    }
    effects = {
        f"{a}-minus-{b}": {k: arms[a][k] - arms[b][k] for k in STATISTICS}
        for a, b in contrasts
    }
    return dict(
        queries=int(mask.sum()),
        participants=len(per_person),
        arms=arms,
        paired_effects=effects,
        per_person=per_person,
        retained_queries_with_flagged_history=int((mask & history_overlap).sum()),
        backend_queries={
            b: int((mask & (backend == b)).sum()) for b in ("original_GPU", "CPU_v2")
        },
    )


def _profile_inventory(config, counts):
    """Reconcile the generated validation prefix against its saved profile."""
    profile = read_json(config["profile"])
    paths = sorted(Path(config["profile_groups"]).glob("profile_*.npz"))
    total = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as group:
            total += len(group["self_C"])
    check(
        total == profile["val_queries"] == counts["validation_profile_queries"],
        "Generated validation groups differ from the configured profile size",
    )
    return dict(
        full_VAL_queries=counts["validation_queries"],
        full_TEST_queries=counts["test_queries"],
        available_generated_VAL_profile_queries=total,
        profile_groups=len(paths),
        profile_participants=sorted({g["key"][1] for g in profile["profile_groups"]}),
        full_generated_VAL_rollout_available_in_declared_run=False,
        full_rollout_split="test",
        calibration_source="oracle-history validation",
        interpretation=f"Only the saved {total} validation queries have generated histories in this profile.",
    )


def run(config):
    """Recompute saved word-history metrics on four TEST support subsets.

    Parameters
    ----------
    config : path-like
        JSON paths to split window tables, family metadata, frozen calibration, neural and
        oracle scores, original nine-arm summary, CPU anchors, backend registry, and
        their group-level predictions and audit trails. Group files are relocated by
        basename within each configured backend directory. Event order, candidate scores
        and full-support metrics are compared to the saved run.

    Returns
    -------
    dict
        Per-person and equal-person metrics, five paired contrasts and backend counts
        for all TEST rows, two exclusions and directly overlapping rows. Query flags
        and the summary are saved to the configured output directory.
    """
    c = read_json(config)
    # Earlier settings files contain paths only and use the published protocol.
    protocol = c.get("protocol")
    if protocol is None:
        default = (
            Path(__file__).resolve().parents[2]
            / "settings/configs/nieuwland/history_overlap.json"
        )
        protocol = read_json(default)["protocol"]
    counts = protocol["expected_counts"]
    metadata = read_json(c["family_metadata"])["family_raw_window_overlap"]
    window_tables_dir = (
        c["window_tables_dir"] if "window_tables_dir" in c else c["manifests"]
    )
    flags, timelines, frame = _overlap(
        window_tables_dir,
        metadata["by_split"]["test"]["overlapping_other_split_windows"],
        counts,
    )
    inventory = _profile_inventory(c, counts)
    ids = frame.event_id.tolist()
    neural, oracle = _arrays(c["neural"]), _arrays(c["oracle"])
    subjects, truth = neural["subject"], neural["truth"]
    check(
        neural["event_id"].tolist() == ids
        and subjects.tolist() == frame.subject.tolist(),
        "Neural query alignment differs",
    )
    check(
        neural["candidate_texts"][truth].tolist() == frame.text.tolist(),
        "Target words differ",
    )
    expected_ids = [opaque_query_id(i) for i in ids]
    check(
        oracle["query_id"].tolist() == expected_ids
        and np.array_equal(neural["candidate_texts"], oracle["candidate_texts"]),
        "Oracle anchors and neural scores use different rows or menus",
    )
    cal = read_json(c["calibration"])["result"]["oracle_past_transcript"]
    check(
        all(
            np.isclose(cal[k], value, rtol=0, atol=1e-15)
            for k, value in protocol["oracle_calibration"].items()
        ),
        "Calibration differs",
    )
    cpu_seal = read_json(c["cpu_seal"])["CPU_anchors"]
    cpu = _arrays(_archive_member(cpu_seal, c["cpu_anchor_dir"]))
    check(
        np.array_equal(cpu["query_id"], oracle["query_id"])
        and np.array_equal(cpu["row_to_context"], oracle["row_to_context"]),
        "CPU anchor identities differ from oracle",
    )
    registry = read_json(c["registry"])["entries"]
    check(
        len(registry) == counts["prediction_groups"],
        "Unexpected number of prediction groups",
    )
    scheduled_groups = {
        events[0]["event_id"]: (i, key, events)
        for i, (key, events) in enumerate(schedule(frame.to_dict("records")))
    }
    index = {name: i for i, name in enumerate(ids)}
    direct = np.array([flags[x] for x in ids], bool)
    history_count = np.zeros(len(ids), int)
    seen = set()
    backend = np.empty(len(ids), dtype="U12")
    statistics = {a: {k: np.empty(len(ids)) for k in STATISTICS} for a in ARMS}
    for entry in registry:
        kind = entry["backend"]
        check(kind in {"original_GPU", "CPU_v2"}, "Unknown backend")
        group_root = c["groups"][kind]
        prediction = _arrays(_archive_member(entry["predictions"], group_root))
        audit = read_json(_archive_member(entry["metadata"], group_root))["audit"]
        names = prediction["event_ids"].tolist()
        check(
            len(names) == len(set(names)) == entry["events"]
            and not seen.intersection(names),
            "Duplicate or missing group events",
        )
        _validate_history(audit, names, scheduled_groups, entry)
        indices = np.array([index[name] for name in names])
        seen.update(names)
        history_count[indices] = [
            sum(flags[i] for i in row["past_event_ids"]) for row in audit
        ]
        backend[indices] = kind
        anchors = oracle if kind == "original_GPU" else cpu
        context = anchors["scores"][anchors["row_to_context"][indices]]
        prior = np.broadcast_to(anchors["prior"], context.shape)
        scores = neural["scores"][indices]
        arms = {a: prediction[a] for a in RECURRENT}
        check(
            all(values.shape == scores.shape for values in arms.values()),
            "Recurrent predictions and neural scores use different rows or menus",
        )
        arms.update(
            oracle_C=context / cal["temperature"],
            oracle_CN=fuse(context, scores, cal),
            N=scores,
            P=prior / cal["temperature"],
            nohistory_CN=fuse(prior, scores, cal),
        )
        for arm, values in arms.items():
            stats = metrics(values, truth[indices])
            stats["emitted_top1"] = values.argmax(axis=1) == truth[indices]
            for name, stat in stats.items():
                statistics[arm][name][indices] = stat

    check(len(seen) == len(ids), "Incomplete saved predictions")
    history = history_count > 0
    supports = dict(
        all_test=np.ones(len(ids), bool),
        remove_direct_overlap=~direct,
        remove_direct_and_history_overlap=~direct & ~history,
        direct_overlap_only=direct,
    )
    reports = {
        name: _summaries(
            mask, subjects, backend, history, statistics, protocol["contrasts"]
        )
        for name, mask in supports.items()
    }
    saved = read_json(c["original_summary"])["arms"]
    for arm in ARMS:
        for stat in STATISTICS:
            check(
                np.isclose(
                    reports["all_test"]["arms"][arm][stat],
                    saved[arm][stat],
                    rtol=1e-10,
                    atol=1e-11,
                ),
                f"Full support differs from the frozen summary for {arm}/{stat}",
            )
    out = Path(c["output"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "query_flags.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "event_id",
                "subject",
                "backend",
                "direct_other_split_overlap",
                "history_contains_direct_overlap_query",
                "flagged_history_events",
            ]
        )
        writer.writerows(
            zip(
                ids,
                subjects,
                backend,
                direct.astype(int),
                history.astype(int),
                history_count,
            )
        )
    (out / "feasibility.json").write_text(json.dumps(inventory, indent=2) + "\n")
    summary = dict(
        status="complete",
        analysis_status="descriptive saved-prediction sensitivity",
        overlap_definition=metadata["definition"],
        direct_overlap_queries=int(direct.sum()),
        all_test_queries=len(ids),
        affected_participants=len(set(subjects[direct])),
        retained_queries_with_direct_overlap_in_history=int((~direct & history).sum()),
        per_timeline=timelines,
        reports=reports,
        full_nine_arm_summary_reproduced=True,
        exact_ID_binding=True,
        prediction_groups_checked=len(registry),
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary
