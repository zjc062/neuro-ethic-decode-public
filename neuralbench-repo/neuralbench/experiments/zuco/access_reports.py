"""Summarize paired held-out predictions with equal weight per participant."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..artifact_paths import existing_path
from .access_protocol import read, save_json


def summarize_access(config):
    """Aggregate the four access conditions with one vote per participant.

    Parameters
    ----------
    config : path-like
        Access configuration locating the paired prediction arrays and selection contract.
    """
    cfg = read(config)
    root = Path(cfg["results"])
    contract = read(root / "access_contract.json")
    people = [p for p in contract["contracts"] if p["eligible"]]
    records = []
    rows = []
    for p in people:
        folder = root / "folds" / p["subject"].split("/")[-1]
        result = read(folder / "complete.json")
        if result["subject"] != p["subject"] or result["n"] != len(p["test_event_ids"]):
            raise ValueError("Participant or held-out query support changed")
        records.append(result)
        for arm in cfg["arms"]:
            with np.load(
                folder / f"{arm}_predictions.npz", allow_pickle=False
            ) as predictions:
                if predictions["event_ids"].tolist() != p["test_event_ids"]:
                    raise ValueError("Held-out rows must match across access conditions")
                if arm == cfg["arms"][0]:
                    columns = predictions["target_columns"].copy()
                    gallery = predictions["gallery_texts"].copy()
                else:
                    np.testing.assert_array_equal(predictions["target_columns"], columns)
                    np.testing.assert_array_equal(predictions["gallery_texts"], gallery)
            rows.append(
                {"subject": p["subject"], "arm": arm, **result["conditions"][arm]}
            )
    pd.DataFrame(rows).to_csv(root / "participant_metrics.csv", index=False)
    means = {
        arm: {
            k: float(np.mean([r["conditions"][arm][k] for r in records]))
            for k in ("top1", "top5", "mrr")
        }
        for arm in cfg["arms"]
    }
    contrasts = {}
    for name, a, b in [
        ("unlabeled_minus_no_extra", "no_extra_target", "earlier_unlabeled_prefix"),
        ("labeled_minus_unlabeled", "earlier_unlabeled_prefix", "same_prefix_labeled"),
    ]:
        contrasts[name] = {
            "top1_difference": float(
                np.mean(
                    [
                        r["conditions"][b]["top1"] - r["conditions"][a]["top1"]
                        for r in records
                    ]
                )
            ),
            "wrong_to_correct": sum(
                r["transitions"][name]["wrong_to_correct"] for r in records
            ),
            "correct_to_wrong": sum(
                r["transitions"][name]["correct_to_wrong"] for r in records
            ),
        }
    save_json(
        root / "summary.json",
        {
            "status": "complete",
            "participants": len(people),
            "gallery_size": records[0]["gallery_size"],
            "prefix_windows": sum(len(p["prefix_rows"]) for p in people),
            "test_windows": sum(len(p["test_rows"]) for p in people),
            "equal_participant_metrics": means,
            "paired_differences": contrasts,
            "participant_results": records,
        },
    )


def summarize_dose(config):
    """Compare nested calibration doses with equal participant weights.

    Parameters
    ----------
    config : path-like
        Dose settings locating saved individual predictions and the nested-prefix design.
    """
    cfg = read(config)
    output = Path(cfg["results"])
    design = read(existing_path(output / "prefix_dose_design.json", "dose_manifest.json"))
    records = []
    for person in design["participants"]:
        folder = output / person["label"]
        record = read(folder / "complete.json")
        if record["subject"] != person["subject"] or record["queries"] != len(
            person["test_rows"]
        ):
            raise ValueError("Participant or held-out event support changed")
        records.append(record)
        for arm in cfg["arms"]:
            with np.load(folder / f"{arm}.npz", allow_pickle=False) as predictions:
                if predictions["event_id"].tolist() != person["test_event_ids"]:
                    raise ValueError(
                        "Dose conditions must use identical held-out queries"
                    )
                ranks = predictions["ranks"]
                expected = {
                    "queries": len(ranks),
                    "correct_top1": int((ranks < 1).sum()),
                    "top1": float((ranks < 1).mean()),
                    "top5": float((ranks < 5).mean()),
                    "mrr": float((1 / (1 + ranks)).mean()),
                }
                if record["arms"][arm] != expected:
                    raise ValueError("Published metrics and saved ranks disagree")
    means = {
        a: {
            m: sum(r["arms"][a][m] for r in records) / len(records)
            for m in ("top1", "top5", "mrr")
        }
        for a in cfg["arms"]
    }
    contrasts = {}
    for name, a, b in [
        ("dose_labeled", "half_span_labeled", "full_prefix_labeled"),
        ("dose_unlabeled", "half_span_unlabeled", "full_prefix_unlabeled"),
        ("labels_half", "half_span_unlabeled", "half_span_labeled"),
        ("labels_full", "full_prefix_unlabeled", "full_prefix_labeled"),
    ]:
        contrasts[name] = {m: means[b][m] - means[a][m] for m in means[a]}
    save_json(
        output / "summary.json",
        {
            "status": "complete",
            "participants": len(records),
            "queries": sum(r["queries"] for r in records),
            "candidates": records[0]["candidates"],
            "arms": means,
            "contrasts": contrasts,
            "per_participant": records,
        },
    )
