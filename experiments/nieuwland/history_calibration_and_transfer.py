"""Validation calibration and cross-site evaluation of Nieuwland word histories."""

import csv
from pathlib import Path

import numpy as np

from ..language import read_scoring_settings
from ..language.fusion_metrics import (
    calibrate,
    equal_person,
    log_losses,
    metrics,
    neural_z,
)
from ..language.fusion_scoring import FrozenScorer
from ..language.window_tables import history_table_path
from .word_history import ContextScores, _read, _save
from .word_history_policy import eligible, schedule, shared_history


def _inputs(c, split):
    paths = c["splits"][split]
    with history_table_path(paths, split).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(paths["neural"]) as archive:
        scores, people, words, ids = (
            archive[k] for k in ("scores", "subject", "candidate_texts", "event_id")
        )
        truth = archive["truth"] if split != "london" else None
    if (
        not rows
        or ids.tolist() != [r["event_id"] for r in rows]
        or len(set(ids)) != len(rows)
    ):
        raise ValueError(
            "The event table and scores must have the same event IDs in the same order"
        )
    if people.tolist() != [r["subject"] for r in rows] or scores.shape != (
        len(ids),
        len(words),
    ):
        raise ValueError("Different participant or gallery dimensions")
    if not np.isfinite(scores).all() or len(set(words)) != len(words):
        raise ValueError("Invalid neural scores or candidate words")
    if {r["split"] for r in rows} != {"test" if split == "london" else split}:
        raise ValueError("History schedule crosses splits")
    if truth is not None and (
        truth.dtype.kind not in "ui"
        or (truth < 0).any()
        or (truth >= len(words)).any()
        or words[truth].tolist() != [r["text"] for r in rows]
    ):
        raise ValueError("Source targets disagree with the gallery")
    return rows, scores, people, words.tolist(), truth


def _trajectory(groups, words, neural, model, kind, temperature, weight, scale):
    """Return raw LM scores in the order of the input events after rolling out a single policy."""
    raw = np.empty(neural.shape, dtype=np.float64)
    for _, events in groups:
        if kind == "shared":
            for item in shared_history(events, words, neural):
                raw[item["index"]] = model(item["context"])
            continue
        emitted = {}
        for event in events:
            past = eligible(events, event)
            prefix = " ".join(words[emitted[e["source_id"]]] for e in past)
            index = event["index"]
            raw[index] = model(prefix)
            n = neural[index].astype(np.float64)
            score = raw[index] / temperature + weight * (n - n.mean()) / scale
            emitted[event["source_id"]] = int(np.argmax(score))
    return raw


def calibrate_history(config):
    """Select fusion parameters on fixed-neural and recursive validation histories.

    Parameters
    ----------
    config : path-like
        JSON describing the source validation EEG scores, chronological metadata
        and local GPT-2 snapshot. The two policies use the same word gallery.

    Returns
    -------
    dict
        Selected temperatures and neural weights, the validation scale and
        participant-balanced validation log losses across each selection grid.
    """
    c = _read(config)
    rows, neural, people, words, truth = _inputs(c, "val")
    groups = schedule(rows)
    scorer = ContextScores(FrozenScorer(c["snapshot"], device=c["device"]), words)
    shared = _trajectory(groups, words, neural, scorer, "shared", 1, 0, 1)
    grid = read_scoring_settings()["calibration"]
    a = calibrate(shared, neural, truth, people, grid=grid)
    del shared
    scale = a["neural_scale"]
    z = neural_z(neural, scale)
    contexts = _trajectory(groups, words, neural, scorer, "recursive", 1, 0, scale)
    temperatures = [
        {"temperature": t, "loss": equal_person(log_losses(contexts / t, truth), people)}
        for t in grid["temperatures"]
    ]
    t = min(
        temperatures,
        key=lambda r: (r["loss"], abs(r["temperature"] - 1), r["temperature"]),
    )["temperature"]
    language_only_loss = equal_person(log_losses(contexts / t, truth), people)
    del contexts
    weights = []
    for w in grid["neural_weights"]:
        if w:
            contexts = _trajectory(
                groups, words, neural, scorer, "recursive", t, w, scale
            )
            loss = equal_person(log_losses(contexts / t + w * z, truth), people)
            del contexts
        else:
            loss = language_only_loss
        weights.append({"weight": w, "loss": loss})
    w = min(weights, key=lambda r: (r["loss"], r["weight"]))["weight"]
    old = _read(c["oracle_calibration"])["result"]["oracle_past_transcript"]
    if not np.isclose(scale, old["neural_scale"], atol=1e-12, rtol=1e-12):
        raise ValueError("Original and regenerated validation scales differ")
    result = {
        "A": a,
        "B": {
            "temperature": t,
            "lambda": w,
            "neural_scale": scale,
            "temperature_selection": temperatures,
            "weight_selection": weights,
        },
        "original": old,
    }
    _save(Path(c["output"]) / "calibration.json", result)
    return result


def evaluate_history(config, split):
    """Apply five prespecified history policies to source or London test EEG.

    Parameters
    ----------
    config : path-like
        Same JSON used for validation calibration. London schedules carry
        timing and participant identity. Their target words live in a sidecar.
    split : {'test', 'london'}
        Source-site test or unseen London participants using the source gallery.

    Returns
    -------
    dict
        Per-person retrieval statistics, equal-participant and pooled metrics,
        and paired differences for the three prespecified contrasts.
    """
    if split not in ("test", "london"):
        raise ValueError("Expected test or london")
    c = _read(config)
    out = Path(c["output"])
    fitted = _read(out / "calibration.json")
    rows, neural, people, words, truth = _inputs(c, split)
    groups = schedule(rows)
    scorer = ContextScores(FrozenScorer(c["snapshot"], device=c["device"]), words)
    scale = fitted["A"]["neural_scale"]
    a, b, old = (fitted[k] for k in ("A", "B", "original"))
    specs = {
        "selected_recursive_CN": ("recursive", b["temperature"], b["lambda"]),
        "old_recursive_CN": ("recursive", old["temperature"], old["lambda"]),
        "recursive_C": ("recursive", b["temperature"], 0.0),
        "shared_C": ("shared", a["temperature"], 0.0),
        "shared_CN": ("shared", a["temperature"], a["lambda"]),
    }
    # Cache by emitted policy. The two shared readouts use identical prefixes.
    raw = {}
    for kind, t, w in specs.values():
        key = (kind,) if kind == "shared" else (kind, t if w else 1.0, w)
        if key not in raw:
            raw[key] = _trajectory(groups, words, neural, scorer, kind, t, w, scale)
    if split == "london":
        import pandas as pd

        targets = pd.read_csv(c["splits"][split]["targets"], keep_default_na=False)
        if targets.event_id.tolist() != [row["event_id"] for row in rows]:
            raise ValueError("London targets do not match predicted queries")
        lookup = {word: i for i, word in enumerate(words)}
        truth = np.array([lookup[word] for word in targets.target_text])
    arrays = {}
    z = neural_z(neural, scale)
    for name, (kind, t, w) in specs.items():
        key = (kind,) if kind == "shared" else (kind, t if w else 1.0, w)
        scores = raw[key] / t + w * z
        arrays[name] = metrics(scores, truth)
        arrays[name]["emitted_top1"] = (scores.argmax(axis=1) == truth).astype(float)
        arrays[name]["log_loss"] = log_losses(scores, truth)
    contrasts = (
        ("selected_recursive_CN", "old_recursive_CN"),
        ("shared_CN", "shared_C"),
        ("selected_recursive_CN", "recursive_C"),
    )
    result = {
        "queries": len(rows),
        "groups": len(groups),
        "participants": len(set(people)),
        "arms_equal_person": {
            a: {k: equal_person(v, people) for k, v in m.items()}
            for a, m in arrays.items()
        },
        "arms_pooled_queries": {
            a: {k: float(v.mean()) for k, v in m.items()} for a, m in arrays.items()
        },
        "paired_effects_equal_person": {
            f"{a}-minus-{b}": {
                k: equal_person(v - arrays[b][k], people) for k, v in arrays[a].items()
            }
            for a, b in contrasts
        },
        "per_person": [
            {
                "subject": str(p),
                "queries": int((people == p).sum()),
                "arms": {
                    a: {k: float(v[people == p].mean()) for k, v in m.items()}
                    for a, m in arrays.items()
                },
            }
            for p in sorted(set(people))
        ],
    }
    _save(out / split / "summary.json", result)
    np.savez_compressed(
        out / split / "query_metrics.npz",
        event_id=np.array([r["event_id"] for r in rows]),
        subject=people,
        **{f"{a}__{k}": v for a, m in arrays.items() for k, v in m.items()},
    )
    return result
