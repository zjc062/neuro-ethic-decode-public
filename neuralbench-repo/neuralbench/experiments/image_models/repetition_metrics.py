"""THINGS-EEG2 within-image repetition grouping, fixed menus and cohort statistics."""

from __future__ import annotations

import hashlib
import statistics
from copy import deepcopy

import numpy as np

VARIANTS = ("aligned", "pairing_control", "no_eeg_prior")


def unit(x):
    """L2-normalize each embedding along the last axis in float32.

    Parameters
    ----------
    x : array-like
        Embeddings with features on their final axis.

    Returns
    -------
    numpy.ndarray
        Unit-length embeddings. An all-zero input vector remains zero.
    """
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def grouped_queries(singles, fours, images=200):
    """Pair the same four trials across their two recording sessions.

    Parameters
    ----------
    singles, fours : list of dict
        Saved R1 and R4 queries for one participant and split, ordered by image.
    images : int
        Number of gallery images. Each image has four distinct trials.

    Returns
    -------
    dict of int to list of dict
        R1, R2 and R4 queries. Each R2 pair uses trial positions (0, 2)
        or (1, 3) within the corresponding R4 query.
    """
    if len(singles) != 4 * images or len(fours) != images:
        raise ValueError("Four genuine singleton trials per image are required.")
    pairs = []
    seen = set()
    for image, four in enumerate(fours):
        group = singles[4 * image : 4 * image + 4]
        if four["target_column"] != image or four["repeat_count"] != 4:
            raise ValueError("Saved R4 ordering changed.")
        for field in ("epoch_rows", "trial_ids", "sessions"):
            if (
                any(len(q[field]) != 1 for q in group)
                or [q[field][0] for q in group] != four[field]
            ):
                raise ValueError(f"R1/R4 {field} do not match.")
        for q in group:
            if q["repeat_count"] != 1 or any(
                q[k] != four[k]
                for k in (
                    "target_column",
                    "stimulus_id",
                    "subject",
                    "concept",
                    "image_key",
                )
            ):
                raise ValueError("R1/R4 participant/image identities do not match.")
        for q in [four, *group]:
            if q["session_signature"] != ",".join(map(str, sorted(q["sessions"]))):
                raise ValueError("Pairing stratum disagrees with trial sessions.")
        if len(set(four["trial_ids"])) != 4 or seen.intersection(four["trial_ids"]):
            raise ValueError("Repetition trials must be distinct.")
        seen.update(four["trial_ids"])
        a, b, c, d = four["sessions"]
        if not (a == b and c == d and a != c):
            raise ValueError("Expected two trials from each of two sessions.")
        for pair_id, slots in enumerate(((0, 2), (1, 3))):
            query = deepcopy(four)
            query.update(query_id=f"{four['stimulus_id']}:R2:{pair_id}", repeat_count=2)
            for field in ("epoch_rows", "trial_ids", "sessions"):
                query[field] = [four[field][slot] for slot in slots]
            query["session_signature"] = ",".join(map(str, sorted(query["sessions"])))
            pairs.append(query)
    return {1: singles, 2: pairs, 4: fours}


def derangement(queries, seed=33):
    """Assign each query a different image's prediction within its session stratum.

    Parameters
    ----------
    queries : list of dict
        Trial groups for one participant, split and repetition count.
    seed : int
        Published seed used to order candidate within-stratum rotations.

    Returns
    -------
    numpy.ndarray
        Integer donor prediction row for each recipient query.
    """
    source = np.arange(len(queries))
    groups = {}
    for i, q in enumerate(queries):
        groups.setdefault(q["session_signature"], []).append(i)
    for signature, indices in groups.items():
        indices = np.array(
            sorted(
                indices, key=lambda i: (queries[i]["stimulus_id"], queries[i]["query_id"])
            )
        )
        target = np.array([queries[i]["target_column"] for i in indices])
        offsets = sorted(
            range(1, len(indices)),
            key=lambda n: _digest(f"{seed}|pairing|{signature}|{n}"),
        )
        for offset in offsets:
            moved = np.roll(indices, offset)
            if np.all(target != np.array([queries[i]["target_column"] for i in moved])):
                source[indices] = moved
                break
        else:
            raise ValueError("No within-session-signature image derangement exists.")
    if len(np.unique(source)) != len(source):
        raise ValueError("Pairing control must be a permutation.")
    return source


def packed_scores(scores, queries, seed=33):
    """Build the two matched candidate menus used for rejection.

    Parameters
    ----------
    scores : numpy.ndarray
        Cosine similarities of shape (queries, 200), in saved gallery order.
    queries : list of dict
        Recipient stimulus identifiers and target columns in score row order.
    seed : int
        Published seed used to select the foil removed for each present menu.

    Returns
    -------
    dict of str to numpy.ndarray
        Target and foil columns, cosine maxima for the two 199-image menus
        and a flag indicating that the target won its present menu uniquely.
    """
    if scores.shape != (len(queries), 200) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores against the fixed 200-image gallery.")
    target = np.array([q["target_column"] for q in queries], np.int64)
    foil = np.array(
        [
            (t + 1 + int(_digest(f"{seed}|foil|{q['stimulus_id']}"), 16) % 199) % 200
            for t, q in zip(target, queries, strict=True)
        ],
        np.int64,
    )
    columns = np.arange(200)
    pc = np.stack([columns[columns != f] for f in foil])
    ac = np.stack([columns[columns != t] for t in target])
    present, absent = np.take_along_axis(scores, pc, 1), np.take_along_axis(scores, ac, 1)
    maximum = present.max(1)
    unique = (present == maximum[:, None]).sum(1) == 1
    correct = (pc[np.arange(len(scores)), present.argmax(1)] == target) & unique
    return dict(
        target=target,
        omitted_foil=foil,
        present_max=maximum,
        absent_max=absent.max(1),
        present_correct=correct,
    )


def threshold_from_calibration(absent):
    """Calibrate the strict acceptance cutoff from the absent-image condition.

    Parameters
    ----------
    absent : array-like
        Highest similarity in the target-absent menu for each calibration query.

    Returns
    -------
    float
        Higher 95th percentile of the calibration maxima.
    """
    return float(np.quantile(absent, 0.95, method="higher"))


def metrics(scores, packed, threshold):
    """Score closed-gallery retrieval and acceptance on a matched menu pair.

    Parameters
    ----------
    scores : numpy.ndarray
        Cosine similarities of shape (queries, 200).
    packed : dict
        Per-query arrays from :func:`packed_scores`.
    threshold : float
        Calibration cutoff for this participant, repeat count and control.

    Returns
    -------
    dict
        Counts and fractions for this split. Each cosine maximum must exceed
        the threshold. Precision among accepted queries is undefined when all
        present queries are rejected.
    """
    target = packed["target"]
    truth = scores[np.arange(len(scores)), target]
    rank = (scores >= truth[:, None]).sum(1)
    kept = packed["present_max"] > threshold
    correct = packed["present_correct"]
    absent = packed["absent_max"] > threshold
    ac, co = int(kept.sum()), int((kept & correct).sum())
    return dict(
        n=len(scores),
        threshold=threshold,
        closed_top1=float(np.mean(rank == 1)),
        closed_top5=float(np.mean(rank <= 5)),
        present_accepted_n=ac,
        present_correct_accepted_n=co,
        present_wrong_accepted_n=ac - co,
        absent_accepted_n=int(absent.sum()),
        present_correct_yield=float(np.mean(kept & correct)),
        present_wrong_yield=float(np.mean(kept & ~correct)),
        present_coverage=float(kept.mean()),
        present_precision=co / ac if ac else None,
        absent_false_acceptance=float(absent.mean()),
    )


def summarize(rows):
    """Aggregate image-level retrieval across the fixed ten-person cohort.

    Parameters
    ----------
    rows : list of dict
        Ninety test rows covering ten participants, three repeat counts and
        three controls. Each participant contributes 800 / repeat_count queries.

    Returns
    -------
    dict
        Per-condition averages, pooled and per-person precision, and paired
        participant effects. The primary effect is the equal-person mean
        difference in correct-retained yield between aligned R4 and R1.
    """
    if len(rows) != 90 or {(r["subject"], r["repeats"], r["variant"]) for r in rows} != {
        (s, r, v) for s in range(1, 11) for r in (1, 2, 4) for v in VARIANTS
    }:
        raise ValueError("Incomplete E2 condition grid.")
    summaries = []
    metric_names = (
        "closed_top1",
        "closed_top5",
        "present_correct_yield",
        "present_wrong_yield",
        "present_coverage",
        "absent_false_acceptance",
    )
    for repeats in (1, 2, 4):
        for variant in VARIANTS:
            selected = [
                r for r in rows if r["repeats"] == repeats and r["variant"] == variant
            ]
            accepted = sum(r["present_accepted_n"] for r in selected)
            correct = sum(r["present_correct_accepted_n"] for r in selected)
            precision = [
                r["present_precision"]
                for r in selected
                if r["present_precision"] is not None
            ]
            summaries.append(
                dict(
                    repeats=repeats,
                    variant=variant,
                    n_queries=sum(r["n"] for r in selected),
                    means={
                        m: statistics.mean(r[m] for r in selected) for m in metric_names
                    },
                    pooled_precision=correct / accepted if accepted else None,
                    defined_person_precision_mean=statistics.mean(precision)
                    if precision
                    else None,
                    defined_precision_participants=len(precision),
                )
            )
    effects = []
    for subject in range(1, 11):
        selected = {
            (r["repeats"], r["variant"]): r for r in rows if r["subject"] == subject
        }
        effects.append(
            dict(
                subject=subject,
                correct_retained_yield_R4_minus_R1=selected[4, "aligned"][
                    "present_correct_yield"
                ]
                - selected[1, "aligned"]["present_correct_yield"],
                matched_minus_mismatched_top1={
                    str(r): selected[r, "aligned"]["closed_top1"]
                    - selected[r, "pairing_control"]["closed_top1"]
                    for r in (1, 2, 4)
                },
            )
        )
    primary = statistics.mean(r["correct_retained_yield_R4_minus_R1"] for r in effects)
    return dict(
        status="complete",
        participants=10,
        seed=33,
        new_training=False,
        repeats=[1, 2, 4],
        rows=rows,
        conditions=summaries,
        participant_effects=effects,
        primary_mean_R4_minus_R1=primary,
        **{"test/correct_retained_yield_R4_minus_R1": primary},
        units="10 participants sharing 200 images; 4/2/1 queries per image. Equal repeats within image, images within person, then people.",
        thresholds="Each participant/repetition/control CAL absent higher q95; strict greater than. Nominal CAL criterion, not guaranteed TEST FAR.",
        limitations=[
            "Exploratory reuse of previously inspected TEST support and R1/R4 endpoints.",
            "No population uncertainty or significance test; no new independent people.",
            "Target absent means removed from a fixed 199-item candidate menu, not absence of intent.",
            "RSVP responses can contain neighboring-stimulus information; pairing control is evaluation-only.",
            "R2 uses the same original four trials, grouped into two cross-session pairs; no new acquisition.",
        ],
    )
