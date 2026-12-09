"""Validation-selected late fusion and held-out paired retrieval metrics."""

from __future__ import annotations

import hashlib

import numpy as np

from . import read_scoring_settings


def validate_scores(scores, truth):
    """Validate the finite score matrix and target column for each query.

    Parameters
    ----------
    scores : array-like
        Finite score matrix with shape (queries, candidates).
    truth : array-like
        Zero-based target column for each query, shape (queries,).

    Returns
    -------
    tuple of numpy.ndarray
        Aligned scores as float64 and target columns as int64.
    """
    scores = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.int64)
    if scores.ndim != 2 or truth.shape != (len(scores),) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores/truth shapes or nonfinite scores")
    if len(truth) == 0 or np.any(truth < 0) or np.any(truth >= scores.shape[1]):
        raise ValueError("Empty/out-of-menu truth")
    return scores, truth


def log_losses(scores, truth):
    """Compute conditional-gallery log loss per query.

    Parameters
    ----------
    scores : array-like
        Finite score matrix with shape (queries, candidates).
    truth : array-like
        Zero-based target column for each query, shape (queries,).

    Returns
    -------
    numpy.ndarray
        Losses in nats, shape (queries,).
    """
    scores, truth = validate_scores(scores, truth)
    maximum = scores.max(1)
    return (
        maximum
        + np.log(np.exp(scores - maximum[:, None]).sum(1))
        - scores[np.arange(len(scores)), truth]
    )


def equal_person(values, subjects):
    """Average equally across participant means.

    Parameters
    ----------
    values : array-like
        One scalar metric per query, shape (queries,).
    subjects : array-like
        Participant ID for each query, shape (queries,).

    Returns
    -------
    float
        Unweighted mean of within-participant means.
    """
    values = np.asarray(values)
    subjects = np.asarray(subjects)
    if values.shape != subjects.shape:
        raise ValueError("Subject shape mismatch")
    return float(
        np.mean([values[subjects == person].mean() for person in sorted(set(subjects))])
    )


def neural_z(scores, scale):
    """Center each neural query over its candidate menu and divide by the validation scale.

    Parameters
    ----------
    scores : array-like
        Finite score matrix with shape (queries, candidates).
    scale : float
        Positive root-mean-square scale estimated on validation scores.

    Returns
    -------
    numpy.ndarray
        Scaled neural scores, shape (queries, candidates).
    """
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid neural scale")
    return (scores - scores.mean(1, keepdims=True)) / scale


def fuse(context_scores, neural_scores, calibration):
    """Combine temperature-scaled context scores with calibrated neural scores.

    Parameters
    ----------
    context_scores : array-like
        GPT-2 continuation log scores in nats, shape (queries, candidates).
    neural_scores : array-like
        Frozen EEG compatibility scores in the same row and column order, shape
        (queries, candidates).
    calibration : dict
        Temperature, neural scale and fusion weight selected on validation queries.

    Returns
    -------
    numpy.ndarray
        Late-fusion scores, shape (queries, candidates).
    """
    c = np.asarray(context_scores, dtype=np.float64) / calibration["temperature"]
    if c.shape != np.shape(neural_scores):
        raise ValueError("C/N menu or row mismatch")
    return c + calibration["lambda"] * neural_z(
        neural_scores, calibration["neural_scale"]
    )


def calibrate(context_scores, neural_scores, truth, subjects, *, grid=None):
    """Select temperature and neural weight on validation queries only.

    Parameters
    ----------
    context_scores : array-like
        GPT-2 continuation log scores in nats, shape (queries, candidates).
    neural_scores : array-like
        Frozen EEG compatibility scores in the same row and column order, shape
        (queries, candidates).
    truth : array-like
        Zero-based target column for each query, shape (queries,).
    subjects : array-like
        Participant ID for each query, shape (queries,).

    grid : dict, optional
        Temperatures and neural weights to evaluate. Defaults to the shared scoring settings.

    Returns
    -------
    dict
        Chosen temperature, weight, neural scale and equal-person validation grid
        losses.
    """
    c, truth = validate_scores(context_scores, truth)
    n, _ = validate_scores(neural_scores, truth)
    if c.shape != n.shape:
        raise ValueError("C/N shape mismatch")
    centered = n - n.mean(1, keepdims=True)
    scale = float(np.sqrt(equal_person(np.mean(centered**2, axis=1), subjects)))
    constant = scale == 0.0
    if constant:
        scale = 1.0
    if grid is None:
        grid = read_scoring_settings()["calibration"]
    temperatures = grid["temperatures"]
    weights = grid["neural_weights"]
    if not temperatures or not all(np.isfinite(t) and t > 0 for t in temperatures):
        raise ValueError("Calibration temperatures must be positive and finite")
    if not weights or not all(np.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("Neural weights must be nonnegative and finite")
    table_t = [
        dict(temperature=t, loss=equal_person(log_losses(c / t, truth), subjects))
        for t in temperatures
    ]
    # Deterministic minimum; exact temperature ties prefer unit temperature.
    chosen = min(
        table_t,
        key=lambda row: (row["loss"], abs(row["temperature"] - 1), row["temperature"]),
    )["temperature"]
    z = neural_z(n, scale)
    table_l = [
        dict(weight=w, loss=equal_person(log_losses(c / chosen + w * z, truth), subjects))
        for w in weights
    ]
    weight = min(table_l, key=lambda row: (row["loss"], row["weight"]))["weight"]
    return dict(
        split="val",
        temperature=chosen,
        **{"lambda": weight},
        neural_scale=scale,
        constant_neural_scores=constant,
        temperature_selection=table_t,
        weight_selection=table_l,
        validation_rows=len(truth),
        validation_gallery=c.shape[1],
        participants=len(set(subjects)),
        objective="equal-person mean conditional-gallery log loss",
        original_validation_reused=True,
        no_new_EEG_training=True,
    )


def metrics(scores, truth):
    """Measure retrieval under average ranks for tied candidates.

    Parameters
    ----------
    scores : array-like
        Finite score matrix with shape (queries, candidates).
    truth : array-like
        Zero-based target column for each query, shape (queries,).

    Returns
    -------
    dict of numpy.ndarray
        Top-1, top-5, reciprocal rank, expected tie top-1 and loss in nats, each shape
        (queries,).
    """
    scores, truth = validate_scores(scores, truth)
    target = scores[np.arange(len(scores)), truth][:, None]
    greater = (scores > target).sum(1)
    equal = (scores == target).sum(1)
    rank = greater + (equal - 1) / 2
    return dict(
        top1=(rank < 1).astype(float),
        top5=(rank < min(5, scores.shape[1])).astype(float),
        mrr=1 / (rank + 1),
        expected_tie_top1=np.clip((1 - greater) / equal, 0, 1),
        log_loss=log_losses(scores, truth),
    )


def mismatch_mapping(
    event_ids, subjects, timelines, texts, starts, durations, *, saved=None
):
    """Assign disjoint-window, different-target donors within each participant and timeline.

    Parameters
    ----------
    event_ids : array-like
        Unique query IDs ordered as the score rows.
    subjects : array-like
        Participant ID for each query, shape (queries,).
    timelines : array-like
        Recording ID per query.
    texts : array-like
        Target surface text per query.
    starts : array-like
        EEG window start times in seconds.
    durations : array-like
        EEG window durations in seconds.
    saved : path-like, optional
        Held-out query_metrics.npz with the original donor rows and matching event
        and participant identifiers. A supplied assignment takes precedence over
        the configured ordering for a newly generated mismatch control.

    Returns
    -------
    tuple
        Donor row indices with -1 for excluded strata, and descriptions of strata
        lacking a full matching.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    event_ids = np.asarray(event_ids)
    subjects = np.asarray(subjects)
    timelines = np.asarray(timelines)
    texts = np.asarray(texts)
    starts = np.asarray(starts, dtype=float)
    durations = np.asarray(durations, dtype=float)
    donors = np.full(len(event_ids), -1, dtype=np.int64)
    if saved is not None:
        with np.load(saved, allow_pickle=False) as archive:
            if not np.array_equal(event_ids, archive["event_id"]) or not np.array_equal(
                subjects, archive["subject"]
            ):
                raise ValueError(
                    "Saved donor assignments refer to different queries or participants"
                )
            indices = archive["donor_rows"]
            if indices.shape != donors.shape or indices.dtype.kind not in "iu":
                raise ValueError("Expected one integer donor index per query")
            if (indices < -1).any() or (indices >= len(event_ids)).any():
                raise ValueError("Saved donor index falls outside the query table")
            donors = indices.astype(np.int64)
    excluded = []

    ordering = read_scoring_settings()["mismatch_ordering"]
    prefix = f"{ordering['seed']}|{ordering['protocol']}|"

    def stable(index):
        # This ordering fixes the donor pairs in the published mismatch control.
        return hashlib.sha256((prefix + str(event_ids[index])).encode()).digest()

    for person, timeline in sorted(set(zip(subjects, timelines))):
        rows = np.flatnonzero((subjects == person) & (timelines == timeline))
        if saved is None:
            rows = np.asarray(sorted(rows, key=stable))
        elif np.any(donors[rows] != -1):
            paired = donors[rows]
            if (
                not np.array_equal(np.sort(paired), rows)
                or np.any(texts[paired] == texts[rows])
                or not np.all(
                    (starts[paired] + durations[paired] <= starts[rows])
                    | (starts[rows] + durations[rows] <= starts[paired])
                )
            ):
                raise ValueError(
                    "Saved donors violate participant, timeline, target or window pairing"
                )
            continue
        # A wholly excluded saved stratum must actually have no complete matching.
        begins = starts[rows]
        ends = begins + durations[rows]
        allowed = (texts[rows, None] != texts[rows][None, :]) & (
            (ends[:, None] <= begins[None, :]) | (ends[None, :] <= begins[:, None])
        )
        np.fill_diagonal(allowed, False)
        matching = maximum_bipartite_matching(csr_matrix(allowed), perm_type="column")
        if np.any(matching < 0):
            excluded.append(
                dict(
                    subject=str(person),
                    timeline=str(timeline),
                    rows=len(rows),
                    reason="no_complete_disjoint_different_target_bijection",
                )
            )
            continue
        if saved is not None:
            raise ValueError("Saved donors exclude a stratum with a complete matching")
        donors[rows] = rows[matching]
    return donors, excluded


def evaluate(prior, context, neural, truth, subjects, calibration, donors):
    """Compare prior, context, EEG, fusion and cross-query mismatches on held-out predictions.

    Parameters
    ----------
    prior : array-like
        Empty-context prior log scores for the held-out candidate menu, shape
        (candidates,).
    context : array-like
        GPT-2 continuation log scores in nats, shape (queries, candidates).
    neural : array-like
        Frozen EEG compatibility scores in the same row and column order, shape
        (queries, candidates).
    truth : array-like
        Zero-based target column for each query, shape (queries,).
    subjects : array-like
        Participant ID for each query, shape (queries,).
    calibration : dict
        Temperature, neural scale and fusion weight selected on validation queries.
    donors : numpy.ndarray
        Matched donor row index per query or -1 for a stratum with no complete
        matching.

    Returns
    -------
    tuple of dict
        A participant-balanced summary and paired per-query metric arrays.
    """
    c = np.asarray(context, dtype=np.float64) / calibration["temperature"]
    p = np.broadcast_to(
        np.asarray(prior, dtype=np.float64) / calibration["temperature"], c.shape
    )
    cn = fuse(context, neural, calibration)
    arrays = {
        name: metrics(scores, truth)
        for name, scores in [("P", p), ("C", c), ("N", neural), ("CN", cn)]
    }
    rows = []
    for person in sorted(set(subjects)):
        mask = subjects == person
        entry = dict(subject=str(person), rows=int(mask.sum()), arms={})
        for arm, stats in arrays.items():
            entry["arms"][arm] = {k: float(v[mask].mean()) for k, v in stats.items()}
        entry["CN_minus_C_top1"] = float(
            (arrays["CN"]["top1"][mask] - arrays["C"]["top1"][mask]).mean()
        )
        rows.append(entry)
    eligible = np.flatnonzero(donors >= 0)
    mismatch = None
    if len(eligible):
        mismatch_scores = fuse(context[eligible], neural[donors[eligible]], calibration)
        stats = metrics(mismatch_scores, truth[eligible])
        aligned = metrics(cn[eligible], truth[eligible])
        mismatch = dict(
            rows=len(eligible),
            participants=len(set(subjects[eligible])),
            aligned={k: equal_person(v, subjects[eligible]) for k, v in aligned.items()},
            mismatched={k: equal_person(v, subjects[eligible]) for k, v in stats.items()},
            paired_top1_gain=equal_person(
                aligned["top1"] - stats["top1"], subjects[eligible]
            ),
            scope="Alignment perturbation under fixed receiver context, not conditional randomization",
        )
        for k, v in stats.items():
            expanded = np.full(len(subjects), np.nan)
            expanded[eligible] = v
            arrays.setdefault("CN_mismatch", {})[k] = expanded
    before = arrays["C"]["top1"].astype(bool)
    after = arrays["CN"]["top1"].astype(bool)
    summary = dict(
        rows=len(subjects),
        participants=len(set(subjects)),
        gallery=c.shape[1],
        primary_CN_minus_C_top1=equal_person(
            arrays["CN"]["top1"] - arrays["C"]["top1"], subjects
        ),
        conditional_log_loss_gain=equal_person(
            arrays["C"]["log_loss"] - arrays["CN"]["log_loss"], subjects
        ),
        context_minus_prior_top1=equal_person(
            arrays["C"]["top1"] - arrays["P"]["top1"], subjects
        ),
        arms={
            arm: {k: equal_person(v, subjects) for k, v in stats.items()}
            for arm, stats in arrays.items()
            if arm != "CN_mismatch"
        },
        repairs=int((~before & after).sum()),
        damages=int((before & ~after).sum()),
        transition_rule="Native Top1 midrank acceptance; not literal decoded-string edit alignment",
        mismatch=mismatch,
        per_person=rows,
        inference="Descriptive equal-person paired effects, no CIs, new seeds or significance tests",
        log_loss_interpretation="Finite evaluation-gallery predictive scores; not a mutual-information bound",
        neural_only_log_loss="Uncalibrated native-score diagnostic, not primary probabilistic comparison",
    )
    return summary, arrays
