"""Frozen score fusion and label-blind support controls; no native data imports."""

import hashlib
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


def _stable_order(value):
    """Reproduce the paper's deterministic sample ordering within a donor stratum."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def interval(row, window_samples=2048):
    """Return the half-open raw interval occupied by a neural window.

    Parameters
    ----------
    row : dict
        Event with integer ``start_sample`` in the recording.
    window_samples : int
        Width in samples, 2048 for one second of native Brain Treebank data.

    Returns
    -------
    tuple of int
        Inclusive start and exclusive stop in native samples.
    """
    return int(row["start_sample"]), int(row["start_sample"]) + window_samples


def overlap(left, right, window_samples=2048):
    """Determine if two windows share raw samples from the same recording.

    Parameters
    ----------
    left, right : dict
        Event records with subject, trial and start_sample.
    window_samples : int
        Width of each window in recording samples.

    Returns
    -------
    bool
        True for intersecting half-open time intervals within one trial.
    """
    if (left["subject"], left["trial"]) != (right["subject"], right["trial"]):
        return False
    a, b = interval(left, window_samples)
    c, d = interval(right, window_samples)
    return a < d and c < b


def purge_against(rows, protected, window_samples=2048):
    """Remove windows overlapping any protected window from the same recording.

    Parameters
    ----------
    rows, protected : list of dict
        Candidate and protected native rows. Only participant, trial, sample ID
        and integer start sample enter the support check.
    window_samples : int
        Length of every window in samples, normally 2048 at 2048 Hz.

    Returns
    -------
    indices : ndarray of int
        Indices of the surviving ``rows`` in their input order.
    exclusions : list of dict
        Removed event IDs and counts of intersecting protected windows.
    """
    grouped = defaultdict(list)
    for r in protected:
        grouped[(r["subject"], r["trial"])].append(int(r["start_sample"]))
    starts = {k: np.sort(v) for k, v in grouped.items()}
    kept, removed = [], []
    for i, row in enumerate(rows):
        values = starts.get((row["subject"], row["trial"]), np.array([], dtype=np.int64))
        lo, hi = interval(row, window_samples)
        # All native windows have identical support length, so this is exact.
        left = int(np.searchsorted(values, lo - window_samples, side="right"))
        right = int(np.searchsorted(values, hi, side="left"))
        if left == right:
            kept.append(i)
        else:
            removed.append(
                {
                    "sample_id": row["sample_id"],
                    "reason": "raw_support_overlap",
                    "protected_overlap_count": right - left,
                }
            )
    return np.asarray(kept, dtype=np.int64), removed


def development_partition(val_rows, test_rows, window_samples=2048):
    """Build disjoint target-session calibration and selection sets.

    Parameters
    ----------
    val_rows, test_rows : list of dict
        Official VAL and TEST event timing metadata in native sample order.
    window_samples : int
        Length of the equal-width raw windows in samples (2048 equals one second).

    Returns
    -------
    calibration, selection : ndarray of int
        Indices into VAL. After purging TEST overlaps, order by onset and event ID,
        halve chronologically, then purge overlaps at the calibration boundary.
    partition : dict
        Retained IDs and the two sets of exclusions.
    """
    safe, exclusions = purge_against(val_rows, test_rows, window_samples)
    ordered = sorted(
        safe.tolist(),
        key=lambda i: (val_rows[i]["start_sample"], val_rows[i]["sample_id"]),
    )
    midpoint = len(ordered) // 2
    cal_proposed, select = ordered[:midpoint], ordered[midpoint:]
    local, boundary_exclusions = purge_against(
        [val_rows[i] for i in cal_proposed], [val_rows[i] for i in select], window_samples
    )
    cal = np.asarray([cal_proposed[i] for i in local], dtype=np.int64)
    for row in exclusions:
        row["protected_split"] = "official_test"
    for row in boundary_exclusions:
        row["protected_split"] = "development_selection"
    return (
        cal,
        np.asarray(select, dtype=np.int64),
        {
            "original_val_count": len(val_rows),
            "official_test_count": len(test_rows),
            "val_test_exclusions": exclusions,
            "cal_selection_exclusions": boundary_exclusions,
            "calibration_ids": [val_rows[i]["sample_id"] for i in cal],
            "selection_ids": [val_rows[i]["sample_id"] for i in select],
            "ordering": "start_sample then sample_id; split at floor(N/2), no label stratification",
            "test_labels_used_for_partition": False,
        },
    )


def context_key(features):
    # Match the FULL original lexical dictionary, including OOV words, not a
    # TRAIN-vocabulary vector that can collapse distinct unseen histories.
    """Encode the full lexical history for exact comparison, including unseen words.

    Parameters
    ----------
    features : dict
        Complete position-specific lag features for one recipient.

    Returns
    -------
    str
        Canonical encoding used for equality within donor strata.
    """
    return json.dumps(features, sort_keys=True, separators=(",", ":"))


def donors(rows, contexts, window_samples=2048):
    """Find the maximum feasible one-to-one exact-context mismatch per recording.

    Parameters
    ----------
    rows : list of dict
        Ordered rows for one split with participant, trial, sample ID and start.
    contexts : list of dict
        Full lexical features corresponding to each row. Use empty dicts when
        matching on task alone.
    window_samples : int
        Length of each raw window in recording samples. Donors must not overlap.

    Returns
    -------
    mapping : ndarray of int, shape (n_rows,)
        Assigned donor row for each eligible recipient and -1 for exclusions.
    support : dict
        Eligible counts, recipient/donor IDs and reasons for exclusions.
        Assignment uses recording and context strata without consulting labels.
    """
    assert len(rows) == len(contexts)
    groups = defaultdict(list)
    for i, (r, c) in enumerate(zip(rows, contexts)):
        groups[(r["subject"], r["trial"], context_key(c))].append(i)
    mapping = np.full(len(rows), -1, dtype=np.int64)
    reasons = {}
    group_sizes = []
    for key, indices in sorted(groups.items()):
        indices.sort(key=lambda i: _stable_order(rows[i]["sample_id"]))
        n = len(indices)
        group_sizes.append(n)
        if n == 1:
            reasons[indices[0]] = "singleton_exact_context"
            continue
        starts = np.asarray([rows[i]["start_sample"] for i in indices], dtype=np.int64)
        allowed = np.abs(starts[:, None] - starts[None, :]) >= window_samples
        # Label-blind stable ordering + deterministic lexicographic numerical
        # tie breaker. Its total cost is < 0.25 for any assignment.
        rowidx, colidx = np.indices((n, n))
        tie = ((rowidx * 104729 + colidx * 13007 + rowidx * colidx * 997) % 100003) / (
            100004.0 * 4 * n
        )
        cost = np.where(allowed, tie, float(n + 1))
        np.fill_diagonal(cost, 1.0)
        recipient, donor = linear_sum_assignment(cost)
        for a, b in zip(recipient.tolist(), donor.tolist()):
            i, j = indices[a], indices[b]
            if a == b:
                reasons[i] = "no_nonoverlap_cycle_cover_assignment"
            else:
                assert allowed[a, b], "Forbidden donor was assigned"
                mapping[i] = j
    eligible = np.flatnonzero(mapping >= 0)
    assert set(mapping[eligible]) == set(eligible)
    for i in eligible:
        j = mapping[i]
        assert i != j and not overlap(rows[i], rows[j], window_samples)
        assert context_key(contexts[i]) == context_key(contexts[j])
    support = {
        "matching": "maximum-cardinality label-blind exact-context nonoverlap cycle cover",
        "strata": "participant and native target session and supplied split and full context dictionary",
        "rows": len(rows),
        "eligible": len(eligible),
        "group_count": len(groups),
        "group_size_histogram": {
            str(n): group_sizes.count(n) for n in sorted(set(group_sizes))
        },
        "assignments": [
            {
                "recipient_id": rows[i]["sample_id"],
                "donor_id": rows[mapping[i]]["sample_id"],
            }
            for i in eligible
        ],
        "exclusions": [
            {"sample_id": rows[i]["sample_id"], "reason": reasons[i]}
            for i in range(len(rows))
            if mapping[i] < 0
        ],
        "uses_labels": False,
        "conditions_on_opposite_target_class": False,
    }
    return mapping, support


def logits(probability, epsilon=1e-6):
    """Convert base classifier probabilities to finite clipped logits.

    Parameters
    ----------
    probability : array-like
        Class-1 probabilities, one per event.
    epsilon : float
        Clip posterior probabilities to [epsilon, 1 - epsilon].

    Returns
    -------
    ndarray
        Log odds in the same shape as the input.
    """
    p = np.clip(np.asarray(probability, dtype=np.float64), epsilon, 1 - epsilon)
    return np.log(p) - np.log1p(-p)


def fit_calibration(p_context, p_neural, y, model):
    """Fit context-only and joint classifiers on the same calibration events.

    Parameters
    ----------
    p_context, p_neural : array-like of shape (n_calibration,)
        Class-1 probabilities of TRAIN-fitted base models for purged calibration rows.
    y : array-like of shape (n_calibration,)
        Binary labels for those rows.
    model : dict
        Parameters for both scikit-learn logistic regressions.

    Returns
    -------
    tuple of LogisticRegression
        Fitted classifiers on the context logit alone and both base logits.
    """
    zc, zn = logits(p_context), logits(p_neural)
    c = LogisticRegression(**model).fit(zc[:, None], y)
    joint = LogisticRegression(**model).fit(np.column_stack((zc, zn)), y)
    for clf in (c, joint):
        assert list(clf.classes_) == [0, 1]
        assert int(clf.n_iter_.max()) < model["max_iter"], "Calibration did not converge"
    return c, joint


def calibrated_outputs(p_context, p_neural, calibration, lam):
    """Apply a selected logit interpolation to paired neural and context scores.

    Parameters
    ----------
    p_context, p_neural : array-like of shape (n_events,)
        Base classifier probabilities for the same events.
    calibration : pair of LogisticRegression
        Separately fitted context-only and joint calibrators.
    lam : float
        Interpolation weight. Zero returns exactly the context-only probabilities.

    Returns
    -------
    context, joint : ndarray of shape (n_events,)
        Calibrated class-1 probabilities for each event.
    """
    c, joint = calibration
    zc, zn = logits(p_context), logits(p_neural)
    pc = c.predict_proba(zc[:, None])[:, 1]
    if lam == 0:
        # Explicit exact nesting; avoid clipping/logit round trips here.
        return pc, pc.copy()
    offset = c.decision_function(zc[:, None])
    proposed = joint.decision_function(np.column_stack((zc, zn)))
    return pc, expit(offset + lam * (proposed - offset))


def select_lambda(p_context, p_neural, y, calibration, candidates):
    """Select the smallest logit interpolation weight achieving minimum log loss.

    Parameters
    ----------
    p_context, p_neural : array-like of shape (n_selection,)
        Base scores on the separate VAL selection rows.
    y : array-like of shape (n_selection,)
        Binary selection labels.
    calibration : pair of LogisticRegression
        Calibrators already fitted on the calibration split.
    candidates : sequence of float
        Prespecified candidate weights including zero.

    Returns
    -------
    weight : float
        Weight minimizing selection log loss, with ties resolved in ascending order.
    records : list of dict
        Per-candidate selection losses.
    """
    records = []
    for lam in sorted(candidates):
        pc, pj = calibrated_outputs(p_context, p_neural, calibration, lam)
        records.append({"lambda": lam, "log_loss": float(log_loss(y, pj, labels=[0, 1]))})
    # Exact ties go to smaller lambda. No TEST value is an argument.
    winner = min(records, key=lambda x: (x["log_loss"], x["lambda"]))
    assert winner["log_loss"] <= records[0]["log_loss"] + 1e-12
    return winner["lambda"], records


def metrics(y, p):
    """Measure binary classification on one common set of recipients.

    Parameters
    ----------
    y, p : array-like of shape (n_events,)
        Binary labels and class-1 probabilities in the same order.

    Returns
    -------
    dict
        Sample count, AUROC, accuracy at probability > 0.5, and natural-log loss.
        Empty windows have null metrics; single-class support has null AUROC.
    """
    if len(y) == 0:
        return {
            "n": 0,
            "auroc": None,
            "accuracy": None,
            "log_loss": None,
            "estimable_auroc": False,
        }
    two = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "auroc": float(roc_auc_score(y, p)) if two else None,
        "accuracy": float(accuracy_score(y, p > 0.5)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "estimable_auroc": two,
    }
