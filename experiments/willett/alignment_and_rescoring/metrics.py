"""Word edits and matched alignment × OPT contrasts for the Willett speech case study."""

from collections import Counter


def align(reference, hypothesis):
    """Align hypothesis words to the reference with minimum edit distance.

    Parameters
    ----------
    reference, hypothesis : sequence of str
        Ordered reference and hypothesis tokens for one utterance.

    Returns
    -------
    dict
        Edit distance, an ambiguity flag, one operation per reference word, and
        insertions grouped by reference gap. Ties prefer diagonal, deletion, then
        insertion.
    """
    m, n = len(reference), len(hypothesis)
    costs = [[0] * (n + 1) for _ in range(m + 1)]
    ways = [[0] * (n + 1) for _ in range(m + 1)]
    ways[0][0] = 1
    for i in range(1, m + 1):
        costs[i][0], ways[i][0] = i, 1
    for j in range(1, n + 1):
        costs[0][j], ways[0][j] = j, 1
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            options = [
                (
                    costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                    ways[i - 1][j - 1],
                ),
                (costs[i - 1][j] + 1, ways[i - 1][j]),
                (costs[i][j - 1] + 1, ways[i][j - 1]),
            ]
            costs[i][j] = min(v for v, _ in options)
            ways[i][j] = min(2, sum(w for v, w in options if v == costs[i][j]))
    by_reference = [None] * m
    inserted = [[] for _ in range(m + 1)]
    i, j = m, n
    while i or j:
        if (
            i
            and j
            and costs[i][j]
            == costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1])
        ):
            by_reference[i - 1] = {
                "op": "M" if reference[i - 1] == hypothesis[j - 1] else "S",
                "hypothesis": hypothesis[j - 1],
            }
            i, j = i - 1, j - 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            by_reference[i - 1] = {"op": "D", "hypothesis": None}
            i -= 1
        else:
            inserted[i].append(hypothesis[j - 1])
            j -= 1
    inserted = [list(reversed(words)) for words in inserted]
    return {
        "errors": costs[m][n],
        "ambiguous_optimal_alignment": ways[m][n] > 1,
        "by_reference": by_reference,
        "insertions_by_reference_gap": inserted,
    }


def paired(reference, before, after):
    """Track reference-word repairs and new errors between two decoding arms.

    Parameters
    ----------
    reference, before, after : str
        Reference transcript and the two hypotheses for the same recipient trial.
        Tokenization splits on literal spaces.

    Returns
    -------
    dict
        Before and after alignments, per-word transition counts and insertions added
        or removed in each reference gap.
    """
    ref = reference.split(" ") if reference else []
    pre = before.split(" ") if before else []
    post = after.split(" ") if after else []
    a, b = align(ref, pre), align(ref, post)
    transitions = Counter(
        x["op"] + "_to_" + y["op"] for x, y in zip(a["by_reference"], b["by_reference"])
    )
    added_insertions, removed_insertions = 0, 0
    for pre_gap, post_gap in zip(
        a["insertions_by_reference_gap"], b["insertions_by_reference_gap"]
    ):
        # Exact token LCS within the same reference gap; changed insertions count as both removed and added.
        table = [[0] * (len(post_gap) + 1) for _ in range(len(pre_gap) + 1)]
        for i, token in enumerate(pre_gap, 1):
            for j, new_token in enumerate(post_gap, 1):
                table[i][j] = (
                    table[i - 1][j - 1] + 1
                    if token == new_token
                    else max(table[i - 1][j], table[i][j - 1])
                )
        retained = table[-1][-1]
        added_insertions += len(post_gap) - retained
        removed_insertions += len(pre_gap) - retained
    return {
        "reference_words": len(ref),
        "before_errors": a["errors"],
        "after_errors": b["errors"],
        "before_insertions": sum(map(len, a["insertions_by_reference_gap"])),
        "after_insertions": sum(map(len, b["insertions_by_reference_gap"])),
        "originally_correct_words": sum(x["op"] == "M" for x in a["by_reference"]),
        "wrong_to_right_words": transitions["S_to_M"] + transitions["D_to_M"],
        "right_to_wrong_words": transitions["M_to_S"] + transitions["M_to_D"],
        "added_insertion_errors": added_insertions,
        "removed_insertion_errors": removed_insertions,
        "transitions": dict(transitions),
        "ambiguous_optimal_alignment": a["ambiguous_optimal_alignment"]
        or b["ambiguous_optimal_alignment"],
        "before_alignment": a,
        "after_alignment": b,
    }


def summarize(rows):
    """Pool paired word-edit counts across a common set of utterances.

    Parameters
    ----------
    rows : sequence of dict
        Records produced by paired() on one participant or session.

    Returns
    -------
    dict
        Word errors and changes divided by the pooled reference-word count, with
        separate repaired, damaged and insertion counts.
    """
    keys = [
        "reference_words",
        "before_errors",
        "after_errors",
        "before_insertions",
        "after_insertions",
        "originally_correct_words",
        "wrong_to_right_words",
        "right_to_wrong_words",
        "added_insertion_errors",
        "removed_insertion_errors",
    ]
    total = {key: sum(row[key] for row in rows) for key in keys}
    denominator = total["reference_words"]
    total.update(
        {
            "n_utterances": len(rows),
            "n_participants": int(bool(rows)),
            "before_wer": total["before_errors"] / denominator if denominator else None,
            "after_wer": total["after_errors"] / denominator if denominator else None,
            "delta_wer_after_minus_before": (
                total["after_errors"] - total["before_errors"]
            )
            / denominator
            if denominator
            else None,
            "new_reference_word_errors_per_reference_word": total["right_to_wrong_words"]
            / denominator
            if denominator
            else None,
            "induced_errors_including_new_insertions_per_reference_word": (
                total["right_to_wrong_words"] + total["added_insertion_errors"]
            )
            / denominator
            if denominator
            else None,
            "new_reference_word_errors_per_originally_correct_word": total[
                "right_to_wrong_words"
            ]
            / total["originally_correct_words"]
            if total["originally_correct_words"]
            else None,
            "ambiguous_alignment_utterances": sum(
                r["ambiguous_optimal_alignment"] for r in rows
            ),
            "insertion_accounting": "Insertions counted separately per arm; not assigned as an error in a reference word",
            "uncertainty": "One-participant case study; no trial-resampling population confidence interval",
        }
    )
    if denominator:
        terms = {
            "Reference words repaired": -total["wrong_to_right_words"] / denominator,
            "Reference words damaged": total["right_to_wrong_words"] / denominator,
            "Insertions removed": -total["removed_insertion_errors"] / denominator,
            "Insertions added": total["added_insertion_errors"] / denominator,
        }
        if abs(sum(terms.values()) - total["delta_wer_after_minus_before"]) > 1e-12:
            raise RuntimeError(
                "Paired edit-error decomposition does not reconcile with WER difference"
            )
        total["additive_wer_delta_terms"] = terms
    return total


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aggregate(rows):
    """Estimate the matched alignment-by-rescoring interaction.

    Parameters
    ----------
    rows : sequence of dict
        Each recipient supplies aligned and donor edit counts against its own
        reference, before and after OPT rescoring.

    Returns
    -------
    dict
        Four word-error rates, paired contrasts, their difference-in-differences and
        transition counts.
    """
    a, d = summarize([r["aligned"] for r in rows]), summarize([r["donor"] for r in rows])
    require(
        a["reference_words"] == d["reference_words"], "Different factorial denominators"
    )
    n = a["reference_words"]
    require(n > 0, "Empty factorial group")
    cells = {
        "aligned_5gram": a["before_wer"],
        "aligned_5gram_opt": a["after_wer"],
        "donor_5gram": d["before_wer"],
        "donor_5gram_opt": d["after_wer"],
    }
    counts = {
        "aligned_5gram": a["before_errors"],
        "aligned_5gram_opt": a["after_errors"],
        "donor_5gram": d["before_errors"],
        "donor_5gram_opt": d["after_errors"],
    }
    contrast_errors = {
        "alignment_benefit_5gram": d["before_errors"] - a["before_errors"],
        "alignment_benefit_5gram_opt": d["after_errors"] - a["after_errors"],
        "opt_benefit_aligned": a["before_errors"] - a["after_errors"],
        "opt_benefit_donor": d["before_errors"] - d["after_errors"],
    }
    contrast_errors["interaction_alignment_benefit_opt_minus_baseline"] = (
        contrast_errors["alignment_benefit_5gram_opt"]
        - contrast_errors["alignment_benefit_5gram"]
    )
    require(
        contrast_errors["interaction_alignment_benefit_opt_minus_baseline"]
        == contrast_errors["opt_benefit_aligned"] - contrast_errors["opt_benefit_donor"],
        "Interaction definitions disagree",
    )
    return {
        "n_trials": len(rows),
        "reference_words": n,
        "word_errors": counts,
        "wer": cells,
        "contrast_error_counts": contrast_errors,
        "contrasts_wer_fraction": {k: v / n for k, v in contrast_errors.items()},
        "opt_error_transitions": {"aligned": a, "donor": d},
    }


def session_estimates(rows, sessions):
    """Calculate the matched decoding comparison separately within each session.

    Parameters
    ----------
    rows : sequence of dict
        Factorial records with session IDs, aligned edits and donor edits.
    sessions : sequence of str
        Sessions to summarize, in presentation order.

    Returns
    -------
    list of dict
        One aggregate result per session.
    """
    return [
        {"session": session, **aggregate([r for r in rows if r["session"] == session])}
        for session in sessions
    ]
