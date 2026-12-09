"""Regression checks for reusing the exact saved language-control pairing."""

import numpy as np
import pytest

from .fusion_metrics import mismatch_mapping


def test_saved_donors_preserve_order_and_exclusions(tmp_path):
    path = tmp_path / "query_metrics.npz"
    events = np.array(["e1", "e2", "e3", "e4"])
    subjects = np.array(["p1", "p1", "p1", "p2"])
    # Pick the opposite valid three-query cycle from the default solver.
    saved = np.array([1, 2, 0, -1])
    np.savez(path, event_id=events, subject=subjects, donor_rows=saved)
    # The single p2 event has no disjoint donor from the same participant.
    actual, excluded = mismatch_mapping(
        events, subjects, ["run"] * 4, list("abcd"), [0, 2, 4, 0], [1] * 4, saved=path
    )
    np.testing.assert_array_equal(actual, saved)
    assert [(row["subject"], row["rows"]) for row in excluded] == [("p2", 1)]


@pytest.mark.parametrize(
    ("ids", "donors", "message"),
    [
        (["b", "a"], [1, 0], "different queries"),
        (["a", "b"], [0, 1], "pairing"),
        (["a", "b"], [-1, 0], "pairing"),
        (["a", "b"], [-1, -1], "complete matching"),
        (["a", "b"], [2, 0], "outside"),
        (["a", "b"], [1.0, 0.0], "integer"),
    ],
)
def test_saved_donors_reject_incompatible_rows(tmp_path, ids, donors, message):
    path = tmp_path / "query_metrics.npz"
    np.savez(path, event_id=ids, subject=["p", "p"], donor_rows=donors)
    with pytest.raises(ValueError, match=message):
        mismatch_mapping(
            ["a", "b"],
            ["p", "p"],
            ["run", "run"],
            ["one", "two"],
            [0, 2],
            [1, 1],
            saved=path,
        )
