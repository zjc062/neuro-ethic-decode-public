import numpy as np
import pytest

from .candidate_lists import candidate_tie_order, decisions, menu, threshold


def test_tie_order_ranks_available_words_and_breaks_equal_scores(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("cat\nmouse\ndog\n")
    order = candidate_tie_order({"candidate_tie_order": path})
    counts = {"dog": 5, "mouse": 2, "cat": 2}
    candidates = menu(["dog", "mouse", "cat"], counts, 2, order)
    assert candidates == ["cat", "dog"]
    result = decisions(np.array([[0.8, 0.8]]), candidates, ["cat"], 0.5, order)
    assert result["correct_accepted"].tolist() == [True]
    with pytest.raises(ValueError, match="Missing words"):
        menu(["cat", "unlisted"], counts, 1, order)


def test_calibration_uses_configured_quantile():
    values = [0.1, 0.2, 0.8, 0.9]
    absent = [False] * 4
    people = ["p1", "p2", "p1", "p2"]
    assert threshold(values, absent, people)["value"] == 0.9
    assert threshold(values, absent, people, 0.5)["value"] == 0.2
