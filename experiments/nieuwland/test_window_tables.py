import numpy as np
import pytest

from .history_calibration_and_transfer import _inputs


@pytest.mark.parametrize("split", ["val", "london"])
@pytest.mark.parametrize("old_config", [False, True])
@pytest.mark.parametrize("old_file", [False, True])
def test_saved_scores_follow_the_event_table_order(tmp_path, split, old_config, old_file):
    if split == "london":
        key, filename, old_filename = "word_events", "word_events.csv", "manifest.csv"
        content = "event_id,subject,split\ne2,p2,test\ne1,p1,test\n"
        targets = {}
    else:
        key, filename, old_filename = "windows", "val_windows.csv", "val_manifest.csv"
        content = "event_id,subject,text,split\ne2,p2,cat,val\ne1,p1,dog,val\n"
        targets = {"truth": [0, 1]}
    table = tmp_path / (old_filename if old_file else filename)
    table.write_text(content)
    scores_path = tmp_path / "neural_scores.npz"
    scores = np.eye(2)
    np.savez(
        scores_path,
        event_id=["e2", "e1"],
        subject=["p2", "p1"],
        candidate_texts=["cat", "dog"],
        scores=scores,
        **targets,
    )
    configured_table = (
        {"manifest": tmp_path / old_filename}
        if old_config
        else {key: tmp_path / filename}
    )
    config = {"splits": {split: {**configured_table, "neural": scores_path}}}
    rows, actual_scores, people, words, truth = _inputs(config, split)
    assert [row["event_id"] for row in rows] == ["e2", "e1"]
    np.testing.assert_array_equal(actual_scores, scores)
    assert people.tolist() == ["p2", "p1"]
    assert words == ["cat", "dog"]
    if split == "london":
        assert truth is None
    else:
        assert truth.tolist() == [0, 1]
