import json

import numpy as np
import pytest

from . import recording_window as inner_speech


@pytest.mark.parametrize(
    "filename,report_key",
    [
        ("participant_trials.json", None),
        ("manifests.json", None),
        ("summary.json", "trial_metadata"),
        ("summary.json", "manifest"),
    ],
)
def test_trial_metadata_protects_saved_participant_selection(
    tmp_path, filename, report_key
):
    metadata = {"trials": [0, 1, 2, 3], "labels": [0, 0, 1, 1], "folds": [0, 0, 0, 0]}
    saved = (
        {"participants": [{"person": "T12", report_key: metadata}]}
        if report_key
        else {"T12": metadata}
    )
    if filename == "participant_trials.json":
        (tmp_path / "manifests.json").write_text(json.dumps({"T15": metadata}))
    if report_key == "trial_metadata":
        saved["participants"][0]["manifest"] = dict(metadata, folds=[0, 0, 0, 0])
    (tmp_path / filename).write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="participant selection or fold split"):
        inner_speech._output_scope(tmp_path, inner_speech._people("T15"), 2, 33)
    assert not (tmp_path / "prepared/selection.json").exists()

    # Verify that the saved assignment is checked even for the same participant.
    with pytest.raises(ValueError, match="participant selection or fold split"):
        inner_speech._output_scope(tmp_path, inner_speech._people("T12"), 2, 33)
    metadata["folds"] = [1, 0, 0, 1]
    (tmp_path / filename).write_text(json.dumps(saved))
    inner_speech._output_scope(tmp_path, inner_speech._people("T12"), 2, 33)
    assert (tmp_path / "prepared/selection.json").is_file()


def test_prepare_and_fit_write_named_trial_metadata(tmp_path, monkeypatch):
    metadata = {"trials": [0, 1, 2, 3], "labels": [0, 0, 1, 1], "folds": [1, 0, 0, 1]}
    matrices = {prefix: np.ones((4, 2)) for prefix in inner_speech.PREFIXES}
    monkeypatch.setattr(inner_speech, "_prepared", lambda *args: (metadata, matrices))
    monkeypatch.setattr(inner_speech, "_predict", lambda x, y, test: (y.copy(), 0))
    inner_speech.prepare(None, tmp_path, participants="T12", fold_count=2)
    assert json.loads((tmp_path / "participant_trials.json").read_text()) == {
        "T12": metadata
    }
    assert not (tmp_path / "manifests.json").exists()
    inner_speech.fit_and_summarize(None, tmp_path, participants="T12", fold_count=2)
    summary = json.loads((tmp_path / "summary.json").read_text())
    report = json.loads((tmp_path / "T12_complete.json").read_text())
    assert summary["participants"] == [report]
    assert report["trial_metadata"] == metadata
