import json

import pytest

from . import movie_language, recordings


def test_movie_summary_uses_configured_participants_folds_and_tasks(tmp_path):
    settings = recordings.read_settings()
    settings["files"] = [row for row in settings["files"] if row["subject"] == 3]
    settings["analysis"]["tasks"] = {"speech": "Speech"}
    config_path = tmp_path / "movie.json"
    config_path.write_text(json.dumps(settings))
    folds = tmp_path / "folds"
    folds.mkdir()
    score = {"test": {"auroc": 0.75, "accuracy": 0.8, "cross_entropy": 0.4}}
    for row in settings["files"]:
        report = {
            "subject": row["subject"],
            "test_trial": row["trial"],
            "task": "speech",
            "arms": {"A_native": score, "B_window": score},
        }
        (folds / f"trial_{row['trial']}.json").write_text(json.dumps(report))

    movie_language.aggregate(tmp_path, recordings=config_path)

    summary = json.loads((tmp_path / "cohort_summary.json").read_text())
    assert summary["complete"]
    assert summary["expected_fold_tasks"] == summary["completed_fold_tasks"] == 2
    assert [r["subject"] for r in summary["participant_metrics"]] == [3]
    assert set(summary["equal_participant_means"]) == {"speech"}


def test_movie_fit_rejects_incompatible_settings_before_reusing_folds(
    tmp_path, monkeypatch
):
    settings = recordings.read_settings()
    settings["analysis"]["tasks"] = {"speech": "Speech"}
    config_path = tmp_path / "movie.json"
    config_path.write_text(json.dumps(settings))
    output = tmp_path / "fits"
    monkeypatch.setattr(movie_language, "_fit_fold", lambda *args: None)
    movie_language.fit(3, tmp_path, tmp_path / "cache", output, recordings=config_path)

    settings["analysis"]["random_seed"] += 1
    config_path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="settings differ"):
        movie_language.fit(
            3, tmp_path, tmp_path / "cache", output, recordings=config_path
        )
