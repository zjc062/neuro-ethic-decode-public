"""Ensure the two Willett runtimes read the same study settings."""

import json
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from .alignment_and_rescoring import load_settings, stage_protocol
from .alignment_and_rescoring.analysis import analyze_factorial, native_stage, prepare_opt
from .alignment_and_rescoring.released_decoder import ReleasedSpeechDecoder


def test_prepare_opt_requests_configured_model_files(tmp_path, monkeypatch):
    download = Mock()
    hub = ModuleType("huggingface_hub")
    monkeypatch.setattr(hub, "snapshot_download", download, raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    model = {"repository": "study/model", "ref": "v1", "files": ["weights.bin"]}
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"opt": model}))

    prepare_opt(tmp_path / "model", config=config)

    download.assert_called_once_with(
        repo_id="study/model",
        revision="v1",
        local_dir=str(tmp_path / "model"),
        allow_patterns=["weights.bin"],
    )


def test_native_worker_and_final_analysis_use_custom_protocol(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = load_settings()
    settings["evaluation"].update(
        checkpoint_session_ids=["s1"],
        session_indices=[0],
        trials_per_session=2,
        matched_trials=2,
    )
    settings["rescoring"]["score_weights"] = {"opt": 1, "original_lm": 0, "acoustic": 0}
    config = tmp_path / "protocol.json"
    config.write_text(json.dumps(settings))
    nbest_paths = []
    for i, reference in enumerate(["sun", "moon"]):
        sample_id = f"s1/test/{i}"
        candidates = [
            {"text": "other", "old_lm_score": 0, "acoustic_score": 4},
            {"text": reference, "old_lm_score": 0, "acoustic_score": 0},
        ]
        nbest = {
            "sample_id": sample_id,
            "reference": reference,
            "reference_decoded": "other",
            "n_logit_frames": 20,
            "candidates": candidates,
        }
        rescored = {
            "sample_id": sample_id,
            "candidate_opt_log_scores": [0, 1],
            "rescored_candidate_index": 1,
            "rescored_decoded": reference,
        }
        for folder, record in [("shared_5gram_nbest", nbest), ("opt_rescored", rescored)]:
            path = tmp_path / folder / "s1" / f"{i:05d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))
            if folder == "shared_5gram_nbest":
                nbest_paths.append(str(path.relative_to(tmp_path)))
    sessions = [
        {"session": "s1", "session_index": 0, "n_trials": 2, "nbest_paths": nbest_paths}
    ]
    (tmp_path / "shared_nbest_progress.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "sessions_complete": sessions,
                "protocol": stage_protocol(settings, "nbest"),
            }
        )
    )

    (tmp_path / "opt_rescore_progress.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "trials_complete": 2,
                "sessions": ["s1"],
                "protocol": stage_protocol(settings, "rescore"),
            }
        )
    )

    native_stage(
        "analysis",
        sys.executable,
        "data",
        output_dir=".",
        opt_dir="model",
        config=config.name,
    )
    report = analyze_factorial(output_dir=tmp_path, config=config)

    assert report["overall"]["reference_words"] == 2
    assert report["overall"]["word_errors"] == {
        "aligned_5gram": 2,
        "aligned_5gram_opt": 0,
        "donor_5gram": 2,
        "donor_5gram_opt": 2,
    }

    settings["evaluation"]["checkpoint_session_ids"] = ["different_session"]
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError):
        analyze_factorial(output_dir=tmp_path, config=config)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("evaluation", "session_indices"), [1]),
        (("word_decoder", "search", "beam"), 30),
        (("word_decoder", "fivegram", "acoustic_scale"), 0.9),
        (("word_decoder", "fivegram", "directory"), "different_graph"),
    ],
)
def test_cached_nbest_requires_matching_recipe(tmp_path, path, value):
    settings = load_settings()
    settings["evaluation"].update(
        checkpoint_session_ids=["s1", "s2"],
        session_indices=[0],
        trials_per_session=1,
        matched_trials=1,
    )
    sessions = [
        {
            "session": "s1",
            "session_index": 0,
            "n_trials": 1,
            "nbest_paths": ["s1/00000.json"],
        }
    ]
    progress = {
        "status": "complete",
        "sessions_complete": sessions,
        "protocol": stage_protocol(settings, "nbest"),
    }
    (tmp_path / "shared_nbest_progress.json").write_text(json.dumps(progress))
    assert ReleasedSpeechDecoder(tmp_path, settings)._nbest_sessions() == sessions

    section = settings
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    with pytest.raises(ValueError):
        ReleasedSpeechDecoder(tmp_path, settings)._nbest_sessions()


def test_legacy_nbest_progress_accepts_only_published_recipe(tmp_path):
    settings = load_settings()
    evaluation = settings["evaluation"]
    trials = evaluation["trials_per_session"]
    sessions = []
    for index in evaluation["session_indices"]:
        session = evaluation["checkpoint_session_ids"][index]
        sessions.append(
            {
                "session": session,
                "n_trials": trials,
                "nbest_paths": [
                    f"shared_5gram_nbest/{session}/{i:05d}.json" for i in range(trials)
                ],
            }
        )
    progress = {"status": "complete", "sessions_complete": sessions}
    (tmp_path / "shared_nbest_progress.json").write_text(json.dumps(progress))
    assert ReleasedSpeechDecoder(tmp_path, settings)._nbest_sessions() == sessions

    settings["word_decoder"]["search"]["beam"] += 1
    with pytest.raises(ValueError):
        ReleasedSpeechDecoder(tmp_path, settings)._nbest_sessions()
