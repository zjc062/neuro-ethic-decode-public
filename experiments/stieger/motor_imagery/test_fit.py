import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from . import data as motor_data
from . import fit as motor_fit


def test_existing_evaluation_protects_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"first fit")
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "summary.json").write_text("{}")
    prepare = Mock()
    monkeypatch.setattr(motor_fit, "_prepare_model", prepare)

    for stage in (motor_fit.fit, motor_fit.evaluate):
        with pytest.raises(FileExistsError, match="Evaluation already exists"):
            stage("study", "cache", tmp_path)

    prepare.assert_not_called()
    assert checkpoint.read_bytes() == b"first fit"
    assert (evaluation / "summary.json").read_text() == "{}"


def test_resume_from_checkpoint_and_retry_failed_evaluation(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.ckpt"
    checkpoint.write_bytes(b"first fit")
    with pytest.raises(FileExistsError, match="Run the test stage"):
        motor_fit.fit("study", "cache", tmp_path)

    score = Mock(side_effect=[ValueError("test interrupted"), {"score": 1}])
    monkeypatch.setattr(motor_fit, "_evaluate_checkpoint", score)
    with pytest.raises(ValueError, match="test interrupted"):
        motor_fit.evaluate("study", "cache", tmp_path)
    assert motor_fit.evaluate("study", "cache", tmp_path) == {"score": 1}
    score.assert_called_with(
        "study", "cache", 4, tmp_path, checkpoint, motor_fit.DEFAULT_CONFIG
    )


def test_external_checkpoint_uses_separate_directory(tmp_path, monkeypatch):
    external = tmp_path / "external.ckpt"
    external.write_bytes(b"external")
    run = tmp_path / "training"
    run.mkdir()
    (run / "best.ckpt").write_bytes(b"local fit")
    score = Mock(return_value={"score": 1})
    monkeypatch.setattr(motor_fit, "_evaluate_checkpoint", score)

    with pytest.raises(ValueError, match="different best.ckpt"):
        motor_fit.evaluate("study", "cache", run, checkpoint=external)
    score.assert_not_called()
    fresh = tmp_path / "external-evaluation"
    assert motor_fit.evaluate("study", "cache", fresh, checkpoint=external) == {
        "score": 1
    }
    score.assert_called_once_with(
        "study", "cache", 4, fresh, external, motor_fit.DEFAULT_CONFIG
    )


def test_running_fit_excludes_another_writer(tmp_path, monkeypatch):
    entered, finish = Event(), Event()

    def hold_fit(study, cache, threads, destination, config):
        entered.set()
        assert finish.wait(timeout=10)
        destination.write_bytes(b"completed fit")
        return str(destination)

    monkeypatch.setattr(motor_fit, "_fit_checkpoint", hold_fit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(motor_fit.fit, "study", "cache", tmp_path)
        try:
            assert entered.wait(timeout=10)
            for competing_stage in (motor_fit.fit, motor_fit.evaluate):
                with pytest.raises(RuntimeError, match="already writing"):
                    competing_stage("study", "cache", tmp_path)
            for name in ("trial_tables", "manifests"):
                with pytest.raises(RuntimeError, match="already writing"):
                    motor_data.prepare("study", "cache", tmp_path / name)
        finally:
            finish.set()
        assert Path(active.result()).read_bytes() == b"completed fit"


@pytest.fixture
def synthetic_loaders(monkeypatch):
    splits = ("train", "val", "test")
    loaders = {split: SimpleNamespace(dataset=split) for split in splits}
    monkeypatch.setattr(motor_data, "load_data", lambda *args: (None, loaders))
    monkeypatch.setattr(
        motor_data,
        "trial_rows",
        lambda dataset, split: [{"event_id": dataset, "split": split}],
    )
    return loaders


@pytest.mark.parametrize("directory_name", ["trial_tables", "custom"])
@pytest.mark.parametrize("precreate", [False, True])
def test_setup_replay_preserves_trial_tables(
    tmp_path, synthetic_loaders, directory_name, precreate
):
    output = tmp_path / directory_name
    if precreate:
        output.mkdir()
    if directory_name == "custom":
        (tmp_path / "best.ckpt").write_bytes(b"unrelated run")
    expected = {"train": 1, "val": 1, "test": 1}
    assert motor_data.prepare("study", "cache", output) == expected
    files = sorted(output.glob("*_trials.csv"))
    assert len(files) == 3
    original_times = {path: path.stat().st_mtime_ns for path in files}
    for path in files:
        split = path.name.partition("_")[0]
        assert path.read_text().splitlines() == ["event_id,split", f"{split},{split}"]
    note = output / "notes.txt"
    note.write_text("keep")
    assert motor_data.prepare("study", "cache", output) == expected
    assert {path: path.stat().st_mtime_ns for path in files} == original_times
    assert note.read_text() == "keep"


def test_partial_setup_recovery_preserves_previous_splits(tmp_path, synthetic_loaders):
    output = tmp_path / "trial_tables"
    motor_data.prepare("study", "cache", output)
    train = output / "train_trials.csv"
    train.unlink()
    val = output / "val_trials.csv"
    original_val = val.read_bytes()
    loaders = synthetic_loaders
    test = loaders.pop("test")
    with pytest.raises(KeyError):
        motor_data.prepare("study", "cache", output)
    assert not train.exists()
    assert val.read_bytes() == original_val
    loaders["test"] = test
    val.write_bytes(b"a different source")
    with pytest.raises(FileExistsError, match="Existing trial table differs"):
        motor_data.prepare("study", "cache", output)
    assert not train.exists()
    assert val.read_bytes() == b"a different source"
    val.write_bytes(original_val)
    assert motor_data.prepare("study", "cache", output)["train"] == 1
    assert train.read_text().splitlines() == ["event_id,split", "train,train"]


@pytest.mark.parametrize(
    "checkpoint,evaluation", [(True, False), (False, True), (True, True)]
)
def test_setup_stops_before_loading_saved_runs(
    tmp_path, monkeypatch, checkpoint, evaluation
):
    tables = tmp_path / "trial_tables"
    tables.mkdir()
    train = tables / "train_trials.csv"
    train.write_bytes(b"original")
    if checkpoint:
        (tmp_path / "best.ckpt").write_bytes(b"checkpoint")
    if evaluation:
        (tmp_path / "evaluation").mkdir()
    load = Mock()
    monkeypatch.setattr(motor_data, "load_data", load)
    with pytest.raises(FileExistsError, match="already exists"):
        motor_data.prepare("study", "cache", tables)
    load.assert_not_called()
    assert train.read_bytes() == b"original"


def test_setup_resumes_legacy_trial_tables(tmp_path, synthetic_loaders):
    legacy = tmp_path / "manifests"
    legacy.mkdir()
    val = legacy / "val_manifest.csv"
    val.write_bytes(b"event_id,split\r\nval,val\r\n")
    time_written = val.stat().st_mtime_ns
    motor_data.prepare("study", "cache", tmp_path / "trial_tables")
    assert val.stat().st_mtime_ns == time_written
    assert {path.name for path in legacy.iterdir()} == {
        "train_manifest.csv",
        "val_manifest.csv",
        "test_manifest.csv",
    }
    assert not (tmp_path / "trial_tables").exists()


def test_custom_recipe_and_cohort_are_used_before_training(tmp_path, monkeypatch):
    settings = motor_data.read_settings()
    settings["neuralbench_recipe"]["seed"] = 34
    settings["reference_cohort"].update(participants=3, recordings=3)
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps(settings))
    events = pd.DataFrame(
        [
            dict(type="Stimulus", subject=split, timeline=split, split=split, code=code)
            for split in ("train", "val", "test")
            for code in (1, 2, 3, 4)
        ]
    )
    experiment = Mock()
    experiment.data.study.run.return_value = events
    experiment.data.trigger_event_type = "Stimulus"
    build = Mock(return_value=experiment)
    monkeypatch.setattr(motor_data, "build_experiment", build)
    motor_data.load_data("study", "cache", config=config)
    build.assert_called_once_with(
        "study", "cache", 1, recipe=settings["neuralbench_recipe"]
    )
    experiment.data.prepare.assert_called_once_with(events=events)

    settings["reference_cohort"]["recordings"] = 4
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="3 participants and 4 timelines"):
        motor_data.load_data("study", "cache", config=config)
