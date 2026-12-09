import json
import shutil
from pathlib import Path

import pytest
from filelock import FileLock, Timeout

from . import trial_averaging as repetition


def test_empty_inputs_leave_new_output_absent(tmp_path):
    output = tmp_path / "results"
    with pytest.raises(FileNotFoundError):
        repetition.run(tmp_path, tmp_path, tmp_path, output)
    assert not output.exists()


def test_first_publication_is_regular_and_replacement_can_retry(tmp_path, monkeypatch):
    output = tmp_path / "results"

    def unsupported(*args, **kwargs):
        raise PermissionError("symlink privilege unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "symlink_to", unsupported)
        with repetition._output_destination(output) as stage:
            (stage / "summary.json").write_text("first")
            (stage / "sub-01").mkdir()
            (stage / "sub-01/test.json").write_text("first")
            assert not output.exists()
            with pytest.raises(Timeout), repetition._output_destination(output):
                pytest.fail("the first publication needs the sibling lock")
        assert not any(p.is_symlink() for p in output.rglob("*"))
        with pytest.raises(OSError, match="fresh output directory"):
            with repetition._output_destination(output):
                pytest.fail("replacement needs symlink support")
        assert (output / "summary.json").read_text() == "first"

    with repetition._output_destination(output) as stage:
        (stage / "summary.json").write_text("replacement")
        (stage / "sub-01").mkdir()
        (stage / "sub-01/test.json").write_text("replacement")
    assert (output / "summary.json").read_text() == "replacement"
    assert (output / "sub-01/test.json").read_text() == "replacement"
    copy = tmp_path / "dereferenced-copy"
    shutil.copytree(output, copy)
    with pytest.raises(ValueError, match="fresh output directory"):
        with repetition._output_destination(copy):
            pytest.fail("dereferenced storage cannot be replaced in place")
    assert (copy / "summary.json").read_text() == "replacement"


def test_failed_cohort_preserves_previous_then_retry_publishes(tmp_path, monkeypatch):
    output = tmp_path / "results"
    participant = output / "sub-01"
    participant.mkdir(parents=True)
    summary = output / "summary.json"
    cutoff = output / "frozen_before_test.json"
    scores = participant / "test_R2_scores"
    notes = participant / "notes.txt"
    for path in (summary, cutoff, scores, notes):
        path.write_bytes(b"prior")

    monkeypatch.setattr(
        repetition.Participant, "queries", lambda self: {"calibration": [], "test": []}
    )
    attempt = {"fail": True, "version": "second"}

    def score(person, split, queries, device, destination, thresholds=None):
        (destination / f"{split}_R2_scores").write_text(attempt["version"])
        if attempt["fail"] and split == "test" and person.subject == 5:
            raise ValueError("invalid test data")
        return [{"repeats": 2, "variant": "aligned", "threshold": 3}]

    monkeypatch.setattr(repetition.Participant, "score", score)
    monkeypatch.setattr(
        repetition, "summarize", lambda rows, config: {"version": attempt["version"]}
    )
    args = (tmp_path, tmp_path, tmp_path, output)
    with pytest.raises(ValueError, match="invalid test data"):
        repetition.run(*args)
    assert all(path.read_bytes() == b"prior" for path in (summary, cutoff, scores, notes))

    attempt["fail"] = False
    assert repetition.run(*args) == {"version": "second"}
    assert json.loads(summary.read_text()) == {"version": "second"}
    assert scores.read_text() == "second"
    assert len(json.loads(cutoff.read_text())["thresholds"]) == 10

    attempt.update(fail=True, version="third")
    with pytest.raises(ValueError, match="invalid test data"):
        repetition.run(*args)
    with FileLock(str(output / ".writer.lock")), pytest.raises(Timeout):
        repetition.run(*args)
    assert json.loads(summary.read_text()) == {"version": "second"}
    assert scores.read_text() == "second"
    assert notes.read_bytes() == b"prior"
    assert not participant.is_symlink()


def test_interrupted_legacy_publication_can_retry(tmp_path, monkeypatch):
    paths = [Path("summary.json"), Path("sub-01/test.json")]
    (tmp_path / "sub-01").mkdir()
    for path in paths:
        (tmp_path / path).write_text("old")

    replace = Path.replace

    def interrupt_switch(source, target):
        if target.name == "current":
            raise OSError("pointer switch failed")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_switch)
        with pytest.raises(OSError, match="pointer switch failed"):
            with repetition._staged_outputs(tmp_path) as stage:
                (stage / "sub-01").mkdir()
                for path in paths:
                    (stage / path).write_text("new")
                (stage / "new-file.json").write_text("new")
    assert all((tmp_path / path).read_text() == "old" for path in paths)
    assert not (tmp_path / "new-file.json").is_symlink()
    with repetition._staged_outputs(tmp_path) as stage:
        (stage / "sub-01").mkdir()
        for path in paths:
            (stage / path).write_text("new")
    assert all((tmp_path / path).read_text() == "new" for path in paths)


def test_existing_hidden_directory_is_preserved(tmp_path):
    personal = tmp_path / ".repetition-outputs" / "b" / "notes.txt"
    personal.parent.mkdir(parents=True)
    personal.write_text("keep")
    with pytest.raises(FileExistsError, match="already in use"):
        with repetition._staged_outputs(tmp_path):
            pytest.fail("an existing unmanaged directory must not be used")
    assert personal.read_text() == "keep"


@pytest.mark.parametrize("where", ["public", "backing", "inactive", "store"])
def test_symlinked_directories_cannot_redirect_publication(tmp_path, where):
    output = tmp_path / "output"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    note = outside / "test.json"
    note.write_text("untouched")
    store = output / ".repetition-outputs"
    if where == "store":
        store.symlink_to(outside, target_is_directory=True)
    else:
        with repetition._staged_outputs(output) as stage:
            (stage / "summary.json").write_text("old")
        path = {
            "public": output / "sub-01",
            "backing": store / "current/sub-01",
            "inactive": store / "a",
        }[where]
        path.symlink_to(outside, target_is_directory=True)
    with pytest.raises((ValueError, FileExistsError)):
        with repetition._staged_outputs(output) as stage:
            (stage / "summary.json").write_text("new")
            (stage / "sub-01").mkdir()
            (stage / "sub-01/test.json").write_text("new")
    assert note.read_text() == "untouched"
    if where != "store":
        assert (output / "summary.json").read_text() == "old"
        assert path.is_symlink()
