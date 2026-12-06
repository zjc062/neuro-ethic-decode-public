"""Regression checks for shared typing caches and saved fit provenance."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from . import typing_compare, typing_data, typing_fit


def test_epoch_cache_publication_and_reuse(tmp_path, monkeypatch):
    from neuralfetch.studies import levy2026noninvasive

    sources = pd.DataFrame([{"raw": "recording.vhdr"}])
    study = SimpleNamespace(_get_all_files=lambda: sources)
    monkeypatch.setattr(levy2026noninvasive, "Levy2026NoninvasiveEeg", lambda **kw: study)

    def prepare_record(rec, index, seed, fractions, jitter, folder):
        path = "epochs/one.npz"
        np.savez(folder / path, codes=[97, 98, 98], splits=[0, 0, 2])
        return {
            "recording": rec.raw,
            "epoch_path": path,
            "subject": "s1",
            "channels": ["C3"],
            "groups_by_split": {str(k): [f"sentence-{k}"] for k in (0, 1, 2)},
        }

    monkeypatch.setattr(typing_data, "_prepare_record", prepare_record)
    output = tmp_path / "cache"
    args = (tmp_path / "study", output)
    data = typing_data.prepare_epochs(*args)
    current = output / "epoch_index.json"
    previous = output / "epoch_manifest.json"
    assert json.loads(current.read_text()) == data
    assert not previous.exists()
    current.rename(previous)
    assert typing_data.prepare_epochs(*args) == data
    assert not current.exists()
    assert (
        typing_compare._training_majority(
            {"global_training_frequency_baseline": {}}, np.array([97, 98]), current
        )
        == 97
    )


def test_fit_reuses_saved_result_with_former_input_name(tmp_path):
    current = tmp_path / "epoch_index.json"
    current.write_text(json.dumps({"recordings": []}))
    previous = tmp_path / "epoch_manifest.json"
    saved = tmp_path / "eegnet_results.json"
    config = {
        "epoch_start_s": -0.2,
        "epoch_end_s": 0.8,
        "epoch_hz": 100,
        "max_records": 0,
        "epoch_manifest": str(previous),
        "variant": "unweighted",
        "seed": 264,
        "gpu_epochs": 15,
        "gpu_batch_size": 256,
        "gpu_learning_rate": 0.001,
        "threads": 4,
        "device": "cpu",
        "validation_selection": "accuracy",
        "loss": "unweighted_cross_entropy",
    }
    saved.write_text(json.dumps({"config": config}))
    (tmp_path / "test_key_logits.npz").touch()
    (tmp_path / "eegnet_best.pt").touch()
    assert typing_fit.fit_epochs(current, tmp_path, "unweighted") == str(saved)
    assert typing_fit.fit_epochs(
        manifest=previous, output_dir=tmp_path, variant="unweighted"
    ) == str(saved)
    config["epoch_manifest"] = str(tmp_path / "other.json")
    saved.write_text(json.dumps({"config": config}))
    with pytest.raises(ValueError, match="different settings"):
        typing_fit.fit_epochs(current, tmp_path, "unweighted")


def test_compare_fit_reports_uses_recorded_epoch_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {
        "split_fractions": [0.6, 0.2, 0.2],
        "seed": 264,
        "max_records": 0,
        "epoch_start_s": -0.2,
        "epoch_end_s": 0.8,
        "epoch_hz": 100,
    }
    scores = dict.fromkeys(typing_compare.METRICS, 0.5)
    fit = {
        "model": "EEGNet",
        "classes": [97, 98],
        "eeg_channels": ["C3"],
        "training_n": 8,
        "validation_n": 2,
        "test_n": 2,
        "test_key_conditions": {"0.0": {"n": 2, **scores}},
    }
    reference = tmp_path / "reference.json"
    candidate = tmp_path / "candidate.json"
    output = tmp_path / "comparison.tsv"
    reference.write_text(
        json.dumps(
            {
                **fit,
                "variant": "class_balanced",
                "config": {**config, "epoch_manifest": "cache/epoch_manifest.json"},
            }
        )
    )
    report = {
        **fit,
        "variant": "unweighted",
        "config": {**config, "epoch_index": "cache/epoch_index.json"},
    }
    candidate.write_text(json.dumps(report))
    assert typing_compare.compare_fits(reference, candidate, output) == output
    report["config"]["epoch_index"] = "other/epoch_index.json"
    candidate.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different input records"):
        typing_compare.compare_fits(reference, candidate, output)
