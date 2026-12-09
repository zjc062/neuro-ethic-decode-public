"""Check reuse of ZuCo inputs generated before their settings were recorded."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from . import eye_and_eeg, eye_and_eeg_alignment


def test_archived_recording_table_keeps_original_screening(tmp_path, monkeypatch):
    active = eye_and_eeg_alignment.protocol_settings()
    archived = eye_and_eeg_alignment.protocol_settings("archived_eye_and_eeg.json")
    stricter = dict(active["screening"], max_clock_error_ms=1)
    monkeypatch.setattr(
        eye_and_eeg_alignment,
        "protocol_settings",
        lambda filename=None: archived if filename else {**active, "screening": stricter},
    )
    table = tmp_path / "recordings.json"
    table.write_text(json.dumps([{"eeg_file": "eeg.mat", "eye_file": "eye.mat"}]))
    rows = eye_and_eeg_alignment.recording_rows(tmp_path, table, 1, archived["screening"])
    assert rows[0]["eeg_file"] == tmp_path / "eeg.mat"
    with pytest.raises(ValueError, match="screening differs"):
        eye_and_eeg_alignment.recording_rows(tmp_path, table, 1, stricter)


@pytest.mark.parametrize("changed", [{"hidden_layer": 7}, {"max_tokens": 64}])
def test_archived_target_cache_requires_original_model_settings(
    tmp_path, monkeypatch, changed
):
    texts = ["The first sentence.", "The second sentence."]
    embeddings = np.arange(6).reshape(2, 3)
    np.savez(
        tmp_path / "gpt2_targets.npz",
        texts=texts,
        embeddings=embeddings,
        checkpoint="model",
    )
    protocol = eye_and_eeg_alignment.protocol_settings("archived_eye_and_eeg.json")[
        "target_embeddings"
    ]
    tokenizer = Mock()
    tokenizer.from_pretrained.side_effect = FileNotFoundError(
        "Fixture has no local model"
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=tokenizer, AutoModel=None),
    )
    np.testing.assert_array_equal(
        eye_and_eeg.embed_targets(texts, tmp_path, "model", protocol), embeddings
    )
    with pytest.raises(FileNotFoundError, match="no local model"):
        eye_and_eeg.embed_targets(texts, tmp_path, "model", {**protocol, **changed})
    tokenizer.from_pretrained.assert_called_once_with("model", local_files_only=True)
