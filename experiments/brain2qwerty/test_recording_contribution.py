"""Exercise release settings with two small, local prediction tables."""

import csv
import json
from pathlib import Path

import pytest

from .recording_contribution import (
    acquire,
    decode_sentences,
    load_config,
    load_ensemble,
    prepare_ensemble,
)


@pytest.mark.parametrize(
    ("weights", "expected_scores", "expected_character"),
    [((3, 1), [0.75, 0.25], "a"), ((1, 3), [0.25, 0.75], "b")],
)
def test_prediction_files_and_weights(
    tmp_path, weights, expected_scores, expected_character
):
    default = (
        Path(__file__).resolve().parents[2]
        / "settings/configs/brain2qwerty/recording_contribution.json"
    )
    settings = json.loads(default.read_text())
    tables = []
    for index, filename in enumerate(("alternative-a.csv", "alternative-b.csv")):
        tables.append({"path": filename, "weight": weights[index]})
        with (tmp_path / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["Sentence_UID", "Subject", "True Sentences", "Typed Sentences", "Logits"]
            )
            for sentence in ("a", "b"):
                writer.writerow(
                    [sentence + "_record", "S9", sentence, sentence, [[1 - index, index]]]
                )
    (tmp_path / "model.bin").write_bytes(b"unused during preparation")
    settings.update(
        release_dir=str(tmp_path),
        scratch_dir=str(tmp_path / "scratch"),
        output_dir=str(tmp_path / "out"),
        alphabet="ab",
        participant_aliases={"S9": "S1"},
    )
    settings["release"].update(prediction_tables=tables, language_model="model.bin")
    settings["reference"].update(
        sentences=2,
        participants=1,
        matched_sentences=2,
        matched_participants=1,
        raw_cer=0.5,
    )
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))

    acquire(path)
    prepare_ensemble(str(path))

    ensemble = [
        json.loads(line)
        for line in (tmp_path / "scratch/ensemble.jsonl").read_text().splitlines()
    ]
    assert [row["id"] for row in ensemble] == ["a_record", "b_record"]
    assert [row["donor_id"] for row in ensemble] == ["b_record", "a_record"]
    for row in ensemble:
        assert row["subject"] == "S1"
        assert row["logits"] == [expected_scores]
        assert row["raw_prediction"] == expected_character

    # A different decoder cannot reuse the prepared ensemble or a previous validation.
    settings["decoder"]["lm_weight"] += 1
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="different settings"):
        decode_sentences(path, "aligned")
    with pytest.raises(ValueError, match="different settings"):
        prepare_ensemble(str(path))


def test_unmarked_archive_uses_original_location_config(tmp_path):
    dirs = {
        key: str(tmp_path / key) for key in ("scratch_dir", "output_dir", "release_dir")
    }
    scratch = Path(dirs["scratch_dir"])
    scratch.mkdir()
    ensemble = scratch / "ensemble.jsonl"
    ensemble.write_text('{"id":"one"}\n')
    config = tmp_path / "locations.json"
    config.write_text(json.dumps(dirs))
    assert load_ensemble(load_config(config)) == [{"id": "one"}]
    assert not (scratch / "recording_settings.json").exists()

    default = (
        Path(__file__).resolve().parents[2]
        / "settings/configs/brain2qwerty/recording_contribution.json"
    )
    explicit = json.loads(default.read_text()) | dirs
    config.write_text(json.dumps(explicit))
    with pytest.raises(ValueError, match="without recorded settings"):
        load_ensemble(load_config(config))
    assert not (scratch / "recording_settings.json").exists()
