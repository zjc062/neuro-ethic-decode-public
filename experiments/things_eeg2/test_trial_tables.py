"""Read new and archived THINGS-EEG2 trial tables through the model workflows."""

import csv
import json
from unittest.mock import patch

import pytest

from . import inference_time as frozen_profile
from .repeated_or_distinct_images import matching


def test_repeat_unique_reuses_archived_matches(tmp_path):
    subject = tmp_path / "sub-01"
    subject.mkdir()
    with (subject / "trial_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=matching.FIELDS)
        writer.writeheader()
        for index, image_id in enumerate(["a", "a", "b", "b"]):
            writer.writerow(
                dict(
                    query_id=f"q{index}",
                    epoch_row=index,
                    subject=1,
                    session=1,
                    stimulus_id=image_id,
                    concept="animal",
                    image_key=image_id,
                    image_row=int(image_id == "b"),
                    onset_sample=index,
                    source="fixture",
                    repeat_index=index % 2,
                    partition="fit",
                    split="train",
                    fit_eligible=True,
                )
            )
    output = tmp_path / "results"
    config = tmp_path / "settings.json"
    config.write_text(
        json.dumps({"people": [1], "prepared": str(tmp_path), "output": str(output)})
    )
    expected = {"people": 1, "matched_concepts": 1}
    assert matching.prepare(config) == expected
    matches = output / "matched_trials.json"
    assert (
        len(json.loads(matches.read_text())["person_arms"]["1"]["repeat_a"]["rows"]) == 2
    )

    # Reuse the same saved match with the filename from an earlier release.
    old_matches = matches.rename(output / "metadata_manifest.json")
    (subject / "trial_manifest.csv").rename(subject / "trials.csv")
    assert matching.prepare(config) == expected
    assert not matches.exists()
    old_matches.write_text("{}")
    with pytest.raises(ValueError, match="different inputs"):
        matching.prepare(config)


def test_cpu_profile_resolves_trial_path_and_keyword(tmp_path):
    current = tmp_path / "trials.csv"
    archived = tmp_path / "trial_manifest.csv"
    custom = tmp_path / "handpicked.csv"
    archived.touch()
    other = dict(
        epochs="eeg.npy",
        checkpoint="weights.pt",
        completion="fit.json",
        output="time.json",
    )
    with patch.object(frozen_profile, "ProcessPoolExecutor") as pool:
        submit = pool.return_value.__enter__.return_value.submit
        frozen_profile.run(trials_file=current, **other)
        assert submit.call_args.args[1] == archived
        archived.rename(current)
        frozen_profile.run(manifest=archived, **other)
        assert submit.call_args.args[1] == current
        frozen_profile.run(custom, **other)
        assert submit.call_args.args[1] == custom


def test_profile_uses_configured_number_of_forward_passes():
    import torch

    calls = []

    def forward(values):
        calls.append(values)
        return torch.ones(1, 512)

    report = frozen_profile._measure(
        forward, torch.zeros(1), warmup_forwards=2, timed_forwards=3
    )
    assert len(calls) == 5
    assert report["warmup_forwards"] == 2
    assert len(report["latency_ms"]) == 3
