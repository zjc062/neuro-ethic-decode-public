"""Check explicit trial selections and earlier settings for the two EEGNet studies."""

import csv
import json

import pytest

from .. import training_participants
from . import matching


def test_repeat_and_distinct_trial_table_controls_both_arms(tmp_path):
    prepared = tmp_path / "sub-01"
    prepared.mkdir()
    with (prepared / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=matching.FIELDS)
        writer.writeheader()
        for index, image in enumerate(["a", "a", "b", "b"]):
            writer.writerow(
                {
                    "query_id": f"trial-{index}",
                    "epoch_row": index,
                    "subject": 1,
                    "session": 1,
                    "stimulus_id": image,
                    "concept": "example",
                    "image_key": image,
                    "image_row": index // 2,
                    "onset_sample": index,
                    "source": "recording",
                    "repeat_index": index % 2,
                    "partition": "fit",
                    "split": "train",
                    "fit_eligible": True,
                }
            )
    selection = tmp_path / "selected.csv"
    header = (
        "concept,participant,image_a_first_trial,image_a_second_trial,image_b_trial\n"
    )
    selection.write_text(header + "example,1,trial-3,trial-2,trial-0\n")
    config = tmp_path / "settings.json"
    config.write_text(
        json.dumps(
            {
                "people": [1],
                "training_trials": str(selection),
                "prepared": str(tmp_path),
                "output": str(tmp_path / "results"),
            }
        )
    )
    matching.prepare(config)
    arms = json.loads((tmp_path / "results/matched_trials.json").read_text())[
        "person_arms"
    ]["1"]
    assert [r["query_id"] for r in arms["repeat_a"]["rows"]] == ["trial-3", "trial-2"]
    assert [r["query_id"] for r in arms["unique_ab"]["rows"]] == ["trial-3", "trial-0"]
    # Archived reports store extra per-arm summaries alongside these matched rows.
    old_path = (tmp_path / "results/matched_trials.json").rename(
        tmp_path / "results/metadata_manifest.json"
    )
    archived = json.loads(old_path.read_text())
    archived["status"] = "metadata_matched"
    archived["person_arms"]["1"]["repeat_a"]["trials"] = 2
    old_path.write_text(json.dumps(archived))
    assert matching.prepare(config) == {"people": 1, "matched_concepts": 1}
    selection.write_text(header + "example,1,trial-3,trial-0,trial-2\n")
    with pytest.raises(ValueError, match="matching rules"):
        matching.prepare(config)


def test_source_arms_use_listed_trials_in_saved_order(tmp_path):
    import pandas as pd

    settings = json.loads(training_participants.DEFAULT_CONFIG.read_text())
    table = tmp_path / "selected.csv"
    settings["training_trials"] = str(table)
    people = settings["training_arms"]["four_people_two_trials"]["people"]
    ids = ["last", "first"]
    table.write_text(
        "stimulus_id,session,participant,first_trial,second_trial\n"
        + "".join(f"image,1,{p},last,first\n" for p in people)
    )
    records = {
        p: pd.DataFrame(
            [
                dict(
                    query_id=q,
                    subject=p,
                    stimulus_id="image",
                    session=1,
                    image_key="key",
                    image_row=0,
                    concept="example",
                    split="train",
                    partition="fit",
                    fit_eligible=True,
                )
                for q in ["first", "middle", "last"]
            ]
        )
        for p in people
    }
    arms = training_participants.select_sources(records, settings)
    assert [(r.subject, r.query_id) for r in arms["four_people_two_trials"]] == [
        (p, q) for p in people for q in ids
    ]
    assert [(r.subject, r.query_id) for r in arms["four_people_one_trial"]] == [
        (p, "last") for p in people
    ]
    table.write_text(table.read_text().replace("last,first", "last,unknown"))
    with pytest.raises(ValueError, match="FIT records"):
        training_participants.select_sources(records, settings)
