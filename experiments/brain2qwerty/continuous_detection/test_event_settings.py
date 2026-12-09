from __future__ import annotations

import json
from pathlib import Path

import pytest

from . import DEFAULT_CONFIG, _detector_settings
from .events import prepare_support


def support_with_three_training_clocks(development_clocks):
    cells = []
    for index in range(3):
        start = index * 10.0
        cells.append(
            {
                "block": {"split": "train", "trial_id": index, "start": start},
                "grid": [start + 0.5],
                "truths": [],
                "scored_spans": [[start, start + 1.0]],
                "key_free_spans": [],
            }
        )
    return prepare_support(
        {"record": {"timeline": "test"}, "alignment": {"raw_start": 0.0}, "cells": cells},
        clock_seconds=10.0,
        development_clocks=development_clocks,
        before=0.2,
        after=0.3,
        timing_periods=[1.0],
        timing_cap=2.0,
    )


def test_config_selects_the_named_development_clock():
    support = support_with_three_training_clocks([1])
    assert support["development_group_ids"] == ["test|train|clock-1"]
    assert [row["role"] for row in support["rows"]] == ["FIT", "DEV", "FIT"]
    assert [row["head_fit_eligible"] for row in support["rows"]] == [True, False, True]
    assert support["rows"][1]["timing"] == pytest.approx([0.25, 0.0625, 0.0, -1.0])


@pytest.mark.parametrize("invalid_clocks", [[7], [], [1, 1], [0, 1, 2]])
def test_rejects_invalid_development_clocks(invalid_clocks):
    with pytest.raises(ValueError, match="Development clocks"):
        support_with_three_training_clocks(invalid_clocks)


def test_previous_settings_keep_the_published_split(tmp_path):
    defaults = json.loads(Path(DEFAULT_CONFIG).read_text())
    old = {key: defaults[key] for key in ("record", "clock_seconds")}
    old.update(dev_fraction=0.2, split_salt="continuous_meg_detector_v1|33")
    path = tmp_path / "previous.json"
    path.write_text(json.dumps(old))
    assert (
        _detector_settings(path)["development_clocks"] == defaults["development_clocks"]
    )
    old["dev_fraction"] = 0.3
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="Supply development_clocks"):
        _detector_settings(path)
