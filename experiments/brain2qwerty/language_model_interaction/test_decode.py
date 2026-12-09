import json

import pytest

from ..recording_contribution import load_config
from .decode import DEFAULT_CONFIG, lm_off_directory, load_settings


def test_lm_off_shards_remain_bound_to_prepared_ensemble(tmp_path):
    settings = load_settings(DEFAULT_CONFIG)
    settings["scratch_dir"] = str(tmp_path / "interaction")
    base = load_config(DEFAULT_CONFIG.parents[3] / settings["base_config"])
    base["scratch_dir"] = tmp_path / "first-ensemble"

    directory = lm_off_directory(settings, base, write=True)
    (directory / "shard-000-of-001.jsonl").touch()
    assert lm_off_directory(settings, base) == directory

    other = dict(base, scratch_dir=tmp_path / "second-ensemble")
    with pytest.raises(ValueError):
        lm_off_directory(settings, other)
    with pytest.raises(ValueError):
        lm_off_directory(settings, other, write=True)


def test_unmarked_lm_off_shards_readable_with_legacy_locations(tmp_path):
    settings = load_settings(DEFAULT_CONFIG)
    settings["scratch_dir"] = str(tmp_path)
    config = tmp_path / "recording.json"
    locations = {
        name: str(tmp_path / name)
        for name in ("release_dir", "scratch_dir", "output_dir")
    }
    config.write_text(json.dumps(locations))
    base = load_config(config)
    directory = tmp_path / "decode" / "aligned_lm_off"
    directory.mkdir(parents=True)
    (directory / "shard-000-of-004.jsonl").touch()
    assert lm_off_directory(settings, base) == directory
    changed = load_config(DEFAULT_CONFIG.parents[3] / settings["base_config"])
    with pytest.raises(ValueError):
        lm_off_directory(settings, changed)
