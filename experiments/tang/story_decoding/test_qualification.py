import json
from pathlib import Path

import pytest

from . import decoder, load_settings


def test_old_qualification_requires_new_reference_comparison(tmp_path):
    settings = (
        Path(__file__).resolve().parents[3] / "settings/configs/tang/story_decoding.json"
    )
    spec = load_settings(settings)
    spec.update(asset_root=str(tmp_path / "assets"), output_root=str(tmp_path))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(spec))
    marker = tmp_path / "cpu_qualification_passed.json"
    marker.write_text(
        json.dumps(
            {
                "status": "passed",
                "device": "cpu",
                "native_reference_exact": True,
                "resume_exact": True,
                "identity": {"decoder_sources": {}},
            }
        )
    )
    with pytest.raises(ValueError, match="Repeat the TRAIN comparison"):
        decoder.decode(config, "cpu", 0)


def test_standalone_helpers_keep_the_released_timing_and_positional_device():
    import numpy as np

    from .forward_model import StimulusModel, affected_trs, predict_word_rate

    lags = load_settings()["response_timing"]["hemodynamic_lags_tr"]
    response = np.arange(16.0).reshape(8, 2)
    weights = np.arange(len(lags), dtype=float)[:, None]
    np.testing.assert_array_equal(
        predict_word_rate(response, weights, [1], 0),
        predict_word_rate(response, weights, [1], 0, lags=lags),
    )
    interpolation = np.eye(8)
    np.testing.assert_array_equal(
        affected_trs(1, 2, interpolation),
        affected_trs(1, 2, interpolation, lags=lags),
    )
    stimulus = StimulusModel(interpolation, (np.zeros(1), np.ones(1)), np.zeros(1), "cpu")
    assert stimulus.device == "cpu" and list(stimulus.lags) == lags
