"""Check the scoring windows used for the Tang story and configurable alternatives."""

from pathlib import Path

import pytest

from . import load_settings
from .scoring import _evaluation_windows


def test_published_story_windows_include_the_last_partial_block():
    config = (
        Path(__file__).resolve().parents[3] / "settings/configs/tang/story_decoding.json"
    )
    settings = load_settings(config)["evaluation"]
    windows = _evaluation_windows(10, 592, settings)
    assert len(windows["native20s"]) == 563
    assert windows["native20s"][-1] == (572, 592)
    assert len(windows["blocks60s"]) == 10
    assert windows["blocks60s"][-1] == (550, 592)


def test_configured_widths_and_stride():
    settings = {"window_seconds": 4, "window_step_seconds": 2, "block_seconds": 3}
    assert _evaluation_windows(10, 18, settings) == {
        "native4s": [(10, 14), (12, 16), (14, 18)],
        "blocks3s": [(10, 13), (13, 16), (16, 18)],
    }
    with pytest.raises(ValueError, match="positive whole seconds"):
        _evaluation_windows(10, 18, {**settings, "window_step_seconds": 0})
