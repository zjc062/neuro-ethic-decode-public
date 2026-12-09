"""Settings shared by the ZuCo fixed-window analysis and its controls."""

import json
from pathlib import Path

PUBLISHED_SETTINGS = (
    Path(__file__).resolve().parents[2]
    / "settings/configs/zuco/eye_and_eeg_fixed_window.json"
)


def read_window_settings(config):
    """Read analysis settings, including defaults for saved configurations from older runs."""
    if not isinstance(config, dict):
        config = json.loads(Path(config).read_text())
    if "expected_cohort" in config:
        return config
    return {**json.loads(PUBLISHED_SETTINGS.read_text()), **config}
