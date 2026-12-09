"""Pooled SpanishBCBL keystroke decoding and held-out prediction scoring."""

import json
from pathlib import Path

DEFAULT_SETTINGS = (
    Path(__file__).resolve().parents[3]
    / "settings/configs/brain2qwerty/decoder_training.json"
)


def read_settings(path: str | Path = DEFAULT_SETTINGS) -> dict:
    """Read a run configuration, including recipe defaults for older saved settings."""
    defaults = json.loads(DEFAULT_SETTINGS.read_text())
    if Path(path).resolve() == DEFAULT_SETTINGS:
        return defaults
    supplied = json.loads(Path(path).read_text())
    if (
        supplied.get("checkpoint_labels", defaults["checkpoint_labels"])
        != defaults["checkpoint_labels"]
    ):
        raise ValueError(
            "Native Brain2Qwerty checkpoint label order and names must match the released model"
        )
    return {**defaults, **supplied}


def recording_source() -> dict:
    """Return the released SpanishBCBL input selection for archived native recipes."""
    return read_settings()["training"]["data"]["study"]["recording_source"]
