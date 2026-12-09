"""Waveform controls for THINGS-EEG2 retrieval."""

import json
from pathlib import Path

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "settings/configs/things_eeg2/input_processing.json"
)


def load_config(path=DEFAULT_CONFIG):
    """Read the waveform protocol and resolve its list of profiling trials."""
    path = Path(path)
    settings = json.loads(path.read_text())
    settings["profile_trials"] = path.parent / settings["profile_trials"]
    return settings
