"""Reconstruct and evaluate one perceived story with the released Tang decoder."""

import json
from pathlib import Path


def load_settings(config=None):
    """Read a Tang run's settings, using the bundled protocol for older run files."""
    root = Path(__file__).resolve().parents[3]
    bundled = root / "settings/configs/tang/story_decoding.json"
    path = bundled if config is None else Path(config)
    settings = json.loads(path.read_text())
    if path.resolve() != bundled:
        defaults = json.loads(bundled.read_text())
        for key in (
            "sources",
            "qualification",
            "response_timing",
            "evaluation",
        ):
            settings.setdefault(key, defaults[key])
        settings["word_policy"] = {
            **defaults["word_policy"],
            **settings.get("word_policy", {}),
        }
        if "scorer" in settings:
            for key in ("required_files", "optional_files"):
                settings["scorer"].setdefault(key, defaults["scorer"][key])
    policy = settings["word_policy"]
    if "stop_words" not in policy:
        inventory = root / policy["stop_words_file"]
        policy["stop_words"] = inventory.read_text(encoding="utf-8").splitlines()
    return settings
