"""Shared language-decoding settings and methods."""

import json
from pathlib import Path


def read_scoring_settings():
    """Read the study settings shared by word, sentence and speech scoring."""
    path = Path(__file__).resolve().parents[2] / "settings/configs/language/scoring.json"
    return json.loads(path.read_text(encoding="utf-8"))
