"""Paired MindEye2 reconstruction with published recipient order and sampling seeds."""

import json
from pathlib import Path

DEFAULT_CONFIG = "settings/configs/nsd/alignment_and_refinement.json"


def load_settings(config=DEFAULT_CONFIG):
    """Read the paired reconstruction settings."""
    return json.loads(Path(config).read_text())
