"""Stieger motor imagery with the published EEGNet recipe and cohort."""

import json
from pathlib import Path

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3] / "settings/configs/stieger/motor_imagery.json"
)


def read_settings(config=DEFAULT_CONFIG):
    return json.loads(Path(config).read_text())
