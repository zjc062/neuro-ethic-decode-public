"""THINGS-EEG2 image decoding experiments."""

from pathlib import Path

from ..artifact_paths import existing_path


def trials_path(directory: Path) -> Path:
    """Locate the trial table in a participant's prepared EEG directory."""
    return existing_path(directory / "trials.csv", "trial_manifest.csv")


def stimulus_splits_path(directory: Path) -> Path:
    """Locate the saved split assignment for each image stimulus."""
    return existing_path(directory / "stimulus_splits.csv", "stimulus_manifest.csv")


def feature_images_path(directory: Path) -> Path:
    """Locate the ordered images corresponding to the CLIP feature rows."""
    return existing_path(directory / "feature_images.json", "manifest.json")
