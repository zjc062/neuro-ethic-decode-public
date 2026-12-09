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


def current_config_paths(config: dict) -> dict:
    """Translate the two bundled paths recorded before the dataset folders moved."""
    updated = config.copy()
    if config.get("base_config") == "settings/configs/image_core/reference.json":
        updated["base_config"] = "settings/configs/things_eeg2/retrieval.json"
    if config.get("transfer_config") == "settings/configs/image_core/transfer.json":
        updated["transfer_config"] = "settings/configs/things_eeg2/session_transfer.json"
    # Transfer checkpoints and contrastive evaluation reports wrap the fit settings.
    for key in ("settings", "contrastive_protocol"):
        if isinstance(config.get(key), dict):
            updated[key] = current_config_paths(config[key])
    return updated
