"""THINGS-EEG2 image decoding experiments."""

import json
from hashlib import sha256
from pathlib import Path

from ..artifact_paths import existing_path


def published_selection_key(value):
    """Return the seeded ordering key defining the published trial, stimulus and foil selections."""
    return sha256(str(value).encode()).hexdigest()


def trials_path(directory: Path) -> Path:
    """Locate the trial table in a participant's prepared EEG directory."""
    return existing_path(directory / "trials.csv", "trial_manifest.csv")


def stimulus_splits_path(directory: Path) -> Path:
    """Locate the saved split assignment for each image stimulus."""
    return existing_path(directory / "stimulus_splits.csv", "stimulus_manifest.csv")


def feature_images_path(directory: Path) -> Path:
    """Locate the ordered images corresponding to the CLIP feature rows."""
    return existing_path(directory / "feature_images.json", "manifest.json")


def archived_checkpoints_match(left: dict, right: dict) -> bool:
    """Preserve explicit differences between two historical CBraMod sources."""
    return all(
        left[key] == right[key]
        for key in ("checkpoint_revision", "backbone_sha256")
        if key in left and key in right
    )


def current_config_paths(config: dict) -> dict:
    """Return comparable settings for current and archived experiment records."""
    updated = config.copy()
    if config.get("base_config") == "settings/configs/image_core/reference.json":
        updated["base_config"] = "settings/configs/things_eeg2/retrieval.json"
    if config.get("transfer_config") == "settings/configs/image_core/transfer.json":
        updated["transfer_config"] = "settings/configs/things_eeg2/session_transfer.json"
    # Older CBraMod completions also recorded the upstream commit and file checksum.
    # The published weights have one release in the upstream repository's file history.
    if "backbone_sha256" in config and "checkpoint_revision" in config:
        path = (
            Path(__file__).resolve().parents[2]
            / "settings/configs/things_eeg2/cbramod_pretraining.json"
        )
        source = json.loads(path.read_text())
        revision = config["checkpoint_revision"]
        if (
            config.get("checkpoint_repository") == source["checkpoint_repository"]
            and Path(config.get("backbone_weights", "")).name
            == Path(source["backbone_weights"]).name
            and isinstance(revision, str)
            and len(revision) == 40
            and all(c in "0123456789abcdef" for c in revision)
        ):
            updated.pop("backbone_sha256")
            updated.pop("checkpoint_revision")
    # Transfer checkpoints and contrastive evaluation reports wrap the fit settings.
    for key in ("settings", "contrastive_protocol"):
        if isinstance(config.get(key), dict):
            updated[key] = current_config_paths(config[key])
    return updated
