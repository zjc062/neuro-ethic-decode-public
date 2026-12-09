"""Read the study's image-level training, development and control assignments."""

import csv
import json
from pathlib import Path
from typing import NamedTuple

STUDY_CONFIG = (
    Path(__file__).resolve().parents[3] / "settings/configs/nsd/input_processing.json"
)


class ImageAssignment(NamedTuple):
    partition: str
    donor_order: int | None
    profile_order: int | None


def membership_settings(config_path=None):
    """Read the study settings, including defaults for older config files."""
    settings = json.loads(STUDY_CONFIG.read_text())
    if config_path:
        settings.update(json.loads(Path(config_path).read_text()))
    return settings


def subject_assignments(path, subject):
    """Load one subject's image partitions and the order of its two controls."""
    rows = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["subject"]) != subject:
                continue
            image = int(row["image_id"])
            partition = row["partition"]
            donor = int(row["donor_order"]) if row["donor_order"] else None
            profile = int(row["profile_order"]) if row["profile_order"] else None
            if (
                image in rows
                or partition not in {"train", "dev"}
                or (donor is not None) != (partition == "train")
            ):
                raise ValueError(
                    f"Invalid assignment for subject {subject}, image {image}"
                )
            rows[image] = ImageAssignment(partition, donor, profile)
    if not rows:
        raise ValueError(f"No image assignments for subject {subject}")
    donor_order = [
        row.donor_order for row in rows.values() if row.donor_order is not None
    ]
    profile_order = [
        row.profile_order for row in rows.values() if row.profile_order is not None
    ]
    for order in (donor_order, profile_order):
        if sorted(order) != list(range(len(order))):
            raise ValueError(
                f"Image order has missing or repeated positions for subject {subject}"
            )
    return rows
