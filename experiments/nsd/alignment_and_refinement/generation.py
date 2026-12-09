"""Generate paired aligned and mismatched reconstructions in MindEye2's native environment."""

import csv
import json
import tempfile
from pathlib import Path

from . import DEFAULT_CONFIG, load_settings


def read_stage_seeds(path, subject, recipients):
    """Read the published random streams shared by both arms for each recipient."""
    selected = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["subject"]) != subject:
                continue
            image = int(row["recipient"])
            if image in selected:
                raise ValueError(
                    f"Duplicate seed row for participant {subject}, image {image}"
                )
            selected[image] = {
                stage: int(row[stage])
                for stage in ("prior", "caption", "unclip", "blurry", "refinement")
            }
    if set(selected) != set(recipients):
        raise ValueError(f"Seed rows do not match recipients for participant {subject}")
    return selected


def generate(
    subject,
    assets,
    external_models,
    inputs,
    outputs,
    profile=False,
    config=DEFAULT_CONFIG,
):
    """Generate the aligned and donor-swapped unrefined/refined reconstructions.

    Parameters
    ----------
    subject : int
        One of the four test participants, numbered 1, 2, 5 and 7.
    assets : path-like
        Released 40-session MindEye2 checkpoints and image generators.
    external_models : path-like
        Directory of local CLIP, OpenCLIP and GIT assets.
    inputs : path-like
        Directory of prepared subject beta arrays (64 images, 3 repeats, voxels).
    outputs : path-like
        Root for the four 256-pixel RGB reconstruction arms per recipient.
    profile : bool
        Run one recipient's aligned and mismatched arms and compare with the literal notebook operations.
    """
    import numpy as np
    import torch

    from .native import NativeRefinement, NativeUnrefined, release_cuda

    settings = load_settings(config)
    if subject not in settings["subjects"]:
        raise ValueError("Subject must have a released 40-session MindEye2 model")
    native_settings = {**settings, "assets": assets, "external_models": external_models}
    seeds_file = Path(config).parent / settings["stage_seeds"]
    directory = Path(outputs)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / ("native_profile" if profile else f"subj{subject:02d}")
    if profile:
        from . import parity

        checks = {}
    if final.exists():
        raise FileExistsError(
            f"Output already exists: {final}. Select a fresh output directory."
        )
    with np.load(
        Path(inputs) / f"subj{subject:02d}_betas.npz", allow_pickle=False
    ) as data:
        ids, voxels = data["selected_ids"].tolist(), data["betas"]
        gallery = data["gallery_ids"].tolist()
    if (
        ids != settings["selected_image_ids"]
        or voxels.ndim != 3
        or voxels.shape[:2] != (len(ids), 3)
    ):
        raise ValueError(
            "Expected the configured recipient order and three native repeats per image"
        )
    stage_seeds = read_stage_seeds(seeds_file, subject, ids)
    work = []
    for index, image in enumerate(ids):
        seeds = stage_seeds[image]
        for alignment, donor in (
            ("aligned", index),
            ("mismatch", (index + 1) % len(ids)),
        ):
            work.append((image, alignment, donor, seeds))
    if profile:
        work = work[:2]
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        current = Path(temp) / final.name
        current.mkdir()
        model = NativeUnrefined(native_settings, subject, voxels.shape[-1])
        for image, alignment, donor, seeds in work:
            donor_voxel = torch.from_numpy(voxels[donor][None])
            output = model.generate(donor_voxel, seeds)
            if profile:
                reference = parity.reference_unrefined(model, donor_voxel, seeds)
                checks[alignment + "_off"] = parity.compare(
                    output, reference, alignment + "_off"
                )
                del reference
            torch.save(
                dict(**output, subject=subject, recipient=image, donor=ids[donor]),
                current / f"{image}_{alignment}_off.pt",
            )
        del model, output
        release_cuda()
        refinement = NativeRefinement(native_settings)
        for image, alignment, donor, seeds in work:
            off = torch.load(
                current / f"{image}_{alignment}_off.pt",
                map_location="cpu",
                weights_only=True,
            )
            refined = refinement.generate(
                off["image"], off["caption"], seeds["refinement"]
            )
            if profile:
                expected = parity.reference_refined(
                    refinement, off["image"], off["caption"], seeds["refinement"]
                )
                checks[alignment + "_on"] = parity.compare(
                    {"image": refined}, {"image": expected}, alignment + "_on"
                )
            torch.save(
                dict(image=refined, subject=subject, recipient=image, donor=ids[donor]),
                current / f"{image}_{alignment}_on.pt",
            )
        (current / "image_order.json").write_text(
            json.dumps({"gallery_ids": gallery, "selected_ids": ids})
        )
        if profile:
            (current / "parity.json").write_text(json.dumps(checks, indent=2) + "\n")
        current.rename(final)
