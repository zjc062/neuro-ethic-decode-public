"""Generate paired aligned and mismatched reconstructions in MindEye2's native environment."""

import hashlib
import json
import tempfile
from pathlib import Path


def stage_seed(subject, recipient, stage):
    """Derive the recipient-specific integer seed shared by matched arms."""
    # Alignment/donor are intentionally absent: common random numbers within recipient.
    text = f"fmri_native_controls_v1:42:{subject}:{recipient}:{stage}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % (2**31 - 1)


def generate(subject, assets, external_models, inputs, outputs, profile=False):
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

    if subject not in (1, 2, 5, 7):
        raise ValueError("Subject must have a released 40-session MindEye2 model")
    config = {
        "assets": assets,
        "external_models": external_models,
        "native": {
            "tf32": True,
            "hidden_dim": 4096,
            "unclip_steps": 38,
            "negative_prompt": "painting, extra fingers, mutated hands, poorly drawn hands, poorly drawn face, deformed, ugly, blurry, bad anatomy, bad proportions, extra limbs, cloned face, skinny, glitchy, double torso, extra arms, extra hands, mangled fingers, missing lips, ugly face, distorted face, extra legs, anime",
        },
    }
    stages = ("prior", "caption", "unclip", "blurry", "refinement")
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
    if len(set(ids)) != 64 or voxels.ndim != 3 or voxels.shape[:2] != (64, 3):
        raise ValueError("Expected 64 images with three native repeats")
    work = []
    for index, image in enumerate(ids):
        seeds = {stage: stage_seed(subject, image, stage) for stage in stages}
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
        model = NativeUnrefined(config, subject, voxels.shape[-1])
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
        refinement = NativeRefinement(config)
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
