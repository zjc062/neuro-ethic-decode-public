"""Compare MindEye2 alignment and refinement using the full shared 1,000-image gallery."""

import csv
import json
from pathlib import Path

import numpy as np

from ..session_budget import (
    _gallery_contract,
    _images,
    _reference_gallery,
    embeddings,
    resized,
)
from ..session_budget import (
    load_settings as session_settings,
)
from . import DEFAULT_CONFIG, load_settings
from .inputs import read_plan

ARMS = ("aligned_off", "mismatch_off", "aligned_on", "mismatch_on")


def summarize(rows, selected, results, config=DEFAULT_CONFIG):
    """Compute image-wise interactions, then weight participants equally.

    Parameters
    ----------
    rows : list of dict
        One row for each participant, recipient image and alignment/refinement arm.
    selected : list of int
        The 64 shared test images in the order used for cyclic mismatch donors.
    results : path-like
        Directory for image-level scores, paired effects and participant means.

    Returns
    -------
    dict
        Equal-person means and participant effects for all five metrics.
    """
    subjects = load_settings(config)["subjects"]
    metrics = (
        "clip_cosine",
        "mse",
        "pixel_correlation",
        "ssim",
        "reconstructed_image_clip_rank",
    )
    keyed = {(r["subject"], r["image_id"], r["condition"]): r for r in rows}
    expected = {(s, i, a) for s in subjects for i in selected for a in ARMS}
    if (
        len(rows) != len(expected)
        or len(keyed) != len(expected)
        or set(keyed) != expected
    ):
        raise RuntimeError(
            "Incomplete, duplicated or mismatched four-arm output identity coverage"
        )
    if not all(np.isfinite(r[k]) for r in rows for k in metrics):
        raise RuntimeError("Nonfinite scored output")
    successor = dict(zip(selected, selected[1:] + selected[:1], strict=True))
    for r in rows:
        expected_donor = (
            r["image_id"]
            if r["condition"].startswith("aligned_")
            else successor[r["image_id"]]
        )
        if r["donor"] != expected_donor:
            raise RuntimeError(
                "Cached score row donor differs from frozen whole-input intervention"
            )
    paired = []
    participants = []
    for subject in subjects:
        for image in selected:
            values = {a: keyed[subject, image, a] for a in ARMS}
            row = dict(subject=subject, image_id=image)
            for metric in metrics:
                off = values["aligned_off"][metric] - values["mismatch_off"][metric]
                on = values["aligned_on"][metric] - values["mismatch_on"][metric]
                row.update(
                    {
                        f"{metric}_alignment_off": off,
                        f"{metric}_alignment_on": on,
                        f"{metric}_interaction": on - off,
                    }
                )
            paired.append(row)
        subset = [x for x in paired if x["subject"] == subject]
        effect = {
            k: float(np.mean([x[k] for x in subset]))
            for k in subset[0]
            if k not in ("subject", "image_id")
        }
        participants.append(dict(subject=subject, paired_images=len(selected), **effect))
    summary = dict(
        status="complete",
        participants=len(subjects),
        paired_images_per_person=len(selected),
        output_records=len(expected),
        independent_unit="participant",
        primary="clip_cosine_interaction",
        equal_person_mean={
            k: float(np.mean([p[k] for p in participants]))
            for k in participants[0]
            if k not in ("subject", "paired_images")
        },
        participant_effects=participants,
    )
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("image_metrics", rows),
        ("paired_image_effects", paired),
        ("participant_metrics", participants),
    ):
        with (results / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (results / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    return summary


def score(
    gallery_ids,
    reference_images,
    outputs,
    results,
    clip_cache,
    reference_gallery=None,
    config=DEFAULT_CONFIG,
):
    """Score saved reconstructions against the shared test gallery.

    Parameters
    ----------
    gallery_ids : path-like
        NPY vector of 1,000 integer NSD image IDs in release order.
    reference_images : path-like
        MindEye2 all_images.pt with 1,000 RGB tensors in [0, 1], in gallery order.
    outputs : path-like
        Root of the four generated subject directories.
    results : path-like
        Destination for per-image scores, paired contrasts and their summary.
    clip_cache : path-like
        Local Hugging Face Hub cache containing the specified CLIP checkpoint.
    reference_gallery : path-like, optional
        Shared session-budget NPZ. Matching CPU features are reused. A missing
        or incompatible archive triggers encoding from the supplied reference pixels.

    Returns
    -------
    dict
        Participant effects and equal-person means for alignment at both
        refinement levels and their interaction.
    """
    import torch
    from skimage.metrics import structural_similarity
    from torch.nn import functional as F
    from transformers import AutoProcessor, CLIPModel

    settings = load_settings(config)
    subjects = settings["subjects"]
    batch_size = settings["scoring_batch_size"]
    gallery_settings = session_settings(
        Path(config).parent / settings["session_budget_settings"]
    )
    gallery_ids, selected = read_plan(gallery_ids, config)
    indices = [gallery_ids.index(image) for image in selected]
    options = dict(
        revision=gallery_settings["clip"]["ref"],
        cache_dir=clip_cache,
        local_files_only=True,
    )
    processor = AutoProcessor.from_pretrained(
        gallery_settings["clip"]["repository"], use_fast=False, **options
    )
    model = (
        CLIPModel.from_pretrained(gallery_settings["clip"]["repository"], **options)
        .float()
        .cpu()
        .eval()
    )
    target = _images(reference_images, gallery_size=settings["gallery_size"])
    gallery = _reference_gallery(
        reference_gallery,
        gallery_ids,
        target,
        processor,
        model,
        "cpu",
        _gallery_contract(
            reference_images, "cpu", gallery_settings, clip_cache=clip_cache
        ),
        publish=False,
    )
    rows = []
    for subject in subjects:
        directory = Path(outputs) / f"subj{subject:02d}"
        order = directory / "image_order.json"
        if order.is_file() and json.loads(order.read_text()) != {
            "gallery_ids": gallery_ids,
            "selected_ids": selected,
        }:
            raise ValueError(f"Gallery identities differ for participant {subject}")
        for condition in ARMS:
            for start in range(0, len(selected), batch_size):
                images = selected[start : start + batch_size]
                columns = indices[start : start + batch_size]
                pixels, donors = [], []
                for k, image in enumerate(images, start):
                    donor = (
                        image
                        if condition.startswith("aligned")
                        else selected[(k + 1) % len(selected)]
                    )
                    payload = torch.load(
                        directory / f"{image}_{condition}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    if (payload["subject"], payload["recipient"], payload["donor"]) != (
                        subject,
                        image,
                        donor,
                    ):
                        raise ValueError(
                            f"Output identity differs for participant {subject}, image {image}"
                        )
                    pixels.append(payload["image"])
                    donors.append(donor)
                ref, pred = resized(target[columns]), resized(torch.cat(pixels))
                ref_flat, pred_flat = ref.flatten(1), pred.flatten(1)
                mse = (ref_flat - pred_flat).square().mean(1).numpy()
                corr = F.cosine_similarity(
                    ref_flat - ref_flat.mean(1, keepdim=True),
                    pred_flat - pred_flat.mean(1, keepdim=True),
                    dim=1,
                ).numpy()
                features = embeddings(pred, processor, model, "cpu", batch_size)
                similarity = features @ gallery.T
                diagonal = similarity[np.arange(len(images)), columns]
                rank = 1 + (similarity > diagonal[:, None] + 1e-7).sum(1)
                rank = rank + 0.5 * (
                    (np.abs(similarity - diagonal[:, None]) <= 1e-7).sum(1) - 1
                )
                for i, image in enumerate(images):
                    ssim = structural_similarity(
                        ref[i].permute(1, 2, 0).numpy(),
                        pred[i].permute(1, 2, 0).numpy(),
                        data_range=1.0,
                        channel_axis=2,
                    )
                    rows.append(
                        dict(
                            subject=subject,
                            image_id=image,
                            donor=donors[i],
                            condition=condition,
                            clip_cosine=float(diagonal[i]),
                            mse=float(mse[i]),
                            pixel_correlation=float(corr[i]),
                            ssim=float(ssim),
                            reconstructed_image_clip_rank=float(rank[i]),
                        )
                    )
    return summarize(rows, selected, results, config)
