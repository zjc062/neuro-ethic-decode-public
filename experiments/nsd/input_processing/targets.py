"""Encode CLIP ViT-B/32 targets on the frozen, nonshared NSD stimulus set."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from ..session_budget import embeddings, resized
from . import data
from .membership import read_pixels


def encode(config_path):
    """Write the original CPU image features for the 36,000 TRAIN and DEV images.

    Parameters
    ----------
    config_path : path-like
        Study settings with trial rows and image splits, the released RGB HDF5, local
        CLIP model cache, and the target NPZ destination.

    Returns
    -------
    pathlib.Path
        NPZ containing float32 unit-normalized 512-dimensional features and
        ordered zero-based NSD stimulus IDs.
    """
    c = data.load_config(config_path)
    candidates = set()
    for subject in c["subjects"]:
        for support in data.subject_supports(c, subject).values():
            candidates.update(support["image_ids"])
    if len(candidates) != c["training_target_count"]:
        raise ValueError("Nonshared stimulus count differs from the training settings")
    ids = sorted(candidates)
    ref_ids = [
        row["image_id"]
        for row in json.loads(Path(c["profile_selection"]).read_text())["selected"]
    ]
    reference = np.load(c["profile_targets"], allow_pickle=False)
    profile_size = c["profile_target_count"]
    if (
        len(ref_ids) != profile_size
        or len(set(ref_ids)) != profile_size
        or not set(ref_ids) <= candidates
        or reference.shape != (profile_size, 512)
        or not np.isfinite(reference).all()
    ):
        raise ValueError(
            "Expected one finite CPU reference vector per distinct profile stimulus"
        )
    path = Path(c["feature_shards"])
    if path.exists():
        data.training_targets(c, ids)
        cached = data.training_targets(c, ref_ids).numpy()
        if not np.allclose(cached, reference, rtol=0, atol=c["profile_atol"]):
            raise ValueError("Supplied features differ from the CPU reference")
        return path
    if path.suffix != ".npz":
        raise ValueError("Choose an NPZ destination or supply native feature shards")
    from transformers import AutoProcessor, CLIPModel

    opts = dict(
        cache_dir=c["clip_cache"], revision=c.get("revision"), local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(c["encoder"], use_fast=False, **opts)
    model = CLIPModel.from_pretrained(c["encoder"], **opts).cpu().float().eval()
    batch_size = c["encoder_batch_images"]
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(c["encoder_threads"])
        torch.use_deterministic_algorithms(True)
        blocks = []
        with h5py.File(c["image_hdf5"], "r") as handle:

            def encode_batch(image_ids):
                batch = np.stack([read_pixels(handle["images"], j) for j in image_ids])
                return embeddings(
                    resized(torch.from_numpy(batch)),
                    processor,
                    model,
                    "cpu",
                    batch_size=batch_size,
                )

            parity = np.concatenate(
                [
                    encode_batch(ref_ids[i : i + batch_size])
                    for i in range(0, profile_size, batch_size)
                ]
            )
            if not np.allclose(parity, reference, rtol=0, atol=c["profile_atol"]):
                raise ValueError("CPU encoding differs from the saved profile")
            for i in range(0, len(ids), batch_size):
                blocks.append(encode_batch(ids[i : i + batch_size]))
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
    result = np.concatenate(blocks)
    data._unit_vectors(result, len(ids))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        image_ids = np.asarray(ids, dtype=np.int64)
        provenance = {"backend": data._backend(c)}
        np.savez(
            tmp,
            image_ids=image_ids,
            features=result,
            provenance=json.dumps(provenance, sort_keys=True),
        )
        tmp.flush()
        os.link(tmp.name, path)
    return path
