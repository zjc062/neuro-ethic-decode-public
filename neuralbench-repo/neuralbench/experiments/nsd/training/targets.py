"""Encode CLIP ViT-B/32 targets on the frozen, nonshared NSD stimulus set."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from ..membership import read_pixels
from ..session_budget import embeddings, resized
from . import data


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
    from transformers import AutoProcessor, CLIPModel

    c = data.load_config(config_path)
    candidates = set()
    for subject in c["subjects"]:
        for support in data.subject_supports(c, subject).values():
            candidates.update(support["image_ids"])
    if len(candidates) != 36000:
        raise ValueError("Expected 36,000 distinct nonshared stimulus IDs")
    ids = sorted(candidates)
    ref_ids = [
        row["image_id"]
        for row in json.loads(Path(c["profile_selection"]).read_text())["selected"]
    ]
    reference = np.load(c["profile_targets"], allow_pickle=False)
    if (
        len(set(ref_ids)) != 160
        or not set(ref_ids) <= candidates
        or reference.shape != (160, 512)
    ):
        raise ValueError(
            "Expected 160 distinct membership-profile targets for CPU encoder parity"
        )
    path = Path(c["feature_shards"])
    if path.exists():
        data.training_targets(c, ids)
        cached = data.training_targets(c, ref_ids).numpy()
        if np.max(np.abs(cached - reference)) > 1e-5:
            raise ValueError("Supplied features differ from the 160-image CPU reference")
        return path
    if path.suffix != ".npz":
        raise ValueError("Choose an NPZ destination or supply native feature shards")
    opts = dict(cache_dir=c["clip_cache"], revision=c["revision"], local_files_only=True)
    processor = AutoProcessor.from_pretrained(c["encoder"], use_fast=False, **opts)
    model = CLIPModel.from_pretrained(c["encoder"], **opts).cpu().float().eval()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        blocks = []
        with h5py.File(c["image_hdf5"], "r") as handle:

            def encode_batch(image_ids):
                batch = np.stack([read_pixels(handle["images"], j) for j in image_ids])
                return embeddings(
                    resized(torch.from_numpy(batch)), processor, model, "cpu"
                )

            parity = np.concatenate(
                [encode_batch(ref_ids[i : i + 16]) for i in range(0, 160, 16)]
            )
            if np.max(np.abs(parity - reference)) > 1e-5:
                raise ValueError("CPU encoding differs from the 160-image profile")
            for i in range(0, len(ids), 16):
                blocks.append(encode_batch(ids[i : i + 16]))
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
    result = np.concatenate(blocks)
    data._unit_vectors(result, len(ids))
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        image_ids = np.asarray(ids, dtype=np.int64)
        provenance = {
            "backend": data._backend(c),
            "image_ids_sha256": data._array_digest(image_ids),
            "features_sha256": data._array_digest(result),
        }
        np.savez(
            tmp,
            image_ids=image_ids,
            features=result,
            provenance=json.dumps(provenance, sort_keys=True),
        )
        tmp.flush()
        os.link(tmp.name, path)
    return path
