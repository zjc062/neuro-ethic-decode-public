"""Identity-preserving joins for the NSD TRAIN, DEV and shared TEST release."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from ..full import linear
from ..membership import read_image_splits, read_trial_rows


def _input_path(config, key):
    if key in config:
        return config[key]
    old_keys = {
        "image_splits": "split_manifest",
        "trial_rows": "candidate_manifest",
        "target_feature_index": "native_target_manifest",
    }
    if old_keys[key] in config:
        return config[old_keys[key]]
    raise KeyError(key)


def _read(path):
    return json.loads(Path(path).read_text())


def load_config(path):
    """Load the four-participant CPU experiment settings.

    Parameters
    ----------
    path : path-like
        JSON study configuration. Asset paths are relative to the working directory.

    Returns
    -------
    dict
        Subject beta locations, train/dev image assignments, target paths and output directory.
    """
    config = _read(path)
    if config["subjects"] != [1, 2, 5, 7] or config["chunk_rows"] <= 0:
        raise ValueError("Expected subjects 1, 2, 5 and 7 and a positive chunk size")
    return config


def subject_supports(c, subject):
    """Join independent TRAIN and DEV group memberships to physical beta rows.

    Parameters
    ----------
    c : dict
        Study settings with frozen split and trial table paths.
    subject : int
        NSD participant number.

    Returns
    -------
    dict
        TRAIN and DEV supports for the 27,000 nonshared trials. Each image has
        three repetitions and is associated with one split.
    """
    split = read_image_splits(_input_path(c, "image_splits"))["participants"][
        str(subject)
    ]
    candidates = read_trial_rows(_input_path(c, "trial_rows"))[str(subject)]
    lookup = {item["global_trial"]: item for item in candidates}
    if len(lookup) != len(candidates):
        raise ValueError("Duplicate physical trial IDs")
    supports = {}
    for role in ("train", "dev"):
        rows = split[role + "_beta_rows"]
        if any(lookup[row]["split"] != "candidate_train_nonshared" for row in rows):
            raise ValueError("Shared TEST trial in TRAIN or DEV")
        images = [lookup[row]["stimulus"] for row in rows]
        support = linear.support(rows, images, role)
        if set(support["image_ids"]) != set(split[role + "_image_ids"]):
            raise ValueError("Split image IDs disagree with the beta trial table")
        supports[role] = support
    linear.assert_disjoint(supports["train"], supports["dev"])
    if sum(item["rows"] for item in supports.values()) != 27000:
        raise ValueError("Expected all 27,000 nonshared trials")
    return supports


def test_supports(c):
    """Identify the shared TEST gallery and its repetitions for each participant.

    Parameters
    ----------
    c : dict
        CPU study settings.

    Returns
    -------
    dict
        Participant-keyed supports with 3,000 physical TEST rows per participant
        covering the same 1,000 images. All rows and images are disjoint from TRAIN/DEV.
    """
    candidates = read_trial_rows(_input_path(c, "trial_rows"))
    result = {}
    for subject in c["subjects"]:
        rows = sorted(
            (r for r in candidates[str(subject)] if r["split"] == "shared_test"),
            key=lambda r: r["global_trial"],
        )
        support = linear.support(
            [r["global_trial"] for r in rows], [r["stimulus"] for r in rows], "test"
        )
        if support["images"] != 1000 or support["rows"] != 3000:
            raise ValueError("Incomplete shared TEST gallery")
        for other in subject_supports(c, subject).values():
            linear.assert_disjoint(other, support)
        result[str(subject)] = support
    shared = set(result["1"]["image_ids"])
    if any(set(s["image_ids"]) != shared for s in result.values()):
        raise ValueError("Participants have different TEST image sets")
    return result


def load_beta_rows(c, subject, row_ids):
    """Load requested released fMRI trials into a CPU float64 matrix.

    Parameters
    ----------
    c : dict
        Study settings with the participant-specific HDF5 file and dataset.
    subject : int
        NSD participant number.
    row_ids : sequence of int
        Unique zero-based trial indices, in desired output order.

    Returns
    -------
    torch.Tensor
        Trial-by-voxel beta responses in the original ROI column order.
    """
    spec = c["beta_files"][str(subject)]
    rows = np.asarray(row_ids)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or len(np.unique(rows)) != len(rows):
        raise ValueError("Expected distinct integer beta row indices")
    with h5py.File(spec["path"], "r") as file:
        dataset = file[spec["dataset"]]
        if (
            list(dataset.shape) != spec["shape"]
            or not len(rows)
            or rows.min() < 0
            or rows.max() >= len(dataset)
        ):
            raise ValueError("Invalid beta release dimensions or row indices")
        values = torch.empty((len(rows), dataset.shape[1]), dtype=torch.float64)
        order = np.argsort(rows)
        for i in range(0, len(rows), c["chunk_rows"]):
            positions = order[i : i + c["chunk_rows"]]
            values[positions] = torch.from_numpy(dataset[rows[positions]]).double()
    return linear._matrix(values, "release beta rows")


def _backend(c):
    import platform
    from importlib.metadata import version

    return {
        "encoder": c["encoder"],
        "revision": c["revision"],
        "device": "cpu",
        "precision": "float32",
        "batch_images": 16,
        "torch_threads": 1,
        "deterministic_algorithms": True,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pillow": version("Pillow"),
        "transformers": version("transformers"),
        "machine_architecture": platform.machine(),
        "MKL": torch.backends.mkl.is_available(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }


def _array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _native_contract(c):
    path = Path(_input_path(c, "target_feature_index"))
    if (
        _file_sha(path)
        != "bc4bf72eaeddb0055fa9f2caff67cf0a2971bbec19963cb130c1626dddac0960"
    ):
        raise ValueError("Expected the original CPU target feature index")
    native = _read(path)
    if (
        native["encoder"]["model"] != c["encoder"]
        or native["encoder"]["revision"] != c["revision"]
        or native["parity"]["status"] != "passed_all160"
        or not native["all_targets_same_CPU_backend"]
    ):
        raise ValueError("Native targets differ from the expected CPU encoder")
    return native


def target_identity(c):
    """Return the frozen target-bank identity used by every fitted head."""
    root = Path(c["feature_shards"])
    if root.is_file():
        return _file_sha(root)
    return _file_sha(_input_path(c, "target_feature_index"))


def training_targets(c, image_ids):
    """Look up frozen CLIP ViT-B/32 targets by nonshared stimulus ID.

    Parameters
    ----------
    c : dict
        Study settings. The source may be a compact NPZ or a directory of native
        feature shards with ``receipt.json`` and ``values.npy`` per shard.
    image_ids : sequence of int
        Image IDs in the order required for the split.

    Returns
    -------
    torch.Tensor
        CPU float64 matrix of shape (requested images, 512) containing unit
        vectors computed by the original CPU image encoder.
    """
    root = Path(c["feature_shards"])
    requested = list(image_ids)
    if root.is_file():
        with np.load(root, allow_pickle=False) as saved:
            image_ids_array = saved["image_ids"]
            features = saved["features"]
            metadata = json.loads(str(saved["provenance"].item()))
            if (
                metadata["backend"] != _backend(c)
                or metadata["image_ids_sha256"] != _array_digest(image_ids_array)
                or metadata["features_sha256"] != _array_digest(features)
                or image_ids_array.dtype != np.int64
                or len(image_ids_array) != 36000
            ):
                raise ValueError("Compact target identity or CPU encoder backend differs")
            ids = image_ids_array.tolist()
        if len(set(ids)) != len(ids) or features.shape != (len(ids), 512):
            raise ValueError("Duplicate image IDs or invalid feature dimensions")
        index = {image: row for row, image in enumerate(ids)}
        selected = features[[index[image] for image in requested]]
    else:
        feature_index = _native_contract(c)
        lookup = {}
        wanted = set(requested)
        all_ids = set()
        for item in feature_index["feature_files"]:
            shard = root / Path(item["path"]).parent.name
            info = _read(shard / "receipt.json")
            ids = info["image_ids"]
            payload = dict(
                source=info["source"],
                image_ids=ids,
                kind="features",
                contract=info["encoder"],
            )
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if (
                info["kind"] != "features"
                or info["encoder"] != feature_index["encoder"]
                or info["identity"] != shard.name
                or digest != shard.name
                or info["provenance"]["backend_identity"]
                != feature_index["backend_identity"]
                or info["sha256"] != item["sha256"]
                or info["shape"] != [len(ids), 512]
                or info["dtype"] != "float32"
                or len(set(ids)) != len(ids)
                or all_ids.intersection(ids)
            ):
                raise ValueError(
                    "Native CPU shard provenance differs from the target feature index"
                )
            all_ids.update(ids)
            rows = [(i, image) for i, image in enumerate(ids) if image in wanted]
            if rows:
                feature_file = shard / "values.npy"
                if _file_sha(feature_file) != item["sha256"]:
                    raise ValueError("Native feature file no longer matches its receipt")
                values = np.load(feature_file, mmap_mode="r", allow_pickle=False)
                if values.shape != (len(ids), 512) or values.dtype != np.float32:
                    raise ValueError("Incorrect native feature shard dimensions or dtype")
                for i, image in rows:
                    lookup[image] = values[i].copy()
        if len(all_ids) != 36000 or all_ids != set(feature_index["image_ids"]):
            raise ValueError("Native CPU target bank has incomplete stimulus coverage")
        selected = np.stack([lookup[i] for i in requested])
    return _unit_vectors(selected, len(requested))


def _unit_vectors(values, count):
    vectors = torch.as_tensor(values)
    if (
        vectors.dtype != torch.float32
        or vectors.shape != (count, 512)
        or not torch.isfinite(vectors).all()
        or (vectors.norm(dim=1) - 1).abs().max() > 1e-5
    ):
        raise ValueError("Expected unit-normalized float32 B32 image targets")
    return vectors.double()


def test_targets(c, test_target_file=None, *, output):
    """Encode the official TEST pixels, or read their recovered target bundle.

    Parameters
    ----------
    c : dict
        CPU encoder, released RGB tensor, and ordered TEST image ID paths.
    test_target_file : path-like, optional
        Frozen target tensor archive containing image_ids and float32 features.
        A caller must freeze all participants' models before requesting TEST data.
    output : path-like
        Destination for newly encoded targets, relative to the evaluation staging directory.

    Returns
    -------
    tuple
        Original list of 1,000 stimulus IDs and corresponding float64 (1000,512)
        unit vectors. Each feature uses CLIP image projection and L2 normalization.
    """
    ids = np.load(c["test_image_ids"], allow_pickle=False).tolist()
    if len(ids) != 1000 or len(set(ids)) != 1000 or any(type(i) is not int for i in ids):
        raise ValueError("Expected 1,000 distinct TEST image IDs")
    output = Path(output)
    if test_target_file is not None:
        bundle = torch.load(test_target_file, map_location="cpu", weights_only=True)
        if list(bundle["image_ids"]) != ids:
            raise ValueError(
                "Frozen TEST feature order differs from released pixel order"
            )
        return ids, _unit_vectors(bundle["features"], len(ids))

    import torch.nn.functional as F
    from transformers import AutoProcessor, CLIPModel

    kwargs = {
        "revision": c["revision"],
        "cache_dir": c["clip_cache"],
        "local_files_only": True,
    }
    processor = AutoProcessor.from_pretrained(c["encoder"], use_fast=False, **kwargs)
    model = CLIPModel.from_pretrained(c["encoder"], **kwargs).float().cpu().eval()
    pixels = torch.load(
        c["test_images"], map_location="cpu", mmap=True, weights_only=True
    )
    if pixels.ndim != 4 or pixels.shape[:2] != (1000, 3):
        raise ValueError("Expected released 1,000 RGB TEST images in NCHW order")
    values = []
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.inference_mode():
            for start in range(0, len(ids), 16):
                x = pixels[start : start + 16].float()
                if not torch.isfinite(x).all() or x.min() < -0.001 or x.max() > 1.001:
                    raise ValueError("Invalid released RGB range")
                x = F.interpolate(
                    x,
                    size=(224, 224),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp(0, 1)
                x = processor(images=list(x), return_tensors="pt", do_rescale=False)[
                    "pixel_values"
                ]
                raw = model.get_image_features(pixel_values=x)
                features = raw if isinstance(raw, torch.Tensor) else raw.pooler_output
                values.append(F.normalize(features, dim=-1))
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
    raw = torch.cat(values)
    result = _unit_vectors(raw, len(ids))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".pt") as temp:
        torch.save({"image_ids": ids, "features": raw}, temp)
        temp.flush()
        with open(temp.name, "rb") as stream:
            os.fsync(stream.fileno())
        # Keep the temporary file's name until its context exits.
        target = Path(temp.name + ".complete")
        os.link(temp.name, target)
        os.replace(target, output)
    return ids, result
