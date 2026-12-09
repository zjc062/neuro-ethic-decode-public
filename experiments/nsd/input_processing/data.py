"""Identity-preserving joins for the NSD TRAIN, DEV and shared TEST release."""

import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from . import linear
from .membership import read_image_splits, read_trial_rows

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3] / "settings/configs/nsd/input_processing.json"
)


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
    # Older local study configurations predate the explicit CPU protocol fields.
    protocol_keys = (
        "encoder_threads",
        "encoder_batch_images",
        "test_target_count",
        "training_target_count",
        "trials_per_image",
        "profile_target_count",
        "profile_atol",
        "gallery_tie_tolerance",
        "fit_threads",
    )
    missing = [
        key
        for key in (
            *protocol_keys,
            "cpu_profile",
            "development_profile",
            "spatial_smoothing",
            "ridge_alphas",
            "image_assignments",
        )
        if key not in config
    ]
    if missing:
        defaults = _read(DEFAULT_CONFIG)
        config.update({key: defaults[key] for key in missing})
    subjects = config["subjects"]
    if (
        not subjects
        or len(set(subjects)) != len(subjects)
        or any(str(s) not in config["beta_files"] for s in subjects)
        or any(config[key] <= 0 for key in (*protocol_keys, "chunk_rows"))
    ):
        raise ValueError(
            "Expected distinct participants with beta files and positive CPU protocol settings"
        )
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
        support = linear.support(rows, images, role, repeats=c["trials_per_image"])
        if set(support["image_ids"]) != set(split[role + "_image_ids"]):
            raise ValueError("Split image IDs disagree with the beta trial table")
        supports[role] = support
    linear.assert_disjoint(supports["train"], supports["dev"])
    shared_trials = c["test_target_count"] * c["trials_per_image"]
    expected = c["beta_files"][str(subject)]["shape"][0] - shared_trials
    if sum(item["rows"] for item in supports.values()) != expected:
        raise ValueError(f"Expected all {expected} nonshared trials")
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
            [r["global_trial"] for r in rows],
            [r["stimulus"] for r in rows],
            "test",
            repeats=c["trials_per_image"],
        )
        if support["images"] != c["test_target_count"]:
            raise ValueError("Incomplete shared TEST gallery")
        for other in subject_supports(c, subject).values():
            linear.assert_disjoint(other, support)
        result[str(subject)] = support
    shared = set(next(iter(result.values()))["image_ids"])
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
        **({"revision": c["revision"]} if c.get("revision") else {}),
        "device": "cpu",
        "precision": "float32",
        "batch_images": c["encoder_batch_images"],
        "torch_threads": c["encoder_threads"],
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


def _native_contract(c):
    native = _read(_input_path(c, "target_feature_index"))
    count = c["training_target_count"]
    if (
        native["encoder"]["model"] != c["encoder"]
        or (c.get("revision") and native["encoder"].get("revision") != c["revision"])
        or native["parity"]["status"] != f"passed_all{c['profile_target_count']}"
        or not native["all_targets_same_CPU_backend"]
        or native["feature_shape"] != [count, 512]
        or native["dtype"] != "float32"
        or len(native["image_ids"]) != count
        or len(set(native["image_ids"])) != count
    ):
        raise ValueError(
            "Native targets differ from the configured CPU encoder or stimulus set"
        )
    return native


def target_identity(c):
    """Observe changes to the training target bank during a single fit."""
    path = Path(c["feature_shards"])
    if not path.is_file():
        path = Path(_input_path(c, "target_feature_index"))
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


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
    reference_ids = []
    if "profile_selection" in c and "profile_targets" in c:
        selection = Path(c["profile_selection"])
        profile = Path(c["profile_targets"])
        if selection.is_file() and profile.is_file():
            reference_ids = [row["image_id"] for row in _read(selection)["selected"]]
            reference = np.load(profile, allow_pickle=False)
            if (
                len(reference_ids) != c["profile_target_count"]
                or len(set(reference_ids)) != len(reference_ids)
                or reference.shape != (len(reference_ids), 512)
                or not np.isfinite(reference).all()
            ):
                raise ValueError(
                    "Invalid stimulus IDs or vectors in the CPU encoder reference"
                )
    needed = requested + reference_ids
    if root.is_file():
        with np.load(root, allow_pickle=False) as saved:
            image_ids_array = saved["image_ids"]
            features = saved["features"]
            metadata = json.loads(str(saved["provenance"].item()))
            if (
                any(
                    metadata["backend"].get(key) != value
                    for key, value in _backend(c).items()
                )
                or image_ids_array.dtype != np.int64
                or image_ids_array.shape != (c["training_target_count"],)
            ):
                raise ValueError("Compact target identity or CPU encoder backend differs")
            ids = image_ids_array.tolist()
        if len(set(ids)) != len(ids) or features.shape != (len(ids), 512):
            raise ValueError("Duplicate image IDs or invalid feature dimensions")
        index = {image: row for row, image in enumerate(ids)}
        selected = features[[index[image] for image in needed]]
    else:
        feature_index = _native_contract(c)
        lookup = {}
        wanted = set(needed)
        all_ids = set()
        for item in feature_index["feature_files"]:
            shard = root / Path(item["path"]).parent.name
            info = _read(shard / "receipt.json")
            ids = info["image_ids"]
            if (
                info["kind"] != "features"
                or info["encoder"] != feature_index["encoder"]
                or info["provenance"].get("all_targets_same_CPU_backend") is False
                or info["provenance"].get("backend_identity")
                != feature_index.get("backend_identity")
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
                values = np.load(feature_file, mmap_mode="r", allow_pickle=False)
                if values.shape != (len(ids), 512) or values.dtype != np.float32:
                    raise ValueError("Incorrect native feature shard dimensions or dtype")
                for i, image in rows:
                    lookup[image] = values[i].copy()
        if all_ids != set(feature_index["image_ids"]):
            raise ValueError("Native CPU target bank has incomplete stimulus coverage")
        selected = np.stack([lookup[i] for i in needed])
    if reference_ids and not np.allclose(
        selected[len(requested) :], reference, rtol=0, atol=c["profile_atol"]
    ):
        raise ValueError("Cached target features differ from the CPU encoder reference")
    return _unit_vectors(selected[: len(requested)], len(requested))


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
    if (
        len(ids) != c["test_target_count"]
        or len(set(ids)) != len(ids)
        or any(type(i) is not int for i in ids)
    ):
        raise ValueError(
            "Unexpected size or duplicate/non-integer IDs in the TEST stimulus set"
        )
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
        "revision": c.get("revision"),
        "cache_dir": c["clip_cache"],
        "local_files_only": True,
    }
    processor = AutoProcessor.from_pretrained(c["encoder"], use_fast=False, **kwargs)
    model = CLIPModel.from_pretrained(c["encoder"], **kwargs).float().cpu().eval()
    pixels = torch.load(
        c["test_images"], map_location="cpu", mmap=True, weights_only=True
    )
    if pixels.ndim != 4 or pixels.shape[:2] != (len(ids), 3):
        raise ValueError("Expected one RGB TEST image in NCHW order for each stimulus ID")
    values = []
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(c["encoder_threads"])
        torch.use_deterministic_algorithms(True)
        with torch.inference_mode():
            batch_images = c["encoder_batch_images"]
            for start in range(0, len(ids), batch_images):
                x = pixels[start : start + batch_images].float()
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
