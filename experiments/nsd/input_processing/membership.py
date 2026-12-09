"""Join NSD beta rows to MindEye2 behavior shards and split by stimulus identity."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from ...artifact_paths import renamed_path
from .assignments import membership_settings, subject_assignments


def read_trial_rows(path):
    """Read the image ID, session and split for each beta row."""
    path = renamed_path(path, "trial_rows.json", "candidate_row_manifest.json")
    return json.loads(path.read_text())


def read_image_splits(path):
    """Read the fixed image and beta-row assignments for training and development."""
    path = renamed_path(path, "image_splits.json", "frozen_split_manifest.json")
    return json.loads(path.read_text())


def write_json(path, data):
    """Replace a JSON artifact atomically after serializing it.

    Parameters
    ----------
    path : str or Path
        Destination JSON filename.
    data : object
        JSON-compatible values to write.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def read_behavior(path, subject, session=None):
    """Read native image and beta-row identities from NSD behavior records.

    Parameters
    ----------
    path : str or Path
        One uncompressed WebDataset behavior tar.
    subject : int
        One-based participant number.
    session : int or None
        One-based training session. For the new_test archive, pass None.

    Returns
    -------
    list of dict
        Subject, session, stimulus, member name and zero-based global_trial, sorted by trial.
    """
    records = []
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            if not member.name.endswith(".behav.npy"):
                continue
            if not member.isfile() or member.size > 4096:
                raise ValueError(f"Invalid behavior array in {path}")
            with archive.extractfile(member) as stream:
                array = np.load(io.BytesIO(stream.read()), allow_pickle=False)
            if array.shape != (1, 17):
                raise ValueError(f"Unexpected behavior shape in {member.name}")
            if session is None and array[0, 16] != 1:
                raise ValueError("The shared TEST flag must be set for all new_test rows")
            identity = array[0, [0, 1, 2, 5]]
            if (
                not np.isfinite(identity).all()
                or not np.equal(identity, np.floor(identity)).all()
            ):
                raise ValueError("Noninteger behavior identity")
            image, person, observed_session, trial = map(int, identity)
            if person != subject or observed_session != trial // 750 + 1:
                raise ValueError(
                    "Wrong participant or inconsistent session/trial identity"
                )
            if session is not None and session != observed_session:
                raise ValueError(f"Unexpected session in {member.name}")
            records.append(
                dict(
                    subject=subject,
                    global_trial=trial,
                    stimulus=image,
                    session=observed_session,
                    member=member.name,
                )
            )
    return sorted(records, key=lambda row: row["global_trial"])


def candidate_rows(indices, shared, test_records):
    """Resolve the compact stimulus index against released shared TEST metadata.

    Parameters
    ----------
    indices : ndarray of shape (30000,)
        Stimulus IDs in the compact subject index, in beta-row order.
    shared : ndarray of shape (1000,)
        Sorted zero-based shared stimulus IDs.
    test_records : list of dict
        Native shared TEST behavior records for the same participant.

    Returns
    -------
    list of dict
        One record per beta row, with its native stimulus, session and candidate split.
    """
    if (
        indices.shape != (30000,)
        or not np.isfinite(indices).all()
        or not np.equal(indices, np.floor(indices)).all()
    ):
        raise ValueError("Expected 30,000 integer native beta-row image indices")
    rows = np.array([r["global_trial"] for r in test_records], dtype=int)
    images = np.array([r["stimulus"] for r in test_records], dtype=int)
    if (
        len(np.unique(rows)) != 3000
        or len(rows) != 3000
        or (rows < 0).any()
        or (rows >= len(indices)).any()
    ):
        raise ValueError("Shared test must contain 3,000 distinct native beta rows")
    unique, counts = np.unique(images, return_counts=True)
    if not np.array_equal(unique, shared) or not np.all(counts == 3):
        raise ValueError(
            "Shared test must contain three repeats for each of 1,000 stimuli"
        )
    offsets = [
        offset for offset in (0, 1) if np.array_equal(indices[rows] - offset, images)
    ]
    if len(offsets) != 1:
        raise ValueError("Compact stimulus index disagrees with official behavior rows")
    normalized = indices.astype(np.int64) - offsets[0]
    if normalized.min() < 0 or normalized.max() >= 73000:
        raise ValueError("Stimulus index outside the released image collection")
    is_test = np.isin(normalized, shared)
    if not np.array_equal(np.flatnonzero(is_test), np.sort(rows)):
        raise ValueError(
            "TEST membership differs between compact index and official behavior"
        )
    return [
        dict(
            global_trial=i,
            stimulus=int(image),
            session=i // 750 + 1,
            split="shared_test" if is_test[i] else "candidate_train_nonshared",
        )
        for i, image in enumerate(normalized)
    ]


def validate_session(records, expected, session):
    """Compare the per-session native TRAIN row membership to the compact index.

    Parameters
    ----------
    records : list of dict
        Session behavior records sorted by global_trial.
    expected : list of dict
        Trial-indexed candidate rows for this participant.
    session : int
        One-based NSD session.
    """
    observed = [(r["global_trial"], r["stimulus"], r["session"]) for r in records]
    wanted = [
        (r["global_trial"], r["stimulus"], session)
        for r in expected
        if r["session"] == session and r["split"] == "candidate_train_nonshared"
    ]
    if observed != wanted:
        raise ValueError(
            f"Native TRAIN row/image membership differs in session {session}"
        )


def read_pixels(dataset, image):
    """Read one unit-range RGB stimulus from the local MindEye2 release.

    Parameters
    ----------
    dataset : h5py.Dataset
        Native float16 image dataset of shape (73000, 3, 224, 224).
    image : int
        Zero-based stimulus ID.

    Returns
    -------
    ndarray of shape (3, 224, 224)
        Float16 pixel values in the interval [0, 1].
    """
    if dataset.shape != (73000, 3, 224, 224) or dataset.dtype != np.float16:
        raise ValueError("Expected released float16 73k RGB image HDF5")
    value = dataset[image]
    if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError(f"Invalid released image pixels for index {image}")
    return value


def prepare_initial(release, index_file, shared_file, output, config_path=None):
    """Build candidate rows, verify first-session TRAIN trials and save one image per subject.

    Parameters
    ----------
    release : str or Path
        Root of the local MindEye2 release with wds/ and image and beta HDF5 assets.
    index_file : str or Path
        COCO_73k_subj_indices.hdf5 containing subj01, subj02, subj05 and subj07.
    shared_file : str or Path
        shared1000.npy indicator vector of length 73000.
    output : str or Path
        Directory containing the NSD membership artifacts and derived arrays.
    """
    config = membership_settings(config_path)
    release, output = Path(release), Path(output)
    shared = np.load(shared_file, allow_pickle=False)
    if (
        shared.shape != (73000,)
        or not np.isin(shared, (0, 1)).all()
        or np.count_nonzero(shared) != config["test_target_count"]
    ):
        raise ValueError("Incorrect held-out image count in the shared indicator file")
    test_ids = np.flatnonzero(shared)
    candidates = {}
    with (
        h5py.File(index_file) as compact,
        h5py.File(release / "coco_images_224_float16.hdf5") as pixels,
    ):
        for subject in config["subjects"]:
            name = f"subj{subject:02d}"
            behavior = release / "wds" / name
            test = read_behavior(behavior / "new_test" / "0.tar", subject)
            rows = candidate_rows(compact[name][:], test_ids, test)
            first = read_behavior(behavior / "train" / "0.tar", subject, 1)
            validate_session(first, rows, 1)
            write_json(output / f"{name}_first_session_native_train.json", first)
            image = first[0]["stimulus"]
            np.save(
                output / f"{name}_first_train_image.npy",
                read_pixels(pixels["images"], image),
            )
            candidates[str(subject)] = rows
    write_json(output / "trial_rows.json", candidates)


def complete_membership(release, output, config_path=None):
    """Match all 40 TRAIN shards per participant and write the 9,000 three-repeat groups.

    Parameters
    ----------
    release : str or Path
        Root of the local MindEye2 release with wds/ and image and beta HDF5 assets.
    output : str or Path
        Directory containing the NSD membership artifacts and derived arrays.
    """
    config = membership_settings(config_path)
    release, output = Path(release), Path(output)
    candidates = read_trial_rows(output / "trial_rows.json")
    for subject in config["subjects"]:
        name = f"subj{subject:02d}"
        expected = candidates[str(subject)]
        rows = json.loads(
            (output / f"{name}_first_session_native_train.json").read_text()
        )
        validate_session(rows, expected, 1)
        for shard in range(1, 40):
            records = read_behavior(
                release / "wds" / name / "train" / f"{shard}.tar", subject, shard + 1
            )
            validate_session(records, expected, shard + 1)
            rows.extend(records)
        groups = {}
        for row in rows:
            groups.setdefault(row["stimulus"], []).append(row["global_trial"])
        if groups.keys() != subject_assignments(
            config["image_assignments"], subject
        ).keys() or any(
            len(group) != config["trials_per_image"] for group in groups.values()
        ):
            raise ValueError(
                "Native training image count or trial repeats differ from the study settings"
            )
        write_json(output / f"{name}_native_train_rows.json", rows)
        write_json(output / f"{name}_native_train_groups.json", groups)


def split_groups(groups, shared_test, assignments, repeats):
    """Keep the three repetitions of each native TRAIN stimulus together.

    Parameters
    ----------
    groups : dict
        Stimulus ID to its three zero-based beta-row indices.
    shared_test : set of int
        The shared TEST image IDs, excluded from both partitions.
    assignments : dict
        The configured training and development assignment for each image.

    Returns
    -------
    dict
        Sorted image IDs and beta rows for the independent TRAIN and DEV partitions.
    """
    train, dev, seen_rows = [], [], set()
    normalized = {}
    for key, rows in groups.items():
        image = int(key)
        if str(image) != str(key) or image in shared_test or image in normalized:
            raise RuntimeError(
                "Invalid, duplicated or shared TEST stimulus in native TRAIN"
            )
        if (
            len(rows) != repeats
            or len(set(rows)) != repeats
            or any(not isinstance(x, int) for x in rows)
        ):
            raise RuntimeError(
                "Unexpected number of distinct native repetition identities"
            )
        if seen_rows.intersection(rows):
            raise RuntimeError("A native beta row belongs to multiple stimuli")
        seen_rows.update(rows)
        normalized[image] = list(rows)
        if image not in assignments:
            raise ValueError(f"Missing partition for native stimulus {image}")
        (dev if assignments[image].partition == "dev" else train).append(image)
    if normalized.keys() != assignments.keys():
        raise ValueError("Assignment table must cover exactly the native training images")
    train, dev = sorted(train), sorted(dev)
    if not train or not dev or set(train).intersection(dev):
        raise RuntimeError("Empty or overlapping TRAIN/DEV stimulus partition")
    train_rows = sorted(row for image in train for row in normalized[image])
    dev_rows = sorted(row for image in dev for row in normalized[image])
    if set(train_rows).intersection(dev_rows) or set(train_rows + dev_rows) != seen_rows:
        raise RuntimeError("Native repetitions crossed TRAIN/DEV boundary")
    return {
        "train_image_ids": train,
        "dev_image_ids": dev,
        "train_beta_rows": train_rows,
        "dev_beta_rows": dev_rows,
    }


def select_profile(assignments, train_count, dev_count):
    """Read the ordered pixel-profile images recorded for the study."""
    selected = sorted(
        (profile, image, partition)
        for image, (partition, _, profile) in assignments.items()
        if profile is not None
    )
    if [partition for _, _, partition in selected] != ["train"] * train_count + [
        "dev"
    ] * dev_count:
        raise ValueError("Pixel-profile assignment differs from the configured cohort")
    return [{"image_id": image, "role": partition} for _, image, partition in selected]


def prepare_profile(release, output, config_path=None):
    """Save independent stimulus groups followed by the 160 subject-1 RGB targets.

    Parameters
    ----------
    release : str or Path
        Root of the local MindEye2 release with wds/ and image and beta HDF5 assets.
    output : str or Path
        Directory containing the NSD membership artifacts and derived arrays.
    """
    config = membership_settings(config_path)
    output = Path(output)
    candidates = read_trial_rows(output / "trial_rows.json")
    shared = {
        r["stimulus"]
        for rows in candidates.values()
        for r in rows
        if r["split"] == "shared_test"
    }
    if len(shared) != config["test_target_count"]:
        raise ValueError("Shared test gallery differs from the configured size")
    participants = {}
    profile = config["development_profile"]
    if profile["subject"] not in config["subjects"]:
        raise ValueError("The configured pixel-profile participant is absent")
    for subject in config["subjects"]:
        groups = json.loads(
            (output / f"subj{subject:02d}_native_train_groups.json").read_text()
        )
        assignments = subject_assignments(config["image_assignments"], subject)
        partition = split_groups(groups, shared, assignments, config["trials_per_image"])
        expected = {
            r["global_trial"]
            for r in candidates[str(subject)]
            if r["split"] == "candidate_train_nonshared"
        }
        if set(partition["train_beta_rows"] + partition["dev_beta_rows"]) != expected:
            raise ValueError("Split must exhaust native TRAIN membership")
        participants[str(subject)] = partition
        if subject == profile["subject"]:
            selected = select_profile(
                assignments, profile["train_images"], profile["development_images"]
            )
            for row in selected:
                row.update(subject=subject, beta_rows=groups[str(row["image_id"])])
    write_json(
        output / "image_splits.json",
        dict(
            participants=participants,
            image_assignments=config["image_assignments"],
            shared_test_excluded_ids=sorted(shared),
        ),
    )
    write_json(output / "frozen_pixel_profile.json", dict(selected=selected))
    with h5py.File(Path(release) / "coco_images_224_float16.hdf5") as handle:
        pixels = np.stack(
            [read_pixels(handle["images"], row["image_id"]) for row in selected]
        )
    np.savez(
        output / "profile_pixels.npz",
        images=pixels,
        image_ids=[r["image_id"] for r in selected],
    )
