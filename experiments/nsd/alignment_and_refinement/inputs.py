"""Select the original shared image identities and read each donor's native test betas."""

import io
import os
import tarfile
import tempfile
from pathlib import Path

import h5py
import numpy as np

from . import DEFAULT_CONFIG, load_settings


def trial_rows(tar, subject, expected_trials):
    """Read the held-out behavior records in native archive order.

    Parameters
    ----------
    tar : path-like
        Participant's released new-test WebDataset archive.
    subject : int
        One-based NSD participant number.

    Returns
    -------
    list of dict
        Stimulus ID and global beta row for each of the 3,000 trials.
    """
    rows = []
    with tarfile.open(tar, "r") as archive:
        for member in archive:
            if member.name.endswith(".behav.npy"):
                arr = np.load(
                    io.BytesIO(archive.extractfile(member).read()), allow_pickle=False
                )
                if arr.ndim != 2 or arr.shape[0] != 1 or arr.shape[1] < 17:
                    raise RuntimeError(
                        f"Unexpected native behavior shape {arr.shape}: {member.name}"
                    )
                if arr[0, 1] != subject or arr[0, 16] != 1:
                    raise ValueError(
                        f"Expected participant {subject} and a shared test trial in {member.name}"
                    )
                if (
                    not np.isfinite(arr[0, [0, 5]]).all()
                    or not np.equal(arr[0, [0, 5]], np.floor(arr[0, [0, 5]])).all()
                ):
                    raise RuntimeError(
                        f"Noninteger native stimulus/global-trial identity: {member.name}"
                    )
                rows.append(
                    dict(
                        member=member.name,
                        stimulus=int(arr[0, 0]),
                        global_trial=int(arr[0, 5]),
                        native_behavior=arr[0].tolist(),
                    )
                )
    if (
        len(rows) != expected_trials
        or len({r["global_trial"] for r in rows}) != expected_trials
    ):
        raise RuntimeError(f"Expected {expected_trials} unique native test trials")
    return rows


def read_plan(gallery_ids, config=DEFAULT_CONFIG):
    """Read the ordered 1,000-image gallery and select its 64 test recipients.

    Parameters
    ----------
    gallery_ids : path-like
        Integer NPY vector containing the released gallery order.

    Returns
    -------
    gallery, selected : list of int
        Full gallery and recipient order used to assign cyclic mismatch donors.
    """
    ids = np.load(gallery_ids, allow_pickle=False)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("Expected an ordered integer vector of shared NSD IDs")
    gallery = ids.tolist()
    settings = load_settings(config)
    selected = settings["selected_image_ids"]
    if len(gallery) != settings["gallery_size"] or len(set(gallery)) != len(gallery):
        raise ValueError("Unexpected gallery size or duplicate image IDs")
    if (
        len(selected) < 2
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(gallery)
    ):
        raise ValueError(
            "Selected recipients must be distinct images from the supplied gallery"
        )
    return gallery, selected


def prepare(assets, gallery_ids, output_dir, config=DEFAULT_CONFIG):
    """Save three test betas per selected image in released repeat order.

    Parameters
    ----------
    assets : path-like
        MindEye2 release directory containing the beta HDF5 and behavior archives.
    gallery_ids : path-like
        NPY vector of the 1,000 shared image IDs in evaluation order.
    output_dir : path-like
        Directory for per-participant NPZ files containing the native
        float32 beta array (64 images, 3 repeats, participant-specific voxels),
        selected IDs and full gallery order.
    """
    assets, out = Path(assets), Path(output_dir)
    settings = load_settings(config)
    gallery, selected = read_plan(gallery_ids, config)
    for subject in settings["subjects"]:
        records = trial_rows(
            assets / settings["behavior_archive"].format(subject=subject),
            subject,
            len(gallery) * 3,
        )
        by_image = {image: [] for image in gallery}
        for row in records:
            by_image[row["stimulus"]].append(row["global_trial"])
        if any(len(indices) != 3 for indices in by_image.values()):
            raise ValueError(
                "Each of the 1,000 images must have three native test trials"
            )
        with h5py.File(
            assets / settings["beta_file"].format(subject=subject), "r"
        ) as file:
            betas = file["betas"]
            if betas.ndim != 2 or any(
                i < 0 or i >= len(betas) for ids in by_image.values() for i in ids
            ):
                raise ValueError("Invalid native test trial indices")
            selected_betas = np.stack(
                [
                    np.stack([betas[index] for index in by_image[image]])
                    for image in selected
                ]
            ).astype(np.float32, copy=False)
        if not np.isfinite(selected_betas).all():
            raise ValueError("Nonfinite test betas")
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as temp:
            np.savez(
                temp, gallery_ids=gallery, selected_ids=selected, betas=selected_betas
            )
        os.replace(temp.name, out / f"subj{subject:02d}_betas.npz")
