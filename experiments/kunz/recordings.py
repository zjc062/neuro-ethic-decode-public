"""Read Kunz intracortical recordings and fit the equal-prior diagonal classifier."""

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from neuralfetch.studies.kunz2025 import (
    ARCHIVE_BYTES,
    DRYAD_FILE,
    PARTICIPANTS,
    KunzParticipant,
    download_archive,
    recording_member,
)

SETTINGS_DIR = Path(__file__).resolve().parents[2] / "settings" / "configs" / "kunz"


def load_settings(path):
    """Read the settings for one Kunz analysis."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "ARCHIVE_BYTES",
    "DRYAD_FILE",
    "PARTICIPANTS",
    "KunzParticipant",
    "diagonal_lda",
    "download_archive",
    "load_recording",
    "recording_member",
]


def load_recording(
    archive: str | Path, participant: KunzParticipant, *, fields=None
) -> dict:
    """Read the release's interleaved-behavior MATLAB recording for one session.

    Parameters
    ----------
    archive : str or Path
        Path to the Kunz interleavedVerbalBehaviors.zip dataset.
    participant : KunzParticipant
        Session recipe used to select a member in the archive.
    fields : sequence of str, optional
        MATLAB variable names to load. The default reads all variables.

    Returns
    -------
    dict
        MATLAB fields with singleton dimensions squeezed. The binned neural
        matrices have shape (recording bins, channels per stream).
    """
    with ZipFile(archive) as source:
        return loadmat(
            BytesIO(source.read(recording_member(participant))),
            squeeze_me=True,
            variable_names=fields,
        )


def diagonal_lda(x_train, y_train, x_test):
    """Predict classes with equal-prior diagonal linear discriminant analysis.

    Parameters
    ----------
    x_train, x_test : numpy.ndarray
        Training and test matrices with features in the same order on axis 1.
    y_train : numpy.ndarray
        One class label per training row.

    Returns
    -------
    prediction : numpy.ndarray
        Predicted label for each test row.
    removed : int
        Number of features with zero mean within-class population variance.
        Each class contributes equally to the variance estimate.
    """
    labels = np.unique(y_train)
    means = np.stack([x_train[y_train == label].mean(0) for label in labels])
    variance = np.mean(
        [x_train[y_train == label].var(axis=0, ddof=0) for label in labels], axis=0
    )
    keep = variance > 0
    if not keep.any():
        raise ValueError("All within-class feature variances are zero")
    means = means[:, keep]
    variance = variance[keep]
    scores = x_test[:, keep] @ (means / variance).T - 0.5 * (means**2 / variance).sum(1)
    return labels[scores.argmax(1)], int((~keep).sum())
