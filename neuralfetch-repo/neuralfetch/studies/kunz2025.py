"""Acquisition and recording metadata for the Kunz interleaved verbal behavior release."""

import os
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


@dataclass(frozen=True)
class KunzParticipant:
    """Released recording and electrode recipe for one participant.

    Attributes
    ----------
    id, session : str
        Participant code and date-stamped MATLAB session identifier.
    width : int
        Gaussian kernel width in source bins for the released offline classifier.
    channel_ranges_matlab : tuple of (int, int)
        Inclusive, one-based ranges on the concatenated threshold-crossing and
        spike-power columns.
    imagined_codes, attempted_codes : tuple of int
        Seven source cue codes each, ordered by word. The recording's cue
        descriptors specify the actual instruction for that participant.
    """

    id: str
    session: str
    width: int
    channel_ranges_matlab: tuple[tuple[int, int], ...]
    imagined_codes: tuple[int, ...]
    attempted_codes: tuple[int, ...]


# Cue and channel numbers are one-based in the released MATLAB recordings.
PARTICIPANTS = (
    KunzParticipant(
        "T12",
        "t12.2024.04.11",
        3,
        ((1, 64), (129, 192)),
        tuple(range(4, 23, 3)),
        tuple(range(3, 22, 3)),
    ),
    KunzParticipant(
        "T15",
        "t15.2024.06.14",
        6,
        ((1, 64), (257, 320), (129, 192), (385, 448)),
        tuple(range(3, 22, 3)),
        tuple(range(2, 21, 3)),
    ),
    KunzParticipant(
        "T16",
        "t16.2024.07.17",
        3,
        ((65, 128), (321, 384)),
        tuple(range(2, 21, 3)),
        tuple(range(3, 22, 3)),
    ),
    KunzParticipant(
        "T17",
        "t17.2024.12.09",
        6,
        ((1, 128), (257, 384)),
        tuple(range(3, 22, 3)),
        tuple(range(2, 21, 3)),
    ),
)

ARCHIVE_BYTES = 777_419_058
DRYAD_FILE = "https://datadryad.org/api/v2/files/4203846/download"


def recording_member(person):
    """Return the original raw MATLAB member for one participant."""
    return (
        f"interleavedVerbalBehaviors/{person.session}_interleavedVerbalBehaviors_raw.mat"
    )


def _check_archive(path):
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError(
            f"{path} is incomplete or does not match the released Kunz archive"
        )
    with ZipFile(path) as archive:
        for person in PARTICIPANTS:
            archive.getinfo(recording_member(person))


def download_archive(archive, source=None):
    """Acquire the interleaved verbal behavior recordings from the Kunz release.

    Parameters
    ----------
    archive : path-like
        Destination for the original ZIP. An existing complete archive is reused.
    source : path-like, optional
        Previously downloaded local copy. If omitted, stream the pinned Dryad
        file. Set ``DRYAD_API_TOKEN`` if Dryad requires authentication.

    Returns
    -------
    dict
        Archive path, byte count and acquisition method.
    """
    target = Path(archive)
    if target.is_file():
        _check_archive(target)
        return {"archive": str(target), "bytes": ARCHIVE_BYTES, "acquisition": "cached"}
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temporary = Path(temp.name)
        try:
            if source:
                local = Path(source)
                _check_archive(local)
                with local.open("rb") as stream:
                    copyfileobj(stream, temp, length=1024 * 1024)
                method = "local"
            else:
                import requests

                token = os.environ.get("DRYAD_API_TOKEN")
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                with requests.get(
                    DRYAD_FILE, headers=headers, stream=True, timeout=(10, 120)
                ) as response:
                    if response.status_code in {401, 403}:
                        raise ValueError(
                            "Dryad requires DRYAD_API_TOKEN or an existing local archive"
                        )
                    response.raise_for_status()
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        temp.write(chunk)
                method = "downloaded"
            temp.close()
            _check_archive(temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return {"archive": str(target), "bytes": ARCHIVE_BYTES, "acquisition": method}
