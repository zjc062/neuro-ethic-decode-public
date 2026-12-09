"""Acquire the twelve Brain Treebank Neuroprobe Lite recordings and study metadata."""

import csv
import fcntl
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urljoin
from zipfile import ZipFile

DEFAULT_SETTINGS = (
    Path(__file__).resolve().parents[2]
    / "settings/configs/brain_treebank/movie_language.json"
)


def read_settings(recordings=None):
    """Read the movie protocol and sources, including older recording-only selections."""
    default = json.loads(DEFAULT_SETTINGS.read_text())
    if recordings is None:
        return default
    path = Path(recordings)
    if not path.is_absolute() and not path.is_file():
        path = DEFAULT_SETTINGS.parents[3] / path
    return (
        default
        if path.resolve() == DEFAULT_SETTINGS
        else {**default, **json.loads(path.read_text())}
    )


def _download(url, destination, size=None):
    if destination.is_file():
        if size is not None and destination.stat().st_size != size:
            raise ValueError(f"Existing archive has the wrong size: {destination}")
        return
    partial = destination.with_name(destination.name + ".part")
    present = partial.stat().st_size if partial.exists() else 0
    remaining = size - present if size is not None else None
    if remaining is not None and remaining < 0:
        raise ValueError(f"Partial archive exceeds its published size: {partial}")
    if remaining != 0:
        print(f"Downloading {destination.name}", flush=True)
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--connect-timeout",
                "20",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                url,
            ],
            check=True,
        )
    if size is not None and partial.stat().st_size != size:
        raise ValueError(f"Incomplete download: {partial}")
    if destination.suffix == ".zip":
        with ZipFile(partial) as archive:
            if not archive.infolist():
                raise ValueError(f"Empty archive: {partial}")
    elif destination.suffix == ".csv":
        with partial.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if "est_idx" not in (reader.fieldnames or ()) or not next(reader, None):
                raise ValueError(f"Missing aligned Brain Treebank events: {partial}")
    else:
        json.loads(partial.read_text())
    partial.replace(destination)


def _extract(archive, root, recording=None):
    with ZipFile(archive) as source:
        members = [member for member in source.infolist() if not member.is_dir()]
        if recording and [m.filename for m in members] != [recording]:
            raise ValueError(f"Expected {recording} in {archive}")
        for member in members:
            target = root / member.filename
            if not target.resolve().is_relative_to(root):
                raise ValueError(
                    f"Member outside the dataset directory: {member.filename}"
                )
            if target.is_file() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".extracting")
            with source.open(member) as reader, partial.open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=8 * 1024**2)
            partial.replace(target)


def download_dataset(data_dir, recordings):
    """Acquire the twelve Neuroprobe Lite recordings, metadata and aligned event tables.

    Parameters
    ----------
    data_dir : str or Path
        Directory for the extracted HDF5 files and metadata. Resumable
        downloads are kept in its archives directory.
    recordings : str or Path
        JSON listing Brain Treebank archives and the release containing aligned word
        and nonverbal event times for each participant and movie.
    """
    selection = read_settings(recordings)
    root = Path(data_dir).expanduser().resolve()
    archives = root / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    # Lock the directory itself so concurrent downloads cannot append to the same .part.
    lock = os.open(archives, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for source_path in selection["metadata_archives"]:
            target = archives / Path(source_path).name
            _download(urljoin(selection["source"], source_path), target)
            _extract(target, root)
        alignments = root / "braintreebank_features_time_alignment"
        alignments.mkdir(exist_ok=True)
        for item in selection["files"]:
            for event_type in ("words", "nonverbal"):
                filename = (
                    f"subject{item['subject']}_trial{item['trial']}_{event_type}_df.csv"
                )
                _download(
                    urljoin(selection["alignment_source"], filename),
                    alignments / filename,
                )
            archive = archives / item["name"]
            recording = root / archive.stem
            if recording.is_file() and recording.stat().st_size == item.get(
                "recording_bytes"
            ):
                continue
            _download(item["url"], archive, item["size_bytes"])
            _extract(archive, root, recording=archive.stem)
    finally:
        os.close(lock)
    print(f"{len(selection['files'])} recordings and their metadata are ready in {root}")
