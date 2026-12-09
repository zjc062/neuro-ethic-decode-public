"""Acquire the published training, held-out, and fixed scoring assets for Tang."""

import fcntl
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

from . import load_settings


def _download(url, path, size=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if size is None:
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            size = int(response.headers["Content-Length"])
    if path.is_file():
        if path.stat().st_size != size:
            raise ValueError(f"File size differs from the published asset: {path}")
        return
    partial = path.with_suffix(path.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"Partial transfer exceeds the published file size: {partial}")
    if offset < size:
        headers = {"Range": f"bytes={offset}-{size - 1}"} if offset else {}
        with urlopen(Request(url, headers=headers), timeout=90) as response:
            if response.status == 206:
                if (
                    response.headers.get("Content-Range")
                    != f"bytes {offset}-{size - 1}/{size}"
                ):
                    raise OSError(f"Unexpected byte range for {url}")
            elif response.status != 200 or offset:
                raise OSError(f"Cannot resume transfer from {url}")
            with partial.open("ab") as out:
                shutil.copyfileobj(response, out, length=8 * 1024 * 1024)
    if partial.stat().st_size != size:
        raise OSError(f"Incomplete transfer: {partial}")
    partial.replace(path)


def _extract(root, name, url, size):
    archive = root / "archives" / f"{name}.zip"
    _download(url, archive, size)
    with ZipFile(archive) as bundle:
        for item in bundle.infolist():
            relative = Path(item.filename)
            if not relative.parts or relative.parts[0] != name or item.is_dir():
                continue
            if ".." in relative.parts:
                raise ValueError(f"Unexpected archive path: {relative}")
            dest = root / relative
            if dest.exists():
                if dest.stat().st_size != item.file_size:
                    raise ValueError(f"Extracted file size differs from archive: {dest}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    with bundle.open(item) as source:
                        shutil.copyfileobj(source, out, length=8 * 1024 * 1024)
                    out.close()
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)


def _models(root, subject, models):
    base_url = models["base_url"]
    shared_name = models["shared_name"]
    folder_url = f"{base_url}/s/{shared_name}/folder/{models['folders'][subject]}"
    with urlopen(folder_url, timeout=60) as response:
        page = response.read().decode()
    marker = "Box.postStreamData = "
    if marker not in page:
        raise ValueError(
            f"Cannot find the published model listing for {subject} at {folder_url}"
        )
    listing, _ = json.JSONDecoder().raw_decode(page.split(marker, 1)[1])
    folder = next(
        entry
        for entry in listing.values()
        if isinstance(entry, dict) and "items" in entry
    )
    by_name = {item["name"]: item for item in folder["items"]}
    for name in models["files"].values():
        item = by_name[name]
        query = urlencode(
            {
                "rm": "box_download_shared_file",
                "shared_name": shared_name,
                "file_id": f"f_{item['id']}",
            }
        )
        _download(
            f"{base_url}/index.php?{query}",
            root / "models" / subject / name,
            int(item["itemSize"]),
        )


def acquire(config, asset_root=None):
    """Acquire the official Tang model files, fMRI responses and transcripts.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment JSON specifying the three participants, perceived-speech task
        and the default asset directory. Relative paths start at the project root.
    asset_root : str or pathlib.Path, optional
        Destination for the Box packages and OpenNeuro files. TRAIN qualification
        uses the first story in session 2 of ds003020. TEST uses the shared
        perceived-speech story from ds004510.

    Returns
    -------
    pathlib.Path
        Directory containing data_lm, data_train, data_test and models.
    """
    spec = load_settings(config)
    root = Path(asset_root or spec["asset_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".acquire.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sources = spec["sources"]
        for name, package in sources["archives"].items():
            _extract(root, name, package["url"], package["bytes"])
        qualification = spec["qualification"]
        stories = json.loads((root / "data_train/sess_to_story.json").read_text())
        train = stories[qualification["session"]][qualification["story_index"]]
        training_url = sources["openneuro"]["training_url"]
        test_url = sources["openneuro"]["test_url"]
        experiment, task = spec["experiment"], spec["task"]
        files = {
            f"{training_url}/TextGrids/{train}.TextGrid": root
            / "data_train/train_stimulus"
            / f"{train}.TextGrid",
            f"{test_url}/TextGrids/{experiment}/{task}.TextGrid": root
            / "data_test/test_stimulus"
            / experiment
            / f"{task}.TextGrid",
        }
        for subject in spec["subjects"]:
            _models(root, subject, sources["participant_models"])
            uts = f"UTS0{subject[1:]}"
            files[f"{training_url}/preprocessed_data/{uts}/{train}.hf5"] = (
                root / "data_train/train_response" / subject / f"{train}.hf5"
            )
            files[f"{test_url}/preprocessed_data/{uts}/{experiment}/{task}.hf5"] = (
                root / "data_test/test_response" / subject / experiment / f"{task}.hf5"
            )
        for url, dest in files.items():
            _download(url, dest)
    return root


def prepare_scorer(config, asset_root=None):
    """Install the published RoBERTa-large revision used for fixed-IDF BERTScore.

    Parameters
    ----------
    config : str or pathlib.Path
        Experiment JSON with scorer repository, revision, and destination.
    asset_root : str or pathlib.Path, optional
        Override the root containing the scorer and official Tang assets.

    Returns
    -------
    pathlib.Path
        Local model and tokenizer directory used for offline participant scoring.
    """
    from huggingface_hub import snapshot_download

    spec = load_settings(config)
    scorer = spec["scorer"]
    directory = Path(asset_root or spec["asset_root"]) / scorer["model_directory"]
    snapshot_download(
        repo_id=scorer["model_id"],
        revision=scorer["revision"],
        local_dir=directory,
        max_workers=2,
        allow_patterns=scorer["required_files"] + scorer["optional_files"],
    )
    for name in scorer["required_files"]:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    return directory
