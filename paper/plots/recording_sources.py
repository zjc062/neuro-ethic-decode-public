"""Prepare the optional heard-story reference for Figure S1 from OpenNeuro."""

import hashlib
import json
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

STORY_URL = (
    "https://s3.amazonaws.com/openneuro.org/ds004510/derivative/TextGrids/"
    "perceived_speech/wheretheressmoke.TextGrid"
)
GRID_BYTES = 998492
GRID_SHA256 = "abf315ed25d8811dd2b76256b6cb8c4dc2bcde079a7c1d0b9957fe5242828613"
EXCERPT_SHA256 = "dd3113e67a727f837e1591abc915fba9bf24112b8fa8c5e03b0e7869d321c213"


def _download_textgrid():
    for attempt in range(3):
        try:
            with urlopen(STORY_URL, timeout=30) as response:
                return response.read(GRID_BYTES + 1)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _story_excerpt(grid):
    if hashlib.sha256(grid).hexdigest() != GRID_SHA256:
        raise ValueError("Tang TextGrid differs from the release used for Figure S1")
    # This pinned grid has two tiers; its second and last tier contains the words.
    tier = grid.decode("utf-8").split("item [2]:", 1)[1]
    intervals = re.findall(
        r'intervals \[\d+\]:\s*xmin = (\S+)\s*xmax = (\S+)\s*text = "([^"]*)"', tier
    )
    annotations = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp"}
    words = [
        label.lower()
        for start, end, label in intervals
        if 10 <= (float(start) + float(end)) / 2 < 30
        and label.lower().strip("{}").strip() not in annotations
    ]
    excerpt = " ".join(words[:24]) + " …"
    if hashlib.sha256(excerpt.encode("utf-8")).hexdigest() != EXCERPT_SHA256:
        raise ValueError("Selected story words differ from the Figure S1 excerpt")
    return excerpt


def prepare_assets(data_dir, assets_dir):
    """Cache the 24-word reference excerpt locally for the S1 example panel.

    The main Tang workflow's staged TextGrid can be copied or linked to
    `recording/wheretheressmoke.TextGrid` under the assets directory for
    offline use. Otherwise the pinned source is fetched directly.
    """
    directory = Path(assets_dir) / "recording"
    destination = directory / "reference_texts.json"
    references = (
        json.loads(destination.read_text(encoding="utf-8"))
        if destination.exists()
        else {}
    )
    if "fmri_story_excerpt" in references:
        if (
            hashlib.sha256(references["fmri_story_excerpt"].encode()).hexdigest()
            != EXCERPT_SHA256
        ):
            raise ValueError(
                f"The cached reference excerpt differs from Figure S1: {destination}"
            )
        return destination
    local_grid = directory / "wheretheressmoke.TextGrid"
    grid = local_grid.read_bytes() if local_grid.exists() else _download_textgrid()
    references["fmri_story_excerpt"] = _story_excerpt(grid)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as work:
        staged = Path(work) / destination.name
        staged.write_text(
            json.dumps(references, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staged.replace(destination)
    return destination
