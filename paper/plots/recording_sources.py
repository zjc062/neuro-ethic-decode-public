"""Prepare the optional heard-story reference for Figure S1 from OpenNeuro."""

import json
import re
import time
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import pymupdf

from .figure_sources import load_settings


def _published_excerpt():
    """Read the paragraph under the Heard story heading in the manuscript figure."""
    manuscript = Path(__file__).resolve().parents[2] / "results/figures/figure_S01.pdf"
    with pymupdf.open(manuscript) as document:
        blocks = document[0].get_text("blocks")
    for label, paragraph in pairwise(blocks):
        if label[4].strip() == "Heard story":
            return " ".join(paragraph[4].split())
    raise ValueError(f"Heard story paragraph missing from {manuscript}")


def load_story_excerpt(assets_dir):
    """Use a prepared transcript excerpt, falling back to the bundled manuscript."""
    if assets_dir is not None:
        cache = Path(assets_dir) / "recording/reference_texts.json"
        if cache.exists():
            cached = json.loads(cache.read_text(encoding="utf-8")).get(
                "fmri_story_excerpt"
            )
            if cached is not None:
                if not isinstance(cached, str) or not cached.strip():
                    raise ValueError(f"Invalid story excerpt in {cache}")
                return cached
    return _published_excerpt()


def _download_textgrid(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _story_excerpt(grid, time_window):
    # The second and last tier of the released TextGrid contains the word intervals.
    _, separator, tier = grid.decode("utf-8").partition("item [2]:")
    if not separator:
        raise ValueError("The story TextGrid has no word tier")
    start_time, end_time = time_window
    intervals = re.findall(
        r'intervals \[\d+\]:\s*xmin = (\S+)\s*xmax = (\S+)\s*text = "([^"]*)"', tier
    )
    annotations = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp"}
    words = [
        label.lower()
        for start, end, label in intervals
        if start_time <= (float(start) + float(end)) / 2 < end_time
        and label.lower().strip("{}").strip() not in annotations
    ]
    return " ".join(words[:24]) + " …"


def prepare_assets(data_dir, assets_dir):
    """Cache the 24-word reference excerpt locally for the S1 example panel.

    The main Tang workflow's staged TextGrid can be copied or linked to
    `recording/wheretheressmoke.TextGrid` under the assets directory for
    offline use. Otherwise the transcript is fetched from OpenNeuro.
    """
    directory = Path(assets_dir) / "recording"
    destination = directory / "reference_texts.json"
    references = (
        json.loads(destination.read_text(encoding="utf-8"))
        if destination.exists()
        else {}
    )
    if "fmri_story_excerpt" in references:
        if references["fmri_story_excerpt"] != _published_excerpt():
            raise ValueError(f"The story excerpt in {destination} differs from Figure S1")
        return destination
    settings = load_settings("tang/story_decoding")
    filename = f"{settings['task']}.TextGrid"
    local_grid = directory / filename
    test_url = settings["sources"]["openneuro"]["test_url"]
    url = f"{test_url}/TextGrids/{settings['experiment']}/{filename}"
    grid = local_grid.read_bytes() if local_grid.exists() else _download_textgrid(url)
    examples = json.loads((Path(data_dir) / "recording/examples.json").read_text())
    excerpt = _story_excerpt(grid, examples["fmri"]["time_seconds"])
    if excerpt != _published_excerpt():
        raise ValueError(
            "The story words in the selected time window differ from Figure S1"
        )
    references["fmri_story_excerpt"] = excerpt
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as work:
        staged = Path(work) / destination.name
        staged.write_text(
            json.dumps(references, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staged.replace(destination)
    return destination
