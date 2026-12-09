"""Read the literal transcript labels used by the released Tang word model."""

import re
from itertools import islice
from pathlib import Path


def read_intervals(path: str | Path, tier_index: int) -> list[tuple[float, float, str]]:
    """Read the intervals of a Tang stimulus without normalizing word labels.

    Parameters
    ----------
    path : str or pathlib.Path
        Long, short or chronological Praat TextGrid. Tang's vocabulary lookup
        distinguishes trailing whitespace and retains empty annotations.
    tier_index : int
        Zero-based index of the interval tier in the stimulus file.

    Returns
    -------
    list of tuple
        Start time, end time (in seconds) and original label for each interval.
    """
    from neuralfetch.utils.textgrid import _parse_chronological_textgrid, _tokenize_praat

    text = Path(path).read_text()
    if text.lstrip().startswith('"Praat chronological TextGrid text file"'):
        return _parse_chronological_textgrid(text)[tier_index][1]

    # Long and short TextGrids have the same sequence of data values after
    # <exists>. Only the long form interleaves field names and item indices.
    tokens = iter(_tokenize_praat(text))
    if not any(token == ("bare", "<exists>") for token in tokens):
        raise ValueError(f"Missing Praat tier list in {path}")
    number = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")
    values = (value for kind, value in tokens if kind == "str" or number.fullmatch(value))
    count = int(next(values))
    for index in range(count):
        tier_type, _, _, _, size = islice(values, 5)
        if tier_type not in ("IntervalTier", "TextTier"):
            raise ValueError(f"Unknown Praat tier type {tier_type!r} in {path}")
        if index == tier_index:
            if tier_type != "IntervalTier":
                raise ValueError(f"Expected an interval tier at index {index} in {path}")
            return [
                (float(next(values)), float(next(values)), next(values))
                for _ in range(int(size))
            ]
        width = 3 if tier_type == "IntervalTier" else 2
        for _ in islice(values, width * int(size)):
            pass
    raise IndexError(f"TextGrid has {count} tiers, requested tier {tier_index}")
