"""Read the published Neuroprobe Lite movie and contact selections (see LICENSE)."""

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_SELECTION = _ROOT / "settings/configs/brain_treebank/neuroprobe_lite.json"


def load_selection(selection=None):
    """Load the movie trials, ordered contacts and event sampling settings."""
    if isinstance(selection, dict):
        return selection
    path = _DEFAULT_SELECTION if selection is None else Path(selection)
    if not path.is_absolute() and not path.is_file():
        path = _ROOT / path
    return json.loads(path.read_text())


_default = load_selection()
MOVIE_NAMES = {
    (int(subject), int(trial)): name
    for subject, movies in _default["movies"].items()
    for trial, name in movies.items()
}
NEUROPROBE_LITE_SUBJECT_TRIALS = list(MOVIE_NAMES)
NEUROPROBE_LITE_ELECTRODES = {
    f"btbank{subject}": contacts for subject, contacts in _default["electrodes"].items()
}
