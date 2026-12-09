"""Brain Treebank recording access and Neuroprobe Lite movie folds."""

from typing import TYPE_CHECKING

from .selection import NEUROPROBE_LITE_SUBJECT_TRIALS

if TYPE_CHECKING:
    from .folds import CrossSessionFold

__all__ = ["CrossSessionFold", "NEUROPROBE_LITE_SUBJECT_TRIALS"]


def __getattr__(name: str):
    # Reading the official fold IDs for a saved report needs no recording loader.
    if name == "CrossSessionFold":
        from .folds import CrossSessionFold

        return CrossSessionFold
    raise AttributeError(name)
