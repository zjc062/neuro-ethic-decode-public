"""Locate the ordered EEG windows used by scoring and word-history analyses."""

from pathlib import Path

from ..artifact_paths import renamed_path


def window_table_path(path, split=None):
    """Locate a split's window table, including the name used by older runs."""
    path = Path(path)
    if split is None:
        split = path.name.partition("_")[0]
    if split not in ("train", "val", "test"):
        return path
    return renamed_path(path, f"{split}_windows.csv", f"{split}_manifest.csv")


def history_table_path(paths, split):
    """Locate the source-site window table or London's label-free word events."""
    key = "word_events" if split == "london" else "windows"
    path = paths[key] if key in paths else paths["manifest"]
    if split == "london":
        return renamed_path(path, "word_events.csv", "manifest.csv")
    return window_table_path(path, split)
