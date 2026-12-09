"""ZuCo eye tracking, EEG sentence retrieval and participant-calibration experiments."""

from ..artifact_paths import renamed_path


def sentence_windows_path(prepared):
    """Locate the window table named in a prepared-data or participant-fold record."""
    key = "sentence_windows"
    if key not in prepared and "manifest" in prepared:
        key = "manifest"
    return renamed_path(prepared[key], "sentence_windows.csv", "manifest.csv")
