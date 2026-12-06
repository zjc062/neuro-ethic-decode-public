"""ZuCo source-normalized EEG and the three matched clipping conditions."""

import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import sentence_windows_path

ARMS = ("retained", "full", "residual")
PARTICIPANTS = (
    "ZAB",
    "ZDM",
    "ZDN",
    "ZGW",
    "ZJM",
    "ZJN",
    "ZJS",
    "ZKB",
    "ZKH",
    "ZKW",
    "ZMG",
    "ZPH",
)
ALIASES = {"ZGW", "ZJM", "ZKH", "ZKW"}


@contextmanager
def atomic_file(path):
    """Yield a binary stream and install the completed file atomically on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        try:
            yield stream
            stream.close()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def save_report(path, report):
    """Write a finite JSON report to the requested output path."""
    with atomic_file(path) as stream:
        stream.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


def read_report(path):
    """Read one JSON fold or report from a local path."""
    return json.loads(Path(path).read_text())


def decompose(full):
    """Split a source-normalized waveform into its bounded and residual parts.

    Parameters
    ----------
    full : numpy.ndarray
        FP32 array shaped (rows, EEG channels, time samples) after subtracting
        the source-TRAIN channel median and dividing by its interquartile range.

    Returns
    -------
    retained, residual : tuple of numpy.ndarray
        FP32 arrays of the same shape. Retained values are limited to ±20
        source scaling units. Subtraction uses float64 before conversion.
    """
    if full.dtype != np.float32 or not np.isfinite(full).all():
        raise ValueError("Normalized EEG must be finite FP32")
    wide = full.astype(np.float64)
    retained = np.clip(wide, -20, 20)
    residual = wide - retained
    if not np.array_equal((retained + residual).astype(np.float32), full):
        raise ValueError("Clipping components do not reconstruct the input")
    return retained.astype(np.float32), residual.astype(np.float32)


class Waveforms:
    """Read strict three-second sentence EEG windows and a source-TRAIN scaler.

    Parameters
    ----------
    folds_dir : str or pathlib.Path
        Directory of participant fold directories from the target-access experiment.
    label : str
        Short ZuCo participant label, for example ZAB.

    Attributes
    ----------
    x : numpy.memmap
        FP32 data shaped (trials, 128 channels, 360 samples at 120 Hz).
    rows : dict of str to list of int
        Disjoint row indices for source training, source validation and fixed
        held-out participant queries.
    center, scale : numpy.ndarray
        Source-training median and interquartile scale for each EEG channel.
    """

    def __init__(self, folds_dir, label):
        self.root = Path(folds_dir) / label
        self.fold = read_report(self.root / "fold.json")
        self.access = self.fold["access"]
        self.subject = self.access["subject"]
        if self.subject.rsplit("/", 1)[-1] != label:
            raise ValueError(f"Fold belongs to {self.subject}, expected {label}")
        prepared = self.fold["prepared"]
        self.x = np.load(prepared["X"], mmap_mode="r", allow_pickle=False)
        if self.x.dtype != np.float32 or self.x.shape[1:] != (128, 360):
            raise ValueError("Expected native (trials, 128, 360) FP32 windows")
        with sentence_windows_path(prepared).open(newline="") as stream:
            self.events = [
                {k: row[k] for k in ("array_row", "event_id", "subject")}
                for row in csv.DictReader(stream)
            ]
        if any(int(row["array_row"]) != i for i, row in enumerate(self.events)):
            raise ValueError("Sentence-window row order differs from array order")
        self.rows = {
            "source_train": list(self.access["source_train_rows"]),
            "source_validation": list(self.access["source_val_rows"]),
            "fixed_test_queries": list(self.access["test_rows"]),
        }
        exported = set(np.load(prepared["exported_rows"], allow_pickle=False).tolist())
        seen = set()
        for name, rows in self.rows.items():
            if (
                not rows
                or len(set(rows)) != len(rows)
                or seen.intersection(rows)
                or not set(rows) <= exported
            ):
                raise ValueError(f"Invalid {name} rows")
            held_out = name == "fixed_test_queries"
            if any((self.events[i]["subject"] == self.subject) != held_out for i in rows):
                raise ValueError(f"Incorrect participant membership for {name}")
            seen.update(rows)
        self.test_ids = [
            self.events[i]["event_id"] for i in self.rows["fixed_test_queries"]
        ]
        if self.test_ids != self.access["test_event_ids"]:
            raise ValueError("Fixed TEST event identities changed")
        with np.load(self.root / "source_input_scaler.npz", allow_pickle=False) as scaler:
            self.check_source(scaler)
            self.center = scaler["center"].astype(np.float32)
            self.scale = scaler["scale"].astype(np.float32)
        if (
            self.center.shape != (128,)
            or self.scale.shape != (128,)
            or not np.isfinite(self.center).all()
            or not np.isfinite(self.scale).all()
            or (self.scale <= 0).any()
        ):
            raise ValueError("Invalid source EEG scaler")

    def check_source(self, scaler):
        """Require the scaler to reference exactly the source-training row support."""
        if set(scaler["rows"].tolist()) != set(self.rows["source_train"]):
            raise ValueError("Scaler fitted on different rows from source TRAIN")

    def normalized(self, rows):
        """Return the requested row indices as source-scaled FP32 EEG windows."""
        return (self.x[rows] - self.center[None, :, None]) / self.scale[None, :, None]


def audit(folds_dir, output_dir):
    """Count clipped EEG values separately on source TRAIN, VAL and fixed TEST.

    Parameters
    ----------
    folds_dir : str or pathlib.Path
        Root containing the twelve target-access fold directories.
    output_dir : str or pathlib.Path
        Destination for operator_summary.json, containing row and element counts
        and the folds whose retained and full inputs agree exactly.

    Returns
    -------
    None
        Writes the input-only comparison. The audit never opens sentence embeddings.
    """
    people = {}
    for label in PARTICIPANTS:
        data = Waveforms(folds_dir, label)
        splits = {}
        for split, rows in data.rows.items():
            cell = dict(
                rows=len(rows),
                values=0,
                abs_gt20=0,
                rows_with_nonzero_residual=0,
                max_abs_normalized=0.0,
                max_abs_residual=0.0,
            )
            for i in range(0, len(rows), 32):
                full = data.normalized(rows[i : i + 32])
                kept, residual = decompose(full)
                changed = full != kept
                cell["values"] += full.size
                cell["abs_gt20"] += int(changed.sum())
                cell["rows_with_nonzero_residual"] += int(changed.any(axis=(1, 2)).sum())
                cell["max_abs_normalized"] = max(
                    cell["max_abs_normalized"], float(np.abs(full).max())
                )
                cell["max_abs_residual"] = max(
                    cell["max_abs_residual"], float(np.abs(residual).max())
                )
            cell["residual_nonzero_values"] = cell["abs_gt20"]
            cell["full_equals_K"] = cell["abs_gt20"] == 0
            splits[split] = cell
        people[label] = splits
    aliases = {
        p
        for p, splits in people.items()
        if all(s["full_equals_K"] for s in splits.values())
    }
    if (
        aliases != ALIASES
        or sum(p["fixed_test_queries"]["rows"] for p in people.values()) != 246
    ):
        raise ValueError("Inputs differ from the fixed ZuCo clipping experiment")
    save_report(
        Path(output_dir) / "operator_summary.json",
        {"participants": people, "aliases": sorted(aliases)},
    )
