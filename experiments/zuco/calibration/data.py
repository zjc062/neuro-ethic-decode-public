"""Fold-specific EEG and target scalers and update-matched training batches."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler

from .. import sentence_windows_path
from .export import fit_target_scaler, group_schedule, grouped_rows, sampling_rank
from .protocol import check_access, read, same_config, save_json


def matched_schedule(source, target_schedule, text, seed):
    """Assemble matched 64-example updates with distinct sentence identities.

    Parameters
    ----------
    source : dict
        Source TRAIN array rows grouped by sentence text.
    target_schedule : sequence
        Target-prefix row IDs for each update. Empty slots select source replay.
    text : dict
        Sentence text keyed by window row ID.
    seed : int
        Fixed schedule seed.

    Returns
    -------
    numpy.ndarray
        Integer array shaped (updates, 64).
    """
    names = sorted(source)
    steps = len(target_schedule)
    batches = []
    for step in range(steps):
        target = target_schedule[step]
        # Replay control never consults target labels; only labeled arm excludes
        # duplicate target text from contrastive negatives, as in native adaptation.
        forbidden = {text[int(i)] for i in target}
        rng = np.random.default_rng(np.random.SeedSequence([seed, 606, step]))
        priority = np.asarray(names)[rng.permutation(len(names))]
        chosen = [t for t in priority if t not in forbidden][: 64 - len(target)]
        rows = [
            source[t][sampling_rank(f"{seed}|source-row|{step}|{t}") % len(source[t])]
            for t in chosen
        ]
        batch = np.asarray(list(target) + rows, dtype=np.int64)
        if len(batch) != 64 or len({text[int(i)] for i in batch}) != 64:
            raise ValueError("Invalid distinct-text adaptation batch")
        permutation = np.random.default_rng(
            np.random.SeedSequence([seed, 607, step])
        ).permutation(64)
        batches.append(batch[permutation])
    schedule = np.stack(batches)
    return schedule


def create_fold(config, person_index):
    """Prepare one held participant’s matched access conditions.

    Parameters
    ----------
    config : dict
        Locations of the strict-window arrays, trial design and outputs.
    person_index : int
        Zero-based participant position among eligible records in the selected design.

    Returns
    -------
    dict
        Source and prefix schedules, normalization supports and fixed TEST gallery rows.
    """
    root = Path(config["scratch"]) / "prepared"
    prepared = read((root / "prepared.json"))
    frozen = read((Path(config["results"]) / "access_contract.json"))
    if not prepared["complete"] or not same_config(prepared["config"], config):
        raise ValueError("Prepare the strict-window tensors for this configuration first")
    c = [c for c in frozen["contracts"] if c["eligible"]][person_index]
    folder = Path(config["scratch"]) / "folds" / c["subject"].split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    result = Path(config["results"]) / "folds" / c["subject"].split("/")[-1]
    result.mkdir(parents=True, exist_ok=True)
    if (folder / "fold.json").exists():
        prior = read((folder / "fold.json"))
        if prior["access"] != c or not same_config(prior["config"], config):
            raise ValueError("Stale fold")
        return prior
    sentence_windows = pd.read_csv(sentence_windows_path(prepared))
    prefix = grouped_rows(sentence_windows, c["prefix_rows"])
    source = grouped_rows(sentence_windows, c["source_train_rows"])
    k = min(8, len(prefix))
    _, coverage = group_schedule(prefix, k, config["seed"])
    steps = max(20, coverage)
    target_schedule, _ = group_schedule(prefix, k, config["seed"], steps)
    text = sentence_windows.text.to_dict()
    schedules = {}
    for arm in ["source_replay", "prefix_labeled"]:
        targets = (
            target_schedule if arm == "prefix_labeled" else [[] for _ in range(steps)]
        )
        schedule = matched_schedule(source, targets, text, config["seed"])
        actual = set(schedule.ravel())
        check_access(
            c,
            "same_prefix_labeled" if arm == "prefix_labeled" else "no_extra_target",
            sorted(actual),
            sentence_windows,
            "model_training",
        )
        if arm == "prefix_labeled" and actual & set(c["prefix_rows"]) != set(
            c["prefix_rows"]
        ):
            raise AssertionError("Prefix coverage missing")
        if arm == "source_replay" and actual & set(c["prefix_rows"]):
            raise AssertionError("Replay control accessed personal prefix")
        np.save(folder / f"{arm}_schedule.npy", schedule)
        schedules[arm] = str(folder / f"{arm}_schedule.npy")
    gallery = (
        sentence_windows.loc[sentence_windows.split == "test"]
        .sort_values(["text", "event_id"])
        .drop_duplicates("text")
    )
    exported = set(np.load(Path(prepared["exported_rows"]), allow_pickle=False))
    offline_rows = [
        int(i)
        for i in sentence_windows.loc[
            sentence_windows.timeline == c["timeline"], "array_row"
        ]
        if int(i) in exported
    ]
    check_access(
        c,
        "whole_record_offline_reference",
        offline_rows,
        sentence_windows,
        "offline_target_input_transform",
    )
    fold = {
        "config": config,
        "access": c,
        "folder": str(folder),
        "results": str(result),
        "prepared": prepared,
        "adaptation_steps": steps,
        "target_slots": k,
        "batch_size": 64,
        "schedules": schedules,
        "gallery_rows": gallery.array_row.tolist(),
        "gallery_texts": gallery.text.tolist(),
        "offline_input_scaler_rows": offline_rows,
        "offline_input_scaler_scope": "All complete three-second query windows from the selected target recording, pooled after query-local preprocessing.",
        "no_target_label_access_in_replay_schedule": True,
        "selection_before_test_forward": True,
        "matching": "Both arms start from the selected source checkpoint and use the same number of 64-window batches. In the labeled arm, prefix windows replace source windows. Source replay uses only source labels.",
    }
    save_json(folder / "fold.json", fold)
    save_json(result / "design.json", fold)
    return fold


class Data:
    """Read strictly cropped windows and fit split-specific transformation parameters.

    Parameters
    ----------
    fold : dict
        One held participant’s selected rows, schedules, gallery and prepared array paths.

    Attributes
    ----------
    X, Y : numpy.ndarray
        Memory-mapped EEG shaped (windows, 128, 360) and embeddings shaped (windows, 768).
    source, prefix, val, test : set of int
        Distinct fitting and evaluation supports for this held participant.
    """

    def __init__(self, fold):
        self.fold = fold
        self.c = fold["access"]
        self.root = Path(fold["folder"])
        self.sentence_windows = pd.read_csv(sentence_windows_path(fold["prepared"]))
        if not np.array_equal(
            self.sentence_windows.array_row.to_numpy(),
            np.arange(len(self.sentence_windows)),
        ):
            raise ValueError("Sentence-window row identity differs from tensor index")
        self.X = np.load(
            Path(fold["prepared"]["X"]),
            mmap_mode="r",
            allow_pickle=False,
        )
        self.Y = np.load(
            Path(fold["prepared"]["Y"]),
            mmap_mode="r",
            allow_pickle=False,
        )
        self.exported = set(
            np.load(
                Path(fold["prepared"]["exported_rows"]),
                allow_pickle=False,
            )
        )
        self.source = set(self.c["source_train_rows"])
        self.prefix = set(self.c["prefix_rows"])
        self.val = set(self.c["source_val_rows"])
        self.test = set(self.c["test_rows"])
        self.norms = {}

    @property
    def manifest(self):
        """Compatibility alias for the sentence-window table in older analyses."""
        return self.sentence_windows

    def fit_transform_parameters(self):
        """Fit RobustScaler statistics for permitted EEG supports and source-only target statistics."""
        for name, rows, arm, purpose in [
            ("source", self.c["source_train_rows"], "no_extra_target", "input_transform"),
            (
                "prefix",
                self.c["prefix_rows"],
                "earlier_unlabeled_prefix",
                "input_transform",
            ),
            (
                "offline",
                self.fold["offline_input_scaler_rows"],
                "whole_record_offline_reference",
                "offline_target_input_transform",
            ),
        ]:
            # Non-full physical supports were removed from the window table by fixed metadata rule.
            rows = [int(i) for i in rows if i in self.exported]
            check_access(self.c, arm, rows, self.sentence_windows, purpose)
            path = self.root / f"{name}_input_scaler.npz"
            if path.exists():
                continue
            x = np.array(self.X[rows], copy=True)
            flat = x.transpose(0, 2, 1).reshape(-1, 128)
            scaler = RobustScaler().fit(flat)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez(
                    stream,
                    center=scaler.center_,
                    scale=scaler.scale_,
                    rows=np.asarray(rows),
                )
            path.with_suffix(".tmp").replace(path)
            del x, flat, scaler
        target = self.root / "target_scaler.npz"
        if not target.exists():
            rows = self.c["source_train_rows"]
            check_access(
                self.c, "no_extra_target", rows, self.sentence_windows, "target_scaler"
            )
            s = fit_target_scaler(self.Y, rows)
            with target.with_suffix(".tmp").open("wb") as stream:
                np.savez(
                    stream,
                    mean=s._mean.numpy(),
                    scale=s._scale.numpy(),
                    rows=np.asarray(rows),
                )
            target.with_suffix(".tmp").replace(target)

    def load_norms(self):
        """Load the source, prefix and retrospective channel transforms and target statistics."""
        for name in ["source", "prefix", "offline"]:
            d = np.load(
                self.root / f"{name}_input_scaler.npz",
                allow_pickle=False,
            )
            self.norms[name] = (
                d["center"].astype(np.float32),
                d["scale"].astype(np.float32),
            )
        d = np.load(self.root / "target_scaler.npz", allow_pickle=False)
        self.y_mean = torch.from_numpy(d["mean"])
        self.y_scale = torch.from_numpy(d["scale"])

    def targets(self, rows):
        """Read standardized sentence embeddings for native rows.

        Parameters
        ----------
        rows : sequence of int
            Array row identities.

        Returns
        -------
        torch.Tensor
            Float32 source-standardized GPT-2 embeddings shaped (rows, 768).
        """
        return (
            torch.from_numpy(np.array(self.Y[rows], dtype=np.float32, copy=True))
            - self.y_mean
        ) / self.y_scale

    def batch(self, rows, target_norm="source", fit_arm=None):
        """Apply the permitted source or personal normalization to each EEG query.

        Parameters
        ----------
        rows : sequence of int
            Ordered array indices.
        target_norm : str
            Source, prefix or complete-record retrospective scaler for personal rows.
        fit_arm : str or None
            For training, enables source-replay or labeled-prefix row checks.

        Returns
        -------
        tuple of torch.Tensor
            EEG shaped (rows, 128, 360), clamped at ±20, and targets shaped (rows, 768).
        """
        ids = np.asarray(rows, dtype=int)
        unique = set(ids.tolist())
        if not unique <= self.exported:
            raise ValueError("Missing strict-window tensors")
        if fit_arm is not None:
            if fit_arm not in {"source_replay", "prefix_labeled"}:
                raise ValueError("Unknown model fitting arm")
            allowed = self.source | (
                self.prefix if fit_arm == "prefix_labeled" else set()
            )
            if not unique <= allowed:
                raise ValueError("Training attempted forbidden personal/heldout input")
        x = np.array(self.X[ids], copy=True)
        is_target = (
            self.sentence_windows.iloc[ids].subject.to_numpy() == self.c["subject"]
        )
        for select, name in [(~is_target, "source"), (is_target, target_norm)]:
            if select.any():
                center, scale = self.norms[name]
                x[select] = (x[select] - center[None, :, None]) / scale[None, :, None]
        x = np.clip(x, -20, 20).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite model input")
        return torch.from_numpy(x), self.targets(ids)
