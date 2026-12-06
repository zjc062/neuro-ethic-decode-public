"""Time the native preprocessing checks on participant 1's training recordings."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from ...image_core import trials_path
from ...image_core.retrieval import support_overlap
from .experiment import _extract, _fit_arms, _read_queries


def _probe_rows(records, throughput):
    allowed = records.loc[
        (records.split == "train") & (records.fit_eligible | records.used_development)
    ]
    chosen = set()
    for _, group in allowed.groupby("source", sort=True):
        if throughput:
            pools = [(group[group.fit_eligible], 1024)]
            label = "throughput-only"
        else:
            pools = [(group[group.fit_eligible], 8), (group[group.used_development], 8)]
            label = "raw-parity"
            ordered = group.sort_values("onset_sample")
            chosen.update(ordered.epoch_row.iloc[[0, -1]])
        for pool, count in pools:
            if len(pool) < count:
                raise ValueError(
                    "There are too few eligible trials for the preprocessing probe"
                )
            ranked = sorted(
                pool.itertuples(),
                key=lambda row: sha256(f"33|{label}|{row.query_id}".encode()).hexdigest(),
            )
            chosen.update(row.epoch_row for row in ranked[:count])
    if throughput and len(chosen) != 4096:
        raise ValueError(
            "The throughput probe requires 1024 distinct fitting trials per source"
        )
    return np.asarray(sorted(chosen), dtype=int)


def profile(dataset, reference, clip_features, output, throughput=False):
    """Measure the participant-1 waveform probe or the larger FIT throughput probe.

    Parameters
    ----------
    dataset : str or pathlib.Path
        Root of the raw THINGS-EEG2 recordings at 1000 Hz.
    reference : str or pathlib.Path
        Prepared retrieval directory with ordered EEG, trial tables and ridge results.
    clip_features : str or pathlib.Path
        Reference CLIP image embeddings in stimulus order.
    output : str or pathlib.Path
        Destination for chunk timings, trial identities and reconstruction checks.
    throughput : bool
        Use 4096 selected FIT trials. The smaller first probe includes development
        trials and reproduces all five native ridge fits against the saved reference.

    Returns
    -------
    dict
        Selected rows and measured loading and waveform-transform times in seconds.
    """
    folder = Path(reference) / "sub-01"
    records = pd.read_csv(trials_path(folder))
    prepared = json.loads((folder / "prepared.json").read_text())
    if set(records.subject) != {1} or not np.array_equal(
        records.epoch_row, np.arange(len(records))
    ):
        raise ValueError(
            "The preprocessing probe requires the trials for participant 1 in epoch order"
        )
    fit = records[records.fit_eligible]
    dev = records[records.used_development]
    cal = records[records.used_calibration]
    if (
        support_overlap(fit, pd.concat((dev, cal))).any()
        or support_overlap(dev, cal).any()
    ):
        raise ValueError("FIT, DEV and calibration windows overlap")
    selected = _probe_rows(records, throughput)
    name = "throughput" if throughput else "profile"
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as temp:
        temp = Path(temp)
        chunks = []
        started = perf_counter()
        arrays, rows = _extract(
            temp / "raw",
            records,
            selected,
            Path(dataset),
            prepared["channels"],
            1,
            folder,
            timings=chunks,
        )
        report = {
            "subject": 1,
            "query_ids": records.iloc[rows].query_id.tolist(),
            "query_count": len(rows),
            "chunks": chunks,
            "raw_and_operator_seconds": perf_counter() - started,
            "first_chunks_loader_seconds": sum(
                c["loader_seconds"] for c in chunks if c["first_chunk_for_source"]
            ),
            "later_chunks_loader_seconds": sum(
                c["loader_seconds"] for c in chunks if not c["first_chunk_for_source"]
            ),
            "operator_seconds": sum(c["operator_seconds"] for c in chunks),
        }
        if not throughput:
            np.savez_compressed(temp / "probe_features.npz", epoch_rows=rows, **arrays)
            points = _read_queries(folder, records, "development", 4)
            native = np.load(folder / "features.npy", mmap_mode="r")
            frozen = json.loads((folder / "ridge/frozen_before_test.json").read_text())
            images = np.load(clip_features, mmap_mode="r")
            started = perf_counter()
            _, selection, _ = _fit_arms(
                {"native": native},
                np.arange(len(records)),
                fit.epoch_row.to_numpy(),
                points,
                images,
                records,
                (1, 10, 100, 1000, 10000),
                temp,
                frozen,
                folder,
            )
            report["native_fit_and_dev_seconds"] = perf_counter() - started
            report["development"] = selection["native"]
            (temp / "native.npz").replace(out / "profile_native_model.npz")
            (temp / "probe_features.npz").replace(out / "profile_features.npz")
        part = temp / f"{name}.json"
        part.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        part.replace(out / part.name)
    return report
