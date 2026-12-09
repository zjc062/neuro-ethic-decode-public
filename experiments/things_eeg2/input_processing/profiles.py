"""Time the native preprocessing checks on participant 1's training recordings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from .. import trials_path
from ..retrieval import support_overlap
from . import DEFAULT_CONFIG, load_config
from .experiment import _extract, _fit_arms, _read_queries


def _probe_rows(records, throughput, trial_table):
    """Locate the published probe trials in the participant's prepared trial table."""
    trials = pd.read_csv(trial_table)
    keys = ["subject", "session", "onset_sample"]
    membership = trials["throughput" if throughput else "parity"]
    if not membership.isin((0, 1)).all() or trials.duplicated(keys).any():
        raise ValueError("Invalid membership or duplicate event in the probe trial table")
    chosen = trials.loc[membership == 1, keys]
    eligible = records.fit_eligible
    if not throughput:
        eligible = eligible | records.used_development
    available = records.loc[(records.split == "train") & eligible, [*keys, "epoch_row"]]
    matched = chosen.merge(available, on=keys, how="left", validate="one_to_one")
    if matched.empty or matched.epoch_row.isna().any():
        raise ValueError(
            "Profiling requires every selected trial to be present and eligible"
        )
    return np.sort(matched.epoch_row.to_numpy(dtype=int))


def profile(
    dataset, reference, clip_features, output, throughput=False, config=DEFAULT_CONFIG
):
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
        trials and reproduces the native ridge fits against the saved reference.
    config : str or pathlib.Path
        Settings for the probe participant, trial selections, filter and ridge grid.

    Returns
    -------
    dict
        Selected rows and measured loading and waveform-transform times in seconds.
    """
    settings = load_config(config)
    subject = settings["profile_subject"]
    folder = Path(reference) / f"sub-{subject:02d}"
    records = pd.read_csv(trials_path(folder))
    prepared = json.loads((folder / "prepared.json").read_text())
    if set(records.subject) != {subject} or not np.array_equal(
        records.epoch_row, np.arange(len(records))
    ):
        raise ValueError(
            f"The preprocessing probe requires the trials for participant {subject} in epoch order"
        )
    fit = records[records.fit_eligible]
    dev = records[records.used_development]
    cal = records[records.used_calibration]
    if (
        support_overlap(fit, pd.concat((dev, cal))).any()
        or support_overlap(dev, cal).any()
    ):
        raise ValueError("FIT, DEV and calibration windows overlap")
    selected = _probe_rows(records, throughput, settings["profile_trials"])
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
            subject,
            folder,
            filter_settings=settings["antialias_filter"],
            timings=chunks,
        )
        report = {
            "subject": subject,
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
                settings["ridge_alphas"],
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
