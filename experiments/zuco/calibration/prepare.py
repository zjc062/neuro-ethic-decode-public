"""Select same-record prefix/test pairs, then preprocess each raw query independently."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ...artifact_paths import existing_path
from .protocol import freeze, original_settings, read, same_config, save_json, support


def strict_window_extractor(config):
    """Apply the calibration filters to a single window before fitting any scaler."""
    from neuralset.extractors.neuro import EegExtractor

    settings = (
        config["preprocessing"]
        if "preprocessing" in config
        else original_settings()["preprocessing"]
    )
    return EegExtractor(
        picks=["eeg"],
        frequency=120.0,
        filter=tuple(settings["bandpass_hz"]),
        notch_filter=tuple(settings["notch_hz"]),
        baseline=None,
        scaler=None,
        clamp=None,
        mne_cpus=1,
    )


def query_local(raw, row, extractor, event):
    """Crop a complete three-second raw query before all temporal operations.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Recording as sampled.
    row : pandas.Series
        Native window with start and duration in seconds.
    extractor : EegExtractor
        Native notch, bandpass and resampling configuration with scaling disabled.
    event : Event
        Recording metadata for the extractor.

    Returns
    -------
    tuple
        Float32 EEG array shaped (128, 360) at 120 Hz and filter warnings.
    """
    sfreq = float(raw.info["sfreq"])
    lo = int(round(float(row.window_start) * sfreq))
    size = int(round(float(row.window_duration) * sfreq))
    if lo < 0 or lo + size > raw.n_times:
        raise ValueError("Window lacks complete raw support")
    import mne

    chunk = mne.io.RawArray(
        raw.get_data(start=lo, stop=lo + size), raw.info.copy(), verbose=False
    )
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        timed = extractor._preprocess_raw(chunk, event)
    value = np.asarray(timed.data, dtype=np.float32)
    if value.shape != (128, 360) or not np.isfinite(value).all():
        raise ValueError("Invalid strict-window tensor")
    return value, sorted({str(w.message) for w in notices})


def select_windows(config):
    """Select records and exclude windows without full physical samples.

    Parameters
    ----------
    config : path-like
        Access configuration locating native EEG events and the ordered table of sentence windows and text splits.
    """
    cfg = read(config)
    sentence_windows = pd.read_csv(
        existing_path(
            Path(cfg["legacy_prepared"]) / "sentence_windows.csv", "manifest.csv"
        )
    )
    events = pd.read_pickle(Path(cfg["native_root"]) / "events.pkl")
    eeg = events.loc[events.type == "Eeg"]
    result = freeze(cfg, sentence_windows, eeg)
    records = eeg.set_index("timeline")
    invalid = set()
    for row in sentence_windows.itertuples():
        event = records.loc[row.timeline]
        rate = float(event.frequency)
        start = round(row.window_start * rate)
        if start < 0 or start + round(row.window_duration * rate) > round(
            event.duration * rate
        ):
            invalid.add(int(row.array_row))
    for contract in result["contracts"]:
        if not contract["eligible"]:
            continue
        if invalid.intersection(contract["prefix_rows"]):
            raise ValueError("Earlier prefix contains an incomplete physical window")
        for key in ("source_train_rows", "source_val_rows", "test_rows"):
            contract[key] = [i for i in contract[key] if i not in invalid]
        test = sentence_windows.loc[
            sentence_windows.array_row.isin(contract["test_rows"])
        ]
        contract["test_event_ids"] = test.event_id.tolist()
        contract["test_exposure"] = support(test)
    result["physical_support_invalid_rows"] = sorted(invalid)
    path = Path(cfg["results"]) / "access_contract.json"
    if path.exists():
        saved = read(path)
        if not same_config(saved["config"], cfg) or {**saved, "config": cfg} != result:
            raise ValueError("Use a new output directory for changed trial selection")
    save_json(path, result)


def prepare(config):
    """Export strict EEG windows and freeze all participants’ adaptation schedules.

    Parameters
    ----------
    config : path-like
        Access settings. Uses native event recordings and the existing 768-D GPT-2 targets.
        Writes a memory-mapped (windows, 128, 360) array and paired source/prefix folds.
    """
    from neuralset.events.etypes import Event

    from .data import create_fold

    cfg = read(config)
    output = Path(cfg["scratch"]) / "prepared"
    output.mkdir(parents=True, exist_ok=True)
    frozen = read(Path(cfg["results"]) / "access_contract.json")
    if not same_config(frozen["config"], cfg):
        raise ValueError("Access selection differs from the requested configuration")
    contracts = [c for c in frozen["contracts"] if c["eligible"]]
    sentence_windows = pd.read_csv(
        existing_path(
            Path(cfg["legacy_prepared"]) / "sentence_windows.csv", "manifest.csv"
        )
    )
    if not np.array_equal(
        sentence_windows.array_row.to_numpy(), np.arange(len(sentence_windows))
    ):
        raise ValueError("Window IDs and target embeddings must share the same row order")
    events = pd.read_pickle(Path(cfg["native_root"]) / "events.pkl")
    raw_records = events.loc[events.type == "Eeg"].set_index("timeline")
    required = set()
    for contract in contracts:
        for name in ("source_train_rows", "source_val_rows", "prefix_rows", "test_rows"):
            required.update(contract[name])
        required.update(
            sentence_windows.loc[
                sentence_windows.timeline == contract["timeline"], "array_row"
            ]
        )
    invalid = set(frozen["physical_support_invalid_rows"])
    required = sorted(required - invalid)
    sentence_windows["full_physical_support"] = ~sentence_windows.array_row.isin(invalid)
    prepared = {
        "complete": True,
        "config": cfg,
        "X": str(output / "X_pre_scaling.npy"),
        "Y": str(Path(cfg["legacy_prepared"]) / "Y.npy"),
        "sentence_windows": str(output / "sentence_windows.csv"),
        "exported_rows": str(output / "exported_rows.npy"),
    }
    receipt = output / "prepared.json"
    if receipt.exists():
        saved = read(receipt)
        if "sentence_windows" not in saved and saved.get("manifest") == str(
            output / "manifest.csv"
        ):
            del saved["manifest"]
            saved["sentence_windows"] = prepared["sentence_windows"]
        if not same_config(saved["config"], cfg) or {**saved, "config": cfg} != prepared:
            raise ValueError(
                "Use a new output directory for changed strict-window inputs"
            )
    else:
        extractor = strict_window_extractor(cfg)
        temp = output / "X_pre_scaling.partial.npy"
        array = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.float32, shape=(len(sentence_windows), 128, 360)
        )
        for timeline, rows in sentence_windows.loc[
            sentence_windows.array_row.isin(required)
        ].groupby("timeline"):
            event = Event.from_dict(
                raw_records.loc[timeline].to_dict() | {"timeline": timeline}
            )
            raw = event.read()
            try:
                raw.load_data()
                for _, row in rows.iterrows():
                    array[int(row.array_row)], _ = query_local(raw, row, extractor, event)
            finally:
                raw.close()
        array.flush()
        del array
        temp.replace(prepared["X"])
        sentence_windows.to_csv(prepared["sentence_windows"], index=False)
        np.save(prepared["exported_rows"], np.asarray(required, dtype=np.int64))
        save_json(receipt, prepared)
    for idx in range(len(contracts)):
        create_fold(cfg, idx)
