"""TRAIN/VAL checks for the ZuCo raw-window preprocessing and EEGNet throughput."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralbench.experiments.eeg_language.sentence import build_sentence_reference
from neuralset.events.etypes import Event

from ..artifact_paths import existing_path
from .access_fit import loss_function, model
from .access_prepare import query_local
from .access_protocol import check_access, read, save_json


def profile(config):
    """Compare native full-record processing with the prepared EEG and time strict windows.

    Parameters
    ----------
    config : path-like
        Configuration for access selection, native events and paired calibration
        arrays. The first eligible participant supplies up to 16 training and four
        validation windows on one timeline. EEG has 128 channels sampled at 120 Hz.

    Returns
    -------
    dict
        Errors against the native reference, outside-window perturbation check,
        individual preprocessing times and 64-example forward/backward times in
        seconds. Model parameters are fixed throughout the six timing passes.
    """
    started = time.monotonic()
    cfg = read(config)
    out = Path(cfg["results"])
    root = Path(cfg["legacy_prepared"])
    torch.set_num_threads(cfg["threads"])
    sentence_windows = pd.read_csv(
        existing_path(root / "sentence_windows.csv", "manifest.csv")
    )
    events = pd.read_pickle(Path(cfg["native_root"]) / "events.pkl")
    contracts = read(out / "access_contract.json")["contracts"]
    eligible = [contract for contract in contracts if contract["eligible"]]
    if not eligible:
        raise ValueError("The access experiment requires an eligible participant")
    for contract in eligible:
        check_access(
            contract, "no_extra_target", contract["source_train_rows"], sentence_windows
        )
        check_access(
            contract,
            "earlier_unlabeled_prefix",
            contract["prefix_rows"],
            sentence_windows,
        )

        for arm, rows in (
            ("no_extra_target", contract["prefix_rows"]),
            ("earlier_unlabeled_prefix", contract["test_rows"]),
        ):
            try:
                check_access(contract, arm, rows, sentence_windows)
            except ValueError:
                continue
            raise ValueError(f"{arm} accepted rows outside its allowed support")

    timeline = eligible[0]["timeline"]
    rows = sentence_windows.loc[sentence_windows.timeline == timeline]
    train = rows.loc[rows.split == "train"].head(16)
    val = rows.loc[rows.split == "val"].head(4)
    selected = pd.concat([train, val])
    if train.empty or val.empty:
        raise ValueError(
            "The profile requires both TRAIN and VAL windows on the first timeline"
        )
    native = build_sentence_reference(cfg["dataset_dir"], cfg["native_root"])
    native_extractor = native.data.neuro
    event = Event.from_dict(
        events.loc[(events.timeline == timeline) & (events.type == "Eeg")]
        .iloc[0]
        .to_dict()
    )
    before = time.monotonic()
    raw = event.read()
    try:
        raw.load_data()
        load_seconds = time.monotonic() - before
        kwargs = native_extractor.model_dump()
        kwargs.pop("name", None)
        kwargs.update(scaler=None, clamp=None)
        extractor = type(native_extractor)(**kwargs)
        # Bridge: same raw loader -> native full-record transform -> retained native tensor.
        before = time.monotonic()
        native_full = native_extractor._preprocess_raw(raw.copy(), event).copy(
            start=event.start
        )
        legacy = np.load(
            root / "X.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        errors = []
        for _, row in selected.iterrows():
            value = np.asarray(
                native_full.overlap(
                    start=row.window_start, duration=row.window_duration
                ).data
            )
            value = np.clip(value, -native_extractor.clamp, native_extractor.clamp)
            reference = np.asarray(legacy[int(row.array_row)])
            if value.shape != reference.shape:
                raise AssertionError("Native bridge shape differs")
            errors.append(float(np.max(np.abs(value - reference))))
            np.testing.assert_allclose(value, reference, atol=2e-5, rtol=2e-5)
        native_seconds = time.monotonic() - before
        strict = []
        latencies = []
        warnings_seen = set()
        for _, row in selected.iterrows():
            before = time.monotonic()
            value, notices = query_local(raw, row, extractor, event)
            strict.append(value)
            latencies.append(time.monotonic() - before)
            warnings_seen.update(notices)
        values = np.stack(strict)
        # Perturb every raw sample OUTSIDE one query: strict output must stay identical.
        first = selected.iloc[0]
        altered = raw.copy()
        sfreq = float(raw.info["sfreq"])
        lo = int(round(first.window_start * sfreq))
        hi = lo + int(round(first.window_duration * sfreq))
        altered._data[:, :lo] = 123.0
        altered._data[:, hi:] = -321.0
        check, _ = query_local(altered, first, extractor, event)
        np.testing.assert_array_equal(check, values[0])
        del altered, native_full, legacy
    finally:
        raw.close()

    from sklearn.preprocessing import RobustScaler

    net = model(cfg["seed"])
    scale = RobustScaler().fit(values[: len(train)].transpose(0, 2, 1).reshape(-1, 128))
    z = (
        scale.transform(values[: len(train)].transpose(0, 2, 1).reshape(-1, 128))
        .reshape(len(train), 360, 128)
        .transpose(0, 2, 1)
    )
    x = torch.from_numpy(np.clip(z, -20, 20).astype(np.float32))
    idx = torch.arange(64) % len(x)
    x = x[idx]
    source_y = np.load(
        root / "Y.npy",
        mmap_mode="r",
        allow_pickle=False,
    )
    y = torch.from_numpy(np.array(source_y[train.array_row.to_numpy()], copy=True))
    y = y[idx]
    y = (y - y.mean(0)) / (y.std(0) + 1e-6)
    criterion = loss_function()
    times = []
    for n in range(6):
        before = time.monotonic()
        net.zero_grad(set_to_none=True)
        loss = criterion(net(x), y)
        loss.backward()
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite profile loss")
        if n:
            times.append(time.monotonic() - before)
    eligible_rows = sentence_windows.loc[sentence_windows.split.isin(["train", "val"])]
    stats = {
        "status": "profile_complete_full_fits_not_started",
        "config": cfg,
        "participants_eligible": len(eligible),
        "fit_count_if_all_eligible": 3 * len(eligible),
        "native_bridge": {
            "rows": len(selected),
            "splits": selected.split.value_counts().to_dict(),
            "max_abs_error": max(errors),
            "seconds": native_seconds,
        },
        "strict_query_support": {
            "samples_native": int(round(first.window_duration * sfreq)),
            "sampling_hz_native": sfreq,
            "samples_output": 360,
            "sampling_hz_output": 120.0,
            "outside_query_mutation_parity": "exact",
            "filter_warnings": sorted(warnings_seen),
            "prefix_no_later_data_guard": "passed",
        },
        "raw_load_seconds": load_seconds,
        "profiled_window_seconds": latencies,
        "median_window_seconds": float(np.median(latencies)),
        "forward_backward_batch64_seconds": times,
        "median_forward_backward_batch64_seconds": float(np.median(times)),
        "train_val_window_count": len(eligible_rows),
        "projected_train_val_window_transform_seconds": float(np.median(latencies))
        * len(eligible_rows),
        "elapsed_seconds": time.monotonic() - started,
        "profile_model_optimizer_updates": 0,
        "test_outputs_or_metrics_read": False,
        "projection_limits": "One timeline, duplicate examples only in throughput batch; timing not a model-quality estimate. Source-validation/IO/checkpoints add cost; source early stopping unknown.",
    }
    np.savez(
        out / "train_val_profile.npz",
        event_ids=selected.event_id.to_numpy(dtype=str),
        splits=selected.split.to_numpy(dtype=str),
        pre_scaling=values,
    )
    save_json(out / "profile.json", stats)
    return stats
