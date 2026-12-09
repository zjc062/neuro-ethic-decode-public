"""Event detection on frozen MEG embeddings with a same-access timing control."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

from ...artifact_paths import existing_path, renamed_path
from . import events
from .features import (
    build_query_schedule,
    content_outputs,
    encode_queries,
    head_arrays,
    score_heads,
)
from .heads import fit_heads

# Kept for code that imports the original schedule builder from this package.
query_manifest = build_query_schedule

DEFAULT_CONFIG = "settings/configs/brain2qwerty/continuous_detection.json"


def _read(path):
    return json.loads(Path(path).read_text())


def _detector_settings(path):
    config = _read(path)
    defaults = _read(Path(__file__).resolve().parents[3] / DEFAULT_CONFIG)
    if "development_clocks" not in config and (
        config.get("record") != defaults["record"]
        or config.get("clock_seconds") != defaults["clock_seconds"]
        or any(
            config.get(key) != value
            for key, value in defaults["previous_split_parameters"].items()
        )
    ):
        raise ValueError("Supply development_clocks for this recording and clock split")
    return {**defaults, **config}


def _write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def _native_state(config, support, device):
    import torch

    from ..decoder_training.decoding import BUTTON_MAPPING
    from .grid import load_grid_settings, native_data
    from .profile import first_sentence, load_readout, meg_events
    from .readout import native_sentence_parity

    xp, loaders, _ = native_data(load_grid_settings(config["grid_config"]))
    timeline = support["record"]["timeline"]
    if timeline != config["record"]:
        raise ValueError(
            f"Grid support refers to {timeline!r}, expected {config['record']!r}"
        )
    train_batch, train_segments = first_sentence(loaders["train"].dataset, timeline)
    model = load_readout(xp, train_batch, config["checkpoint"], device)
    retained = []
    for split in ("train", "val"):
        dataset = loaders[split].dataset
        batch, segments = (
            (train_batch, train_segments)
            if split == "train"
            else first_sentence(dataset, timeline)
        )
        for i, segment in enumerate(segments):
            direct = xp.data.neuro(
                meg_events(segment), start=segment.start, duration=segment.duration
            )
            if not torch.equal(direct, batch.data["neuro"][i]):
                raise ValueError(f"Grid extractor differs from native {split} window {i}")
        native_sentence_parity(
            model, batch.to(device), str(segments[0].trigger.extra["sentence_UID"])
        )
        for segment in loaders[split].dataset.segments:
            trigger = segment.trigger
            if str(trigger.timeline) == timeline:
                row = trigger.to_dict()
                row.update(trigger.extra)
                retained.append(
                    dict(
                        split=split,
                        time=float(row["start"]),
                        trial_id=int(row["trial_id"]),
                        code=int(BUTTON_MAPPING[row["button"]]),
                        button_uid=str(row["button_UID"]),
                    )
                )
    return dict(
        xp=xp,
        module=model,
        retained=retained,
        device=device,
        meg=meg_events(train_segments[0]),
        subject_id=train_batch.data["subject_id"][:1].to(device),
        positions=train_batch.data["channel_positions"][:1].to(device),
    )


@contextmanager
def _runtime(config):
    import torch

    from .profile import _deterministic

    device = torch.device(config["device"])
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config["learning"]["cpu_threads"])
        with _deterministic(device), torch.no_grad():
            support_path = renamed_path(
                config["support"], "grid_times_and_events.json", "support_manifest.json"
            )
            support = _read(support_path)
            state = _native_state(config, support, device)
            native = state["xp"].data
            prepared = events.prepare_support(
                support,
                clock_seconds=config["clock_seconds"],
                development_clocks=config["development_clocks"],
                before=-native.start,
                after=native.start + native.duration,
                timing_periods=config["timing_periods_seconds"],
                timing_cap=config["timing_cap_seconds"],
            )
        with _deterministic(device):
            yield prepared, state, build_query_schedule(prepared, state)
    finally:
        torch.set_num_threads(old_threads)


def _calibrate(prepared, scores, config):
    groups = [group for group in prepared["groups"] if group["role"] == "DEV"]
    intervals = config["threshold_intervals"]
    if type(intervals) is not int or intervals < 1:
        raise ValueError("threshold_intervals must be a positive integer")
    thresholds = [i / intervals for i in range(intervals + 1)]
    return {
        name: events.select_threshold(
            groups,
            {g["group_id"]: by_group[g["group_id"]] for g in groups},
            thresholds,
            min_separation=config["minimum_peak_separation_seconds"],
            tolerance=config["event_match_tolerance_seconds"],
        )
        for name, by_group in scores.items()
    }


def fit(config: str | Path = DEFAULT_CONFIG) -> dict:
    """Fit the two event heads and evaluate five frozen-content schedules.

    Parameters
    ----------
    config : str or pathlib.Path
        JSON with paths to the TRAIN/VAL grid, native experiment settings and
        validation-selected Brain2Qwerty checkpoint. Times are in seconds.
        Output includes grid and observed-onset embeddings in query schedule order.

    Returns
    -------
    dict
        VAL summaries for all five schedules, including count and token-edit errors.
    """
    import tempfile

    import numpy as np

    cfg = _detector_settings(config)
    out = Path(cfg["output"])
    if out.exists():
        raise FileExistsError(f"Choose a new detector output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        _runtime(cfg) as (prepared, state, query_schedule),
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
    ):
        folder = Path(tmp)
        embeddings = encode_queries(
            state, query_schedule["queries"], batch_size=cfg["batch_size"]
        )
        x, timing, target, eligible = head_arrays(
            prepared, query_schedule, embeddings, cfg["press_label_radius_seconds"]
        )
        heads = fit_heads(x, timing, target, eligible, cfg["learning"])
        scores = score_heads(
            heads, prepared, query_schedule, embeddings, cfg["press_label_radius_seconds"]
        )
        calibration = _calibrate(prepared, scores, cfg)
        _write(folder / "calibration.json", {"calibration": calibration})
        predictions = content_outputs(
            state, prepared, query_schedule, embeddings, scores, calibration, cfg
        )
        np.save(folder / "embeddings.npy", embeddings, allow_pickle=False)
        arrays = {
            f"{name}_{field}": state[field]
            for name, state in heads.items()
            for field in ("mean", "scale", "weight", "bias")
        }
        np.savez(folder / "fitted_heads.npz", **arrays)
        _write(folder / "query_schedule.json", query_schedule)
        _write(folder / "predictions.json", {"predictions": predictions})
        folder.rename(out)
    return predictions["summary"]


def validate(config: str | Path = DEFAULT_CONFIG) -> dict:
    """Replay saved head scores, threshold selection and content/event evaluation.

    Parameters
    ----------
    config : str or pathlib.Path
        Settings used for the original fit. Requires native data and checkpoint,
        the saved float32 embeddings shaped (n_queries, embedding_dim) and fit outputs.

    Returns
    -------
    dict
        Reconstructed descriptive VAL metrics after comparison with the saved predictions.
    """
    import numpy as np

    cfg = _detector_settings(config)
    folder = Path(cfg["output"])
    with _runtime(cfg) as (prepared, state, query_schedule):
        saved_queries = existing_path(
            folder / "query_schedule.json", "query_manifest.json"
        )
        if _read(saved_queries) != query_schedule:
            raise ValueError("Saved embeddings use a different native query order")
        embeddings = np.load(folder / "embeddings.npy", allow_pickle=False)
        if embeddings.ndim != 2 or len(embeddings) != len(query_schedule["queries"]):
            raise ValueError("Saved embedding dimensions do not match the native queries")
        with np.load(folder / "fitted_heads.npz", allow_pickle=False) as archive:
            heads = {
                name: {
                    key: archive[f"{name}_{key}"]
                    for key in ("weight", "bias", "mean", "scale")
                }
                for name in ("neural_plus_timing", "timing_only")
            }
        x, timing, _, keep = head_arrays(
            prepared, query_schedule, embeddings, cfg["press_label_radius_seconds"]
        )
        for name, features in (
            ("neural_plus_timing", np.column_stack((x, timing))),
            ("timing_only", timing),
        ):
            selected = features[keep].astype(np.float64)
            scale = selected.std(axis=0)
            scale[scale == 0] = 1.0
            if not np.array_equal(
                heads[name]["mean"], selected.mean(axis=0)
            ) or not np.array_equal(heads[name]["scale"], scale):
                raise ValueError(f"Saved {name} normalization does not match FIT support")
        scores = score_heads(
            heads, prepared, query_schedule, embeddings, cfg["press_label_radius_seconds"]
        )
        calibration = _calibrate(prepared, scores, cfg)
        if calibration != _read(folder / "calibration.json")["calibration"]:
            raise ValueError("Saved calibration differs from replay on DEV")
        predictions = content_outputs(
            state, prepared, query_schedule, embeddings, scores, calibration, cfg
        )
        if predictions != _read(folder / "predictions.json")["predictions"]:
            raise ValueError("Saved event and token metrics differ from VAL replay")
    return predictions["summary"]
