"""Profile the frozen native decoder on complete sentences and clock-grid windows."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from neuralset.dataloader import Batch, SegmentDataset
    from neuralset.events.etypes import Event
    from neuralset.segments import Segment

    from ..decoder_training.experiment import KeystrokeExperiment
    from ..decoder_training.model import KeystrokeDecoder


import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from ...artifact_paths import existing_path
from .schedules import clock_schedule


def first_sentence(dataset: SegmentDataset, timeline: str) -> tuple[Batch, list[Segment]]:
    """Collect the first complete retained sentence from a native recording.

    Parameters
    ----------
    dataset : neuralset.SegmentDataset
        Single-split dataset of native keystroke segments in loader order.
    timeline : str
        Native recording identifier.

    Returns
    -------
    batch : neuralset.Batch
        MEG windows and features for every retained key in this sentence.
    segments : list of Segment
        Native segments in the same order as the batch's first dimension.
    """
    same = []
    first_uid = None
    for i, segment in enumerate(dataset.segments):
        trigger = segment.trigger
        if trigger is None:
            raise ValueError("A retained keystroke segment is missing its trigger")
        if str(trigger.timeline) != timeline:
            continue
        uid = str(trigger.extra["sentence_UID"])
        if first_uid is None:
            first_uid = uid
        if uid == first_uid:
            same.append((i, segment))
    if not same:
        raise ValueError(f"No retained sentence on timeline {timeline!r}")
    return dataset.collate_fn([dataset[i] for i, _ in same]), [seg for _, seg in same]


def meg_events(segment: Segment) -> list[Event]:
    """Select the recording supplying a keystroke segment's MEG samples.

    Parameters
    ----------
    segment : neuralset.segments.Segment
        Keystroke window on one recording.

    Returns
    -------
    list of Event
        The single native MEG event for the recording.
    """
    events = [event for event in segment.ns_events if event.type == "Meg"]
    if len(events) != 1:
        raise ValueError("A retained query must have exactly one MEG recording")
    return events


def load_readout(
    xp: KeystrokeExperiment,
    train_batch: Batch,
    checkpoint: str | Path,
    device: torch.device | str,
) -> KeystrokeDecoder:
    """Load the validation-selected native encoder, Transformer and 29-class head.

    Parameters
    ----------
    xp : KeystrokeExperiment
        Native experiment with the checkpoint's architecture and loss.
    train_batch : neuralset.Batch
        TRAIN features used to establish the input sensor geometry.
    checkpoint : str or Path
        Selected Lightning checkpoint.
    device : torch.device or str
        Destination device for inference.

    Returns
    -------
    KeystrokeDecoder
        The initialized checkpoint in evaluation mode.
    """
    from ..decoder_training.native import load_model

    return load_model(checkpoint, xp, [train_batch]).to(device).eval()


@contextmanager
def _deterministic(device):
    """Use the native deterministic inference settings for this profile."""
    import torch

    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8":
            raise ValueError("CUDA profile requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=False,
            deterministic=True,
            allow_tf32=False,
        ):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)


def _sync(device):
    if device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)


def _split_readout(
    module, xp, batch, segments, times, counts, token_budget, device, split
):
    import torch

    from .readout import batch_for, encode, native_sentence_parity, packet_invariance

    timings = {}
    _sync(device)
    start = time.monotonic()
    batch = batch.to(device)
    uid = str(batch.segments[0].trigger.extra["sentence_UID"])
    _, native = native_sentence_parity(module, batch, uid)
    _sync(device)
    timings["complete_native_sentence_parity_seconds"] = time.monotonic() - start

    start = time.monotonic()
    meg = meg_events(segments[0])
    windows = torch.stack(
        [
            xp.data.neuro(meg, start=t + xp.data.start, duration=xp.data.duration)
            for t in times
        ]
    )
    windows = windows.to(device)
    ids = batch.data["subject_id"]
    positions = batch.data["channel_positions"]
    for values in (ids, positions):
        if not all(torch.equal(value, values[0]) for value in values):
            raise ValueError(
                "Selected native sentence changes participant or sensor geometry"
            )
    ids = ids[:1].expand(len(times), *ids.shape[1:]).clone()
    positions = positions[:1].expand(len(times), *positions.shape[1:]).clone()
    _sync(device)
    timings["grid_window_extraction_seconds"] = time.monotonic() - start

    start = time.monotonic()
    embeddings = encode(module, batch_for(windows, ids, positions, split + "|fixture"))
    _sync(device)
    timings["grid_encoder_with_direct_parity_seconds"] = time.monotonic() - start

    start = time.monotonic()
    fixtures = [
        {"group_id": f"{split}|fixture-count-{n}", "indices": list(range(n))}
        for n in counts
    ]
    arbitrary = packet_invariance(module, embeddings, fixtures, token_budget)
    _sync(device)
    timings["variable_count_packet_invariance_seconds"] = time.monotonic() - start
    return dict(
        native_sentence=native,
        arbitrary_count_fixture=arbitrary,
        grid_times=times,
        timing=timings,
    )


def profile_readout(
    config: str
    | Path = "settings/configs/brain2qwerty/continuous_detection_profile.json",
) -> dict:
    """Profile frozen native readout on complete TRAIN and VAL sentences and grid windows.

    Parameters
    ----------
    config : str or Path
        JSON with native grid configuration, validation-selected checkpoint, inference
        device, output directory, clock width in seconds and fixture lengths in tokens.

    Returns
    -------
    dict
        Per-split tensor/logit parity, fixture counts, elapsed seconds, and peak GPU
        memory in bytes for CUDA runs. The output directory also receives the
        report and the 10-second clock groups used for downstream readout.
    """
    import torch

    from .grid import load_grid_settings, native_data

    started = time.monotonic()
    cfg = json.loads(Path(config).read_text())
    grid_cfg = load_grid_settings(cfg["grid_config"])
    support_path = existing_path(
        Path(grid_cfg["output"]) / "grid_times_and_events.json", "support_manifest.json"
    )
    support = json.loads(support_path.read_text())
    timeline = str(support["record"]["timeline"])
    if timeline != str(grid_cfg["record"]["timeline"]):
        raise ValueError("Grid support belongs to a different recording")
    if any(cell["block"]["split"] not in ("train", "val") for cell in support["cells"]):
        raise ValueError("Profile support must contain only TRAIN and VAL queries")
    groups = clock_schedule(support, cfg["clock_chunk_seconds"])
    counts = cfg["fixture_token_counts"]
    if (
        not counts
        or len(set(counts)) != len(counts)
        or min(counts) < 0
        or max(counts) < 1
    ):
        raise ValueError(
            "Specify distinct nonnegative fixture counts including at least one positive count"
        )
    device = torch.device(cfg["device"])
    timings = {}
    with _deterministic(device):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        begin = time.monotonic()
        xp, loaders, _ = native_data(grid_cfg)
        timings["native_loader_and_full_ID_join_seconds"] = time.monotonic() - begin

        begin = time.monotonic()
        sources = {}
        for split in ("train", "val"):
            batch, segments = first_sentence(loaders[split].dataset, timeline)
            for k, segment in enumerate(segments):
                direct = xp.data.neuro(
                    meg_events(segment), start=segment.start, duration=segment.duration
                )
                if not torch.equal(direct, batch.data["neuro"][k]):
                    raise ValueError(
                        "Native extraction disagrees with the retained sentence tensors"
                    )
            sources[split] = (batch, segments)
        timings["native_sentence_tensor_load_and_parity_seconds"] = (
            time.monotonic() - begin
        )

        begin = time.monotonic()
        module = load_readout(xp, sources["train"][0], cfg["checkpoint"], device)
        _sync(device)
        timings["native_checkpoint_model_load_seconds"] = time.monotonic() - begin
        parity = {}
        for split, (batch, segments) in sources.items():
            times = [
                t
                for cell in support["cells"]
                if cell["block"]["split"] == split
                for t in cell["grid"]
            ][: max(counts)]
            if len(times) != max(counts) or times != sorted(times):
                raise ValueError(
                    f"Expected at least {max(counts)} ordered grid queries in {split}"
                )
            parity[split] = _split_readout(
                module,
                xp,
                batch,
                segments,
                times,
                counts,
                cfg["maximum_group_tokens"],
                device,
                split,
            )
    timings["whole_profile_seconds"] = time.monotonic() - started
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    clocks = {
        "groups": groups,
        "grid_times_and_events_file": str(support_path),
        "origin": "recording raw_start",
        "width_seconds": cfg["clock_chunk_seconds"],
        "known_perception_unknown_mask": True,
    }
    (output / "clock_support.json").write_text(
        json.dumps(clocks, indent=2, allow_nan=False) + "\n"
    )
    result = {
        "status": "passed",
        "checkpoint": str(cfg["checkpoint"]),
        "parity": parity,
        "timing": timings,
        "device": str(device),
        "TEST_tensor_queries": False,
        "clock_support": "clock_support.json",
        "peak_GPU_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "fixtures_are_correctness_only": True,
        "neural_weights_changed": False,
        "detector_fitted": False,
        "content_competence_established": False,
    }
    (output / "profile_complete.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result
