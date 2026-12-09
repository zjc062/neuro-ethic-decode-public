# Adapted from Brain2Qwerty. Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: CC-BY-NC-4.0. See LICENSE in this directory.
"""Prepare MEG windows grouped by typed sentence for the SpanishBCBL decoder."""

from __future__ import annotations

from collections import defaultdict
from itertools import cycle, islice
from typing import Any, Iterator, Sequence

import pandas as pd
import pydantic
import torch
from torch.utils.data import DataLoader, Sampler

import neuralset as ns
from neuralset.events.study import EventsTransform
from neuralset.extractors.base import BaseStatic
from neuralset.extractors.neuro import ChannelPositions, MneRaw

from . import sentences  # noqa: F401  Register the transforms named in frozen configs.
from .study import Pinet2024Meg


class ChannelPositions2D(ChannelPositions):
    """Project the recording's MEG sensor locations to the paper's 2D layout."""

    def model_post_init(self, context: Any) -> None:
        # NeuralSet's standard ChannelPositions rejects 2D layouts for MEG.
        # Its layout projection and normalization are shared with the EEG extractor.
        BaseStatic.model_post_init(self, context)
        if self.neuro is not None:
            if self.event_types not in ("MneRaw", self.neuro.event_types):
                raise ValueError(
                    "The sensor layout and signal must use the same event type"
                )
            self._neuro = self.neuro


class SentenceGroupedDistributedSampler(Sampler[int]):
    """Assign each presentation's keystrokes to a single distributed rank.

    Parameters
    ----------
    segments : sequence of Segment
        Retained windows in dataset order, with a sentence UID on each trigger.
    seed : int
        Starting seed used when shuffling group order across training epochs.
    shuffle : bool
        Shuffle whole presentations while retaining the original order of their keys.
    """

    def __init__(self, segments: Sequence, seed: int = 0, shuffle: bool = False) -> None:
        groups: dict[str, list[int]] = defaultdict(list)
        for position, segment in enumerate(segments):
            uid = segment.trigger.extra.get("sentence_UID", str(position))
            groups[uid].append(position)
        self._sentences = tuple(groups.values())
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Use a new deterministic group order for this epoch."""
        self.epoch = epoch

    def _partition(self) -> tuple[list[int], int]:
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            workers = torch.distributed.get_world_size()
        else:
            rank, workers = 0, 1
        order: Sequence[int]
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(len(self._sentences), generator=generator).tolist()
        else:
            order = range(len(self._sentences))
        shard = [idx for i in order[rank::workers] for idx in self._sentences[i]]
        target = max(
            sum(len(self._sentences[i]) for i in order[worker::workers])
            for worker in range(workers)
        )
        return shard, target

    def __len__(self) -> int:
        return self._partition()[1]

    def __iter__(self) -> Iterator[int]:
        shard, target = self._partition()
        if len(shard) < target:
            return islice(cycle(shard), target)
        return iter(shard)


class KeystrokeWindows(pydantic.BaseModel):
    """Build loaders of keystroke-aligned windows for each SpanishBCBL data split.

    Attributes
    ----------
    study : Pinet2024Meg
        SpanishBCBL recording and behavioral event source.
    transforms : list of EventsTransform
        Ordered event preparation and sentence split loaded from the experiment settings.
    neuro, feature : BaseExtractor
        MEG signal extractor and fixed-order key label encoder.
    start, duration : float
        Window offset relative to the key onset and window length, in seconds.
    """

    model_config = pydantic.ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    study: Pinet2024Meg
    transforms: list[EventsTransform] = pydantic.Field(default_factory=list)
    neuro: ns.extractors.BaseExtractor
    feature: ns.extractors.BaseExtractor
    num_classes: int = 29
    start: float = -0.2
    duration: float = 0.5
    batch_size: int = 128
    val_batch_size: int = 2048
    test_batch_size: int = 2048
    num_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False

    def build_events(self) -> pd.DataFrame:
        """Return the standardized study events with presentation and split identities."""
        events = self.study.run()
        for transform in self.transforms:
            events = transform.run(events)
        return ns.events.standardize_events(events)

    def build(
        self,
        *,
        events: pd.DataFrame | None = None,
        expected_counts: dict[str, int] | None = None,
    ) -> dict[str, DataLoader]:
        """Prepare the four feature extractors and build loaders for available splits.

        Parameters
        ----------
        events : pandas.DataFrame, optional
            Standardized split and presentation table returned by `build_events`.
        expected_counts : dict of str to int, optional
            Expected number of retained keystroke windows for each split.
        """
        if events is None:
            events = self.build_events()
        if not isinstance(self.neuro, MneRaw):
            raise TypeError("The MEG sensor layout requires an MneRaw signal extractor")
        positions = ChannelPositions2D(neuro=self.neuro)
        subject_ids = ns.extractors.LabelEncoder(event_types="Meg", event_field="subject")
        # ChannelPositions.prepare first prepares its signal extractor on the same recordings.
        positions.prepare(events)
        self.feature.prepare(events)
        subject_ids.prepare(events)
        extractors = {
            "neuro": self.neuro,
            "feature": self.feature,
            "subject_id": subject_ids,
            "channel_positions": positions,
        }
        loaders = {}
        counts = {}
        batch_sizes = {
            "train": self.batch_size,
            "val": self.val_batch_size,
            "test": self.test_batch_size,
        }
        keystrokes = events["type"] == "Keystroke"
        for split, size in batch_sizes.items():
            mask = keystrokes & (events["split"] == split)
            windows = ns.segments.list_segments(
                events, mask, start=self.start, duration=self.duration
            )
            if not windows:
                continue
            dataset = ns.SegmentDataset(
                extractors=extractors, segments=windows, remove_incomplete_segments=True
            )
            if expected_counts is not None:
                counts[split] = len(dataset)
            loaders[split] = DataLoader(
                dataset,
                batch_size=size,
                sampler=SentenceGroupedDistributedSampler(dataset.segments),
                collate_fn=dataset.collate_fn,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                persistent_workers=self.persistent_workers,
            )
        if expected_counts is not None and counts != expected_counts:
            raise ValueError(
                f"SpanishBCBL loader counts differ from the pooled cohort: {counts}"
            )
        return loaders
