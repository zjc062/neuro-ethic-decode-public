# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import typing as tp
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from exca import MapInfra
from pydantic import Field

import neuralset as ns


def things_image_key(filepath: str | Path) -> str:
    """Return the split/concept/filename key used in the THINGS image table."""
    parts = Path(filepath).parts
    if (
        len(parts) < 3
        or parts[-3] not in {"training_images", "test_images"}
        or ".." in parts
    ):
        raise ValueError(
            f"Expected a THINGS split/concept/filename path, got {filepath!r}"
        )
    return "/".join(parts[-3:])


class ThingsPaperCLIP(ns.extractors.BaseStatic):
    """Extract one CLIP image target per THINGS stimulus.

    The processor reads each image at its native dimensions. The frozen vision
    encoder projects the processed image into the shared image-text space.
    Repeated EEG trials for the same stimulus reuse its cached target.

    Parameters
    ----------
    device : {"auto", "cpu", "cuda"}
        Device for inference. With ``"auto"``, use CUDA when available.
    batch_size : int
        Number of distinct images encoded together on a cache miss.

    Attributes
    ----------
    model_name : str
        The CLIP ViT-B/32 checkpoint used to construct the image targets.
    revision : str
        Checkpoint revision shared by the image processor and encoder.
    """

    event_types: tp.Literal["Image"] = "Image"
    requirements: tp.ClassVar[tuple[str, ...]] = ("transformers>=4.29.2",)
    model_name: tp.Literal["openai/clip-vit-base-patch32"] = (
        "openai/clip-vit-base-patch32"
    )
    revision: tp.Literal["3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"] = (
        "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    )
    device: tp.Literal["auto", "cpu", "cuda"] = "auto"
    batch_size: int = Field(default=32, gt=0)
    infra: MapInfra = MapInfra(version="v1")

    @property
    def _clip_device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    @cached_property
    def _clip_components(self) -> tuple[tp.Any, tp.Any]:
        from transformers import AutoProcessor, CLIPModel

        kwargs = {"revision": self.revision, "local_files_only": True}
        processor = AutoProcessor.from_pretrained(
            self.model_name, use_fast=False, **kwargs
        )
        model = (
            CLIPModel.from_pretrained(self.model_name, **kwargs)
            .to(self._clip_device)
            .eval()
        )
        return processor, model

    @infra.apply(
        item_uid=lambda event: things_image_key(event.filepath),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
        cache_type="MemmapArrayFile",
    )
    def _get_data(self, events: tp.Sequence[ns.events.Event]) -> tp.Iterator[np.ndarray]:
        for start in range(0, len(events), self.batch_size):
            processor, model = self._clip_components
            # BaseExtractor dispatches only events matching this extractor's event_types.
            batch = tp.cast(
                tp.Sequence[ns.events.etypes.Image],
                events[start : start + self.batch_size],
            )
            images = [event.read().convert("RGB") for event in batch]
            try:
                pixels = processor(images=images, return_tensors="pt")["pixel_values"]
            finally:
                for image in images:
                    image.close()
            with torch.inference_mode():
                projected = model.get_image_features(
                    pixel_values=pixels.to(self._clip_device)
                )
                if not isinstance(projected, torch.Tensor):
                    projected = projected.pooler_output
                if projected.shape != (len(batch), 512):
                    raise ValueError(
                        f"Expected one 512-D CLIP projection per image, got {projected.shape}"
                    )
                vectors = projected.float()
                norms = torch.linalg.vector_norm(vectors, dim=-1)
                if not torch.isfinite(norms).all() or (norms <= 0).any():
                    raise ValueError(
                        "CLIP produced a zero or nonfinite projected image vector"
                    )
                vectors = torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
            yield from vectors

    def get_static(self, event: ns.events.Event) -> torch.Tensor:
        """Return the stimulus's unit-length 512-dimensional float32 embedding."""
        return torch.tensor(next(iter(self._get_data([event]))))


class SleepOnsetTargetExtractor(ns.extractors.BaseStatic):
    """Compute the time-to-N2-onset target dynamically from the segment's ``stop``.

    Reads the absolute ``n2_onset`` timestamp from a ``SleepOnsetMarker``
    event (emitted by :class:`~neuralbench.transforms.AddSleepOnsetTargets`)
    and returns ``clip(n2_onset - segment.stop, 0, cap_s)``.  Computing the
    target from the actual segment boundary -- rather than reading a value
    baked into the event at transform time -- guarantees the label always
    matches the EEG window being fed to the model, even if the segmenter's
    ``duration`` or ``stride`` changes.

    Parameters
    ----------
    event_types : str or tuple of str
        Type of event(s) to read the ``n2_onset`` field from.  Defaults to
        ``"SleepOnsetMarker"``.
    cap_s : float
        Maximum target value; values larger than this are clipped (matches
        the competition spec where targets are capped at 10 minutes
        pre-onset).
    """

    event_types: str | tuple[str, ...] = "SleepOnsetMarker"
    cap_s: float = 600.0

    def prepare(self, obj: tp.Any) -> None:
        pass

    def get_static(self, event: ns.events.Event) -> torch.Tensor:
        """Unused: ``_get_timed_arrays`` is overridden to depend on the segment bounds."""
        raise NotImplementedError

    def _get_timed_arrays(
        self, events: list[ns.events.Event], start: float, duration: float
    ) -> tp.Iterable[ns.base.TimedArray]:
        stop = start + duration
        for event in events:
            n2_onset = float(event._get_field_or_extra("n2_onset"))
            time_to_onset = np.clip(n2_onset - stop, 0.0, self.cap_s)
            embedding = torch.tensor([time_to_onset], dtype=torch.float32)
            yield ns.base.TimedArray(
                frequency=0,
                duration=event.duration,
                start=event.start,
                data=embedding.numpy(),
            )
