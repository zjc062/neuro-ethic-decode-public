"""Offline regressions for the opt-in THINGS paper target and its native consumer."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from neuralbench.experiment_config import build_experiment_configs
from neuralbench.main import Experiment
from neuralset.events import etypes


def test_composed_things_paper_target(tmp_path, monkeypatch, patch_config):
    monkeypatch.setenv("NEURALSET_STUDY_FOLDER", str(tmp_path))
    patch_config(
        DATA_DIR=str(tmp_path),
        CACHE_DIR=str(tmp_path / "cache"),
        SAVE_DIR=str(tmp_path / "results"),
        CLUSTER=None,
        WANDB_HOST="",
        N_CPUS=1,
        SLURM_PARTITION="",
    )
    args = dict(model="eegnet", quiet=True)
    default = build_experiment_configs("eeg", "image", **args)[0]
    paper = build_experiment_configs("eeg", "image", dataset="things_eeg2_clip", **args)[
        0
    ]
    assert default["data.target.model_name"] == "facebook/dinov2-giant"
    assert default["brain_model_output_size"] == 1536
    assert paper["brain_model_output_size"] == 512
    assert paper["data.study"] == default["data.study"]
    assert (
        paper["data.trigger_event_type"] == default["data.trigger_event_type"] == "Image"
    )
    assert paper["loss"] == default["loss"]
    source = tmp_path / "Gifford2022Large"
    source.mkdir()
    paper["data.study.source.path"] = str(source)
    target = Experiment(**paper).data.target
    from neuralbench.extractors import ThingsPaperCLIP

    assert isinstance(target, ThingsPaperCLIP)


class ImageProcessor:
    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        assert all(im.mode == "RGB" for im in images)
        # Include native dimensions to catch an extra resize before the processor.
        pixels = [[*im.getpixel((0, 0)), *im.size] for im in images]
        return {"pixel_values": torch.tensor(pixels, dtype=torch.float32)}


class ProjectedModel(torch.nn.Module):
    def __init__(self, wrapped):
        super().__init__()
        self.wrapped = wrapped

    def get_image_features(self, *, pixel_values):
        assert not self.training and pixel_values.device.type == "cpu"
        projection = pixel_values.repeat(1, 103)[:, :512]
        return SimpleNamespace(pooler_output=projection) if self.wrapped else projection


@pytest.mark.parametrize("wrapped", [False, True], ids=["tensor", "model-output"])
def test_native_image_targets_match_paper_recipe(tmp_path, monkeypatch, wrapped):
    from transformers import AutoProcessor, CLIPModel

    from neuralbench.extractors import ThingsPaperCLIP

    processor = ImageProcessor()
    model = ProjectedModel(wrapped)
    load_processor = Mock(return_value=processor)
    load_model = Mock(return_value=model)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", load_processor)
    monkeypatch.setattr(CLIPModel, "from_pretrained", load_model)

    events = []
    pixels = []
    # Identical basenames in different splits must yield different vectors.
    for split, size, mode, color in [
        ("training_images", (7, 3), "L", 31),
        ("test_images", (4, 9), "RGBA", (12, 23, 54, 80)),
    ]:
        path = tmp_path / split / "synthetic" / "example.png"
        path.parent.mkdir(parents=True)
        Image.new(mode, size, color).save(path)
        events.append(
            etypes.Image(start=0, duration=1, timeline="test", filepath=str(path))
        )
        with Image.open(path) as image:
            pixels.append(image.convert("RGB"))

    extractor = ThingsPaperCLIP(
        device="cpu",
        aggregation="trigger",
        revision="fixture-release",
        infra={"folder": tmp_path / "cache"},
    )
    extractor.prepare(events)
    vectors = np.stack(list(extractor._get_data(events)))
    with torch.inference_mode():
        direct = model.get_image_features(**processor(images=pixels, return_tensors="pt"))
        if wrapped:
            direct = direct.pooler_output
        expected = torch.nn.functional.normalize(direct, dim=-1)
    for image in pixels:
        image.close()

    assert vectors.shape == (2, 512)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(vectors, expected.numpy(), atol=1e-7)
    assert not torch.allclose(expected[0], expected[1])
    for index in (1, 0):
        event = events[index]
        vector = extractor(
            event, start=event.start, duration=event.duration, trigger=event
        )
        torch.testing.assert_close(torch.as_tensor(vector), expected[index])

    pin = dict(revision="fixture-release", local_files_only=True)
    load_processor.assert_called_once_with(
        "openai/clip-vit-base-patch32", use_fast=False, **pin
    )
    load_model.assert_called_once_with("openai/clip-vit-base-patch32", **pin)
