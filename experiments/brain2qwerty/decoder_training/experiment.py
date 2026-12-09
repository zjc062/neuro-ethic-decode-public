"""Configure the pooled SpanishBCBL model and its keystroke windows.

The released settings are adapted from Brain2Qwerty v1, copyright Meta
Platforms, Inc. and affiliates. See the accompanying CC BY-NC 4.0 LICENSE.
"""

from copy import deepcopy
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from pydantic import BaseModel

from neuraltrain.losses import BaseLoss
from neuraltrain.models import BaseModelConfig
from neuraltrain.optimizers import LightningOptimizer

from . import read_settings
from .decoding import ALPHABET, BUTTON_MAPPING
from .loaders import KeystrokeWindows
from .model import CharacterErrorRate, KeystrokeDecoder


class KeystrokeExperiment(BaseModel):
    """A single-device pooled character decoder with sentence-level context.

    Attributes
    ----------
    data : KeystrokeWindows
        Recording, fold assignment and feature extractors shared across stages.
    brain_model_config, transformer_config : BaseModelConfig
        NeuralTrain layer descriptions saved with the experiment's splits.
    optimizer : LightningOptimizer
        Minibatch optimizer and step scheduler used for this fit.
    """

    data: KeystrokeWindows
    brain_model_config: BaseModelConfig
    transformer_config: BaseModelConfig
    loss: BaseLoss
    optimizer: LightningOptimizer
    seed: int = 33
    n_epochs: int = 300
    patience: int = 30
    grad_max_norm: float | None = None
    log_every_n_steps: int = 5

    @staticmethod
    def recipe(
        dataset: str | Path,
        cache: str | Path,
        output: str | Path,
        training: dict | None = None,
        participant_aliases: dict[str, str] | None = None,
    ) -> dict:
        """Resolve run directories and the native character labels in the configured recipe."""
        recipe = (
            deepcopy(training) if training is not None else read_settings()["training"]
        )
        dataset_path = str(Path(dataset).resolve())
        cache_path = str(Path(cache).resolve())
        data = recipe["data"]
        for transform in data["transforms"]:
            if transform["name"] == "SpanishBCBLPreprocessing":
                transform["participant_aliases"] = (
                    participant_aliases
                    if participant_aliases is not None
                    else read_settings()["participant_aliases"]
                )
        data["study"].update(
            path=dataset_path,
            infra={"folder": cache_path},
            infra_timelines={"folder": cache_path, "cluster": None},
        )
        data["neuro"]["infra"] = {"folder": cache_path, "cluster": None}
        data["feature"]["predefined_mapping"] = dict(BUTTON_MAPPING)
        data["num_classes"] = len(ALPHABET)
        return {
            **recipe,
            "devices": 1,
            "save_checkpoints": True,
            "output_dir": str(Path(output).resolve()),
        }

    def build_model(self, training_batches) -> KeystrokeDecoder:
        """Build the recording-specific input layer and 29-character decoder."""
        n_sensors = next(iter(training_batches)).data["neuro"].shape[1]
        encoder, transformer = KeystrokeDecoder.build_layers(
            self.brain_model_config, self.transformer_config, n_sensors
        )
        return KeystrokeDecoder(
            encoder,
            transformer,
            self.loss.build(),
            {"CER": CharacterErrorRate()},
            self.optimizer,
        )

    def prediction_trainer(self, output: Path, recorder, *, first_batch_only: bool):
        """Evaluate the complete split on one device or its first profiling batch."""
        return pl.Trainer(
            accelerator="auto",
            devices=1,
            max_epochs=self.n_epochs,
            gradient_clip_val=self.grad_max_norm,
            log_every_n_steps=self.log_every_n_steps,
            use_distributed_sampler=False,
            callbacks=[recorder],
            limit_test_batches=1 if first_batch_only else 1.0,
            logger=CSVLogger(str(output), name="logs"),
            default_root_dir=str(output),
        )
