"""Configure the pooled SpanishBCBL model and its keystroke windows.

The released settings are adapted from Brain2Qwerty v1, copyright Meta
Platforms, Inc. and affiliates. See the accompanying CC BY-NC 4.0 LICENSE.
"""

from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from pydantic import BaseModel

from neuraltrain.losses import BaseLoss
from neuraltrain.models import BaseModelConfig
from neuraltrain.optimizers import LightningOptimizer

from .decoding import ALPHABET, BUTTON_MAPPING
from .loaders import KeystrokeWindows
from .model import CharacterErrorRate, KeystrokeDecoder, model_settings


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
    def recipe(dataset: str | Path, cache: str | Path, output: str | Path) -> dict:
        """Construct the shared paper recipe for training and saved-grid replay."""
        dataset, cache, output = (
            str(Path(path).resolve()) for path in (dataset, cache, output)
        )
        encoder, transformer = model_settings()
        return dict(
            seed=33,
            n_epochs=300,
            patience=30,
            devices=1,
            save_checkpoints=True,
            output_dir=output,
            data=dict(
                study=dict(
                    name="Pinet2024Meg",
                    path=dataset,
                    infra=dict(folder=cache),
                    infra_timelines=dict(folder=cache, cluster=None),
                ),
                transforms=[
                    dict(name="SpanishBCBLPreprocessing"),
                    dict(name="Brain2QwertyV1Splitter", seed=1),
                ],
                neuro=dict(
                    name="MegExtractor",
                    frequency=50,
                    filter=(0.1, 20.0),
                    baseline=(0.0, 0.2),
                    apply_proj=False,
                    clamp=5,
                    scaler="RobustScaler",
                    allow_maxshield=True,
                    mne_cpus=4,
                    infra=dict(folder=cache, cluster=None),
                ),
                feature=dict(
                    name="LabelEncoder",
                    aggregation="trigger",
                    predefined_mapping=dict(BUTTON_MAPPING),
                    event_types="Keystroke",
                    event_field="button",
                    return_one_hot=False,
                ),
                num_classes=len(ALPHABET),
                start=-0.2,
                duration=0.5,
                batch_size=64,
                val_batch_size=2048,
                test_batch_size=2048,
                num_workers=0,
                pin_memory=True,
                persistent_workers=False,
            ),
            brain_model_config=encoder,
            transformer_config=transformer,
            loss=dict(name="CrossEntropyLoss"),
            optimizer=dict(
                name="LightningOptimizer",
                optimizer=dict(name="AdamW", lr=5e-5, kwargs=dict(weight_decay=1e-4)),
                scheduler=dict(
                    name="OneCycleLR", kwargs=dict(max_lr=5e-5, pct_start=0.1)
                ),
                interval="step",
            ),
        )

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
