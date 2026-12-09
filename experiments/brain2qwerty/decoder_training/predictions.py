"""Sentence-level exports adapted from Meta's Brain2Qwerty v1 test callback.

The original code is distributed under CC BY-NC 4.0. See the accompanying LICENSE.
"""

import json
import tempfile
from pathlib import Path
from typing import TypedDict

import torch
from lightning.pytorch.callbacks import Callback

from .decoding import ALPHABET


class _SentenceOutput(TypedDict):
    pred: list[int]
    typed: list[int]
    true: str
    logits: list[list[float]]


class SentencePredictions(Callback):
    """Collect ordered predictions for each SpanishBCBL sentence presentation.

    Parameters
    ----------
    save_dir : str or pathlib.Path, optional
        Destination for the callbacks directory. Defaults to the trainer's
        logger directory or the current directory when no logger is configured.
    check_forward : bool
        Recompute the contextual readout from the sensor batch when profiling
        validation and compare it with the logits emitted by the test step.

    Attributes
    ----------
    sentences : dict
        One record per sentence UID, containing the displayed cue, typed and
        predicted key classes, and a row of logits for each observed key.
    key_targets : list of tuple
        Key UID and typed class for every retained key in loader order.
    """

    def __init__(
        self, save_dir: str | Path | None = None, *, check_forward: bool = False
    ):
        super().__init__()
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.check_forward = check_forward
        self.sentences: dict[str, _SentenceOutput] = {}
        self.key_targets: list[tuple[str, int]] = []

    def on_test_epoch_start(self, trainer, pl_module):
        self.sentences.clear()
        self.key_targets.clear()

    def on_test_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        logits, labels = outputs
        if (
            logits.shape != (len(batch.segments), len(ALPHABET))
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Expected 29 finite logits for every retained keystroke")
        if self.check_forward:
            with torch.inference_mode():
                direct = pl_module.contextual_logits(batch, pl_module(batch))
            if not torch.equal(direct, logits):
                raise ValueError("Contextual readout and test-step logits differ")

        predicted = logits.argmax(dim=1).tolist()
        for segment, prediction, label, values in zip(
            batch.segments, predicted, labels.tolist(), logits.tolist(), strict=True
        ):
            trigger = segment.trigger
            uid = trigger.extra["sentence_UID"]
            if uid not in self.sentences:
                self.sentences[uid] = {
                    "pred": [],
                    "typed": [],
                    "true": getattr(trigger, "sentence", "") or "",
                    "logits": [],
                }
            sentence = self.sentences[uid]
            sentence["pred"].append(prediction)
            sentence["typed"].append(label)
            sentence["logits"].append(values)
            self.key_targets.append((str(trigger.extra["button_UID"]), label))

    def on_test_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        base = self.save_dir or getattr(trainer.logger, "save_dir", None) or "."
        directory = Path(base) / "callbacks"
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, delete=False
        ) as stream:
            json.dump(self.sentences, stream, indent=4, allow_nan=False)
        Path(stream.name).replace(directory / "test_all_sentences.json")
