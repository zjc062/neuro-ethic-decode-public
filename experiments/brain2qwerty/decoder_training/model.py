"""Pooled MEG keystroke encoder and sentence-level character readout.

Adapted from Brain2Qwerty v1, copyright Meta Platforms, Inc. and affiliates.
The accompanying LICENSE contains the original CC BY-NC 4.0 terms.
"""

from __future__ import annotations

import lightning.pytorch as pl
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchmetrics import Metric

from .decoding import ALPHABET


def model_settings() -> tuple[dict, dict]:
    """Return the released convolutional encoder and sentence Transformer settings."""
    hidden = 2048
    merger = dict(
        n_virtual_channels=270,
        per_subject=True,
        embed_ref=False,
        fourier_emb_config=dict(n_freqs=None, total_dim=hidden, n_dims=2),
        dropout=0.2,
        usage_penalty=1.0,
    )
    encoder = dict(
        name="SimpleConvTimeAgg",
        hidden=hidden,
        initial_linear=512,
        depth=8,
        kernel_size=3,
        dilation_period=3,
        skip=True,
        batch_norm=True,
        gelu=True,
        relu_leakiness=0.01,
        scale=0.1,
        dropout_input=0.2,
        conv_dropout=0.5,
        time_agg_out="att",
        subject_layers_config={},
        merger_config=merger,
    )
    context = dict(name="TransformerEncoder", depth=4, heads=2, alibi_pos_bias=True)
    return encoder, context


class CharacterErrorRate(Metric):
    """Average the normalized edit distance across evaluated minibatches.

    The released trainer treats the sequence of keystrokes in each minibatch
    as one string and gives that minibatch one vote in the epoch average.
    """

    total_distance: torch.Tensor
    total_length: torch.Tensor

    def __init__(self):
        super().__init__()
        self.add_state("total_distance", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_length", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
        import Levenshtein

        def characters(ids):
            return "".join(ALPHABET[k] for k in ids.tolist() if 0 <= k < len(ALPHABET))

        truth = characters(y_true)
        prediction = characters(y_pred.argmax(dim=1))
        self.total_distance += Levenshtein.distance(prediction, truth) / max(
            1, len(truth)
        )
        self.total_length += 1

    def compute(self) -> torch.Tensor:
        return self.total_distance / self.total_length.clamp_min(1)


class KeystrokeDecoder(pl.LightningModule):
    """Decode MEG windows in the context of a typed sentence.

    Parameters
    ----------
    model : torch.nn.Module
        Spatial and temporal encoder producing one vector per keystroke. Its
        ``out_channels`` attribute supplies the contextual representation width.
    transformer : torch.nn.Module
        Bidirectional sentence encoder accepting padded vectors and a valid-token mask.
    loss : torch.nn.Module
        Objective applied to contextual character logits and integer key labels.
    metrics : dict of str to torchmetrics.Metric
        Released validation and test metrics, ordinarily character error rate.
    optimizer : neuraltrain.optimizers.LightningOptimizer
        Optimizer and step scheduler configuration used during fitting.
    x_name, y_name : str
        Names of the MEG signal and key-label tensors in a NeuralSet batch.
    checkpoint_path : pathlib.Path, optional
        Original experiment provenance recorded in older Lightning checkpoints.
    """

    def __init__(
        self,
        model,
        transformer,
        loss,
        metrics,
        optimizer,
        x_name="neuro",
        y_name="feature",
        checkpoint_path=None,
    ):
        super().__init__()
        # These attribute names are part of the released checkpoint format.
        self.model = model
        self.transformer = transformer
        self.linear = nn.Linear(model.out_channels, len(ALPHABET))
        self.x_name = x_name
        self.y_name = y_name
        self.loss = loss
        self.optimizer = optimizer
        self.checkpoint_path = checkpoint_path
        self.metrics = nn.ModuleDict()
        for name, metric in metrics.items():
            for split in ("val", "test"):
                self.metrics[f"{split}_{name}"] = metric
        self.save_hyperparameters("x_name", "y_name", "checkpoint_path")

    @staticmethod
    def build_layers(encoder_config, transformer_config, n_sensors):
        """Construct the NeuralTrain encoder and matching sentence Transformer."""
        width = encoder_config.hidden
        encoder = encoder_config.build(n_sensors, width)
        return encoder, transformer_config.build(dim=width)

    def initialize_encoder(self, train_loader):
        """Initialize lazy sensor projections using the first training minibatch."""
        self.eval()
        with torch.no_grad():
            self(next(iter(train_loader)))
        self.train()
        for block in self.modules():
            for name, parameter in list(block.named_parameters(recurse=False)):
                if isinstance(parameter, nn.UninitializedParameter):
                    block.register_parameter(name, nn.Parameter(torch.empty(1)))

    def forward(self, batch):
        """Encode each window independently in its original keystroke order."""
        data = batch.data
        return self.model(
            data[self.x_name], data["subject_id"], data["channel_positions"]
        )

    def contextual_logits(self, batch, embeddings):
        """Return character logits grouped by sentence in first-appearance order."""
        sentences = {}
        for position, segment in enumerate(batch.segments):
            sentence = segment.trigger.extra["sentence_UID"]
            sentences.setdefault(sentence, []).append(position)
        return self._read_sentences(
            [embeddings[positions] for positions in sentences.values()]
        )

    def sentence_logits(self, embeddings):
        """Read out one sentence represented by its ordered keystroke embeddings."""
        return self._read_sentences([embeddings])

    def _read_sentences(self, groups):
        # The released readout allocates its padded tensor in the default float dtype.
        padded = pad_sequence(groups, batch_first=True).to(torch.get_default_dtype())
        lengths = torch.tensor([len(group) for group in groups], device=padded.device)
        mask = (
            torch.arange(padded.shape[1], device=padded.device)[None, :]
            < lengths[:, None]
        )
        return self.linear(self.transformer(padded, mask=mask)[mask])

    # Archived Brain2Qwerty readout scripts call this method on a restored model.
    _transformer_forward = contextual_logits

    def _step(self, batch, split):
        targets = batch.data[self.y_name].squeeze(1)
        logits = self.contextual_logits(batch, self(batch))
        loss = self.loss(logits, targets)
        logging = dict(on_epoch=True, prog_bar=True, batch_size=len(logits))
        self.log(f"{split}_loss", loss, on_step=split == "train", **logging)
        for name, metric in self.metrics.items():
            if name.startswith(split + "_"):
                metric.update(logits, targets)
                self.log(name, metric, on_step=False, **logging)
        return loss, logits, targets

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")[0]

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")[1:]

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")[1:]

    def configure_optimizers(self):
        steps = self.trainer.estimated_stepping_batches
        return self.optimizer.build(self.parameters(), total_steps=steps)
