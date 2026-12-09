# Copyright 2022 Microsoft Research and The HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0
"""Condition GIT captions on MindEye2's predicted visual tokens.

The captioning method follows the BrainCaptioning adaptation in MedARC's
MindEye2. The GIT decoder and text generation come from Transformers 4.37.2.
See LICENSE-Apache-2.0.txt and LICENSE-MindEye2.txt for attribution.
"""

from torch import nn
from transformers import GitForCausalLM
from transformers.modeling_outputs import BaseModelOutput


class NeuralCLIPPrefix(nn.Module):
    """Supply the predicted CLIP sequence as the visual encoder output.

    Parameters
    ----------
    image_encoder : transformers.GitVisionModel
        Vision encoder from the GIT checkpoint. Its parameters retain their
        original names so the complete released checkpoint can be loaded.
    """

    def __init__(self, image_encoder):
        super().__init__()
        self.vision_model = image_encoder.vision_model
        self.vision_model.embeddings._non_persistent_buffers_set.discard("position_ids")

    def forward(self, pixel_values):
        return BaseModelOutput(last_hidden_state=pixel_values.squeeze(1))


class GitForCausalLMClipEmb(GitForCausalLM):
    """Generate captions from a batch of neural CLIP sequences.

    The MindEye2 converter supplies 257 visual tokens of width 1024 per NSD
    image. GIT projects them into its text embedding space before decoding.
    The released checkpoint stores position IDs for both its text and vision
    embeddings.
    """

    def __init__(self, config):
        super().__init__(config)
        self.git.embeddings._non_persistent_buffers_set.discard("position_ids")
        self.git.image_encoder = NeuralCLIPPrefix(self.git.image_encoder)

    def forward(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is not None:
            if pixel_values.ndim != 3:
                raise ValueError(
                    "Expected visual tokens shaped (batch, tokens, channels)"
                )
            # GIT dispatches a single visual stream on four axes.
            pixel_values = pixel_values.unsqueeze(1)
        return super().forward(input_ids=input_ids, pixel_values=pixel_values, **kwargs)
