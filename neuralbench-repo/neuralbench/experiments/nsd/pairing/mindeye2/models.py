"""Neural modules for the released MindEye2 40-session reconstruction checkpoints.

Adapted from MedARC-AI/MindEyeV2, commit c1847188200e075b960ad6b87333e51ea17be1b1.
Copyright (c) 2023 MedARC. See LICENSE-MindEye2.txt.
"""

import torch
from dalle2_pytorch import DiffusionPrior
from dalle2_pytorch.dalle2_pytorch import (
    MLP,
    CausalTransformer,
    SinusoidalPosEmb,
    prob_mask_like,
)
from diffusers.models.vae import Decoder
from einops.layers.torch import Rearrange
from torch import nn


class BrainNetwork(nn.Module):
    """Decode repeated subject-specific ridge features into reconstruction tokens.

    The released backbone uses alternating feature and token mixers followed
    by the CLIP and blurry-image heads. The native parameter names are part of
    the subject checkpoint format.
    """

    def __init__(self, h, in_dim, out_dim, seq_len, clip_size, n_blocks=4, drop=0.15):
        super().__init__()
        if in_dim != h:
            raise ValueError(
                "The paired MindEye2 checkpoints use ridge inputs of hidden width"
            )
        self.clip_size = clip_size
        self.mixer_blocks1 = nn.ModuleList(self._mixer(h, drop) for _ in range(n_blocks))
        self.mixer_blocks2 = nn.ModuleList(
            self._mixer(seq_len, drop) for _ in range(n_blocks)
        )
        self.backbone_linear = nn.Linear(h * seq_len, out_dim)
        self.clip_proj = nn.Sequential(
            nn.LayerNorm(clip_size),
            nn.GELU(),
            nn.Linear(clip_size, clip_size),
            nn.LayerNorm(clip_size),
            nn.GELU(),
            nn.Linear(clip_size, clip_size),
            nn.LayerNorm(clip_size),
            nn.GELU(),
            nn.Linear(clip_size, clip_size),
        )
        self.blin1 = nn.Linear(h * seq_len, 4 * 28 * 28)
        self.bdropout = nn.Dropout(0.3)
        self.bnorm = nn.GroupNorm(1, 64)
        self.bupsampler = Decoder(
            in_channels=64,
            out_channels=4,
            up_block_types=["UpDecoderBlock2D"] * 3,
            block_out_channels=[32, 64, 128],
            layers_per_block=1,
        )
        self.b_maps_projector = nn.Sequential(
            nn.Conv2d(64, 512, 1, bias=False),
            nn.GroupNorm(1, 512),
            nn.ReLU(True),
            nn.Conv2d(512, 512, 1, bias=False),
            nn.GroupNorm(1, 512),
            nn.ReLU(True),
            nn.Conv2d(512, 512, 1),
        )

    @staticmethod
    def _mixer(width, dropout):
        return nn.Sequential(
            nn.LayerNorm(width),
            nn.Sequential(
                nn.Linear(width, width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width, width),
            ),
        )

    def forward(self, x):
        feature_residual = x
        token_residual = x.transpose(1, 2)
        for feature_mixer, token_mixer in zip(self.mixer_blocks1, self.mixer_blocks2):
            feature_residual = feature_mixer(x) + feature_residual
            token_residual = (
                token_mixer(feature_residual.transpose(1, 2)) + token_residual
            )
            x = token_residual.transpose(1, 2)
        hidden = x.flatten(1)
        tokens = self.backbone_linear(hidden).reshape(len(hidden), -1, self.clip_size)
        projected = self.clip_proj(tokens)
        blurry = (
            self.bdropout(self.blin1(hidden)).reshape(len(hidden), 64, 7, 7).contiguous()
        )
        blurry = self.bnorm(blurry)
        maps = self.b_maps_projector(blurry).flatten(2).transpose(1, 2)
        return tokens, projected, (self.bupsampler(blurry), maps)


class BrainDiffusionPrior(DiffusionPrior):
    """Use the DALL·E 2 DDIM sampler with MindEye2's native output scale."""

    @torch.no_grad()
    def p_sample_loop(self, shape, text_cond, *, timesteps, cond_scale=1.0):
        if not 0 < timesteps < self.noise_scheduler.num_timesteps:
            raise ValueError(
                "The reconstruction prior requires a reduced-step DDIM schedule"
            )
        return self.p_sample_loop_ddim(
            shape, text_cond, timesteps=timesteps, cond_scale=cond_scale
        )


class PriorNetwork(nn.Module):
    """Condition DALL·E 2 attention on MindEye2 brain and image token sequences.

    MindEye2 pairs one learned position per image token with a noncausal
    transformer. The pinned DALL·E 2 Attention modules expose causality as
    a Boolean attribute independent of their parameters.
    """

    def __init__(
        self, dim, depth, dim_head, heads, causal, num_tokens, learned_query_mode
    ):
        super().__init__()
        if learned_query_mode != "pos_emb":
            raise ValueError(
                "The paired inference checkpoints use learned positional queries"
            )
        self.dim = dim
        self.num_tokens = num_tokens
        self.self_cond = False
        self.to_time_embeds = nn.Sequential(
            nn.Sequential(SinusoidalPosEmb(dim), MLP(dim, dim)),
            Rearrange("b (n d) -> b n d", n=1),
        )
        self.learned_query = nn.Parameter(torch.randn(num_tokens, dim) * dim**-0.5)
        self.causal_transformer = CausalTransformer(
            dim=dim, depth=depth, dim_head=dim_head, heads=heads
        )
        for attention, _ in self.causal_transformer.layers:
            attention.causal = causal
        self.null_brain_embeds = nn.Parameter(torch.randn(num_tokens, dim))
        self.null_image_embed = nn.Parameter(torch.randn(num_tokens, dim))

    def forward_with_cond_scale(self, *args, cond_scale=1.0, **kwargs):
        prediction = self(*args, **kwargs)
        if cond_scale == 1.0:
            return prediction
        unconditioned = self(
            *args, brain_cond_drop_prob=1.0, image_cond_drop_prob=1.0, **kwargs
        )
        return unconditioned + (prediction - unconditioned) * cond_scale

    def forward(
        self,
        image_embed,
        diffusion_timesteps,
        *,
        text_embed=None,
        brain_embed=None,
        self_cond=None,
        brain_cond_drop_prob=0.0,
        text_cond_drop_prob=None,
        image_cond_drop_prob=0.0,
    ):
        brain = text_embed if text_embed is not None else brain_embed
        drop = (
            brain_cond_drop_prob if text_cond_drop_prob is None else text_cond_drop_prob
        )
        batch = image_embed.shape[0]
        brain_mask = prob_mask_like((batch,), 1 - drop, device=image_embed.device)
        image_mask = prob_mask_like(
            (batch,), 1 - image_cond_drop_prob, device=image_embed.device
        )
        brain = torch.where(
            brain_mask[:, None, None], brain, self.null_brain_embeds.to(brain.dtype)
        )
        image = torch.where(
            image_mask[:, None, None],
            image_embed,
            self.null_image_embed.to(image_embed.dtype),
        )
        times = self.to_time_embeds(diffusion_timesteps.to(image_embed.dtype))
        tokens = torch.cat((brain, times, image + self.learned_query), dim=1)
        return self.causal_transformer(tokens)[:, -self.num_tokens :, :]
