"""Reconstruct a recipient image from a donor’s voxels and paired random seeds.

NeuralBench owns the subject decoder, condition preparation and refinement
protocol. The pinned diffusion, transformer and caption libraries supply the
underlying model operators.
"""

import gc
import random
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import torch
from torch import nn
from torchvision import transforms


@contextmanager
def paired_rng(seed):
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        # Native unCLIP draws on both CPU and CUDA. DDIM ignores a generator kwarg.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def _configure_inference(config):
    from .mindeye2.backend import load_sgm

    load_sgm()
    seed = config["native"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = config["native"]["tf32"]


def strict_load(module, state, name):
    # No fallback to deepspeed, no unexplained missing/unexpected/shape keys.
    try:
        module.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise RuntimeError(f"Strict native state failed for {name}: {e}") from e
    module.eval().requires_grad_(False)


def refinement_state(module, state, expected_sigmas):
    """Restore the native denoiser buffer and omit its legacy nonpersistent text positions."""
    sigmas = module.denoiser.sigmas.detach().cpu()
    expected = expected_sigmas.detach().cpu()
    if (
        sigmas.dtype != expected.dtype
        or sigmas.shape != (1000,)
        or not torch.equal(sigmas, expected)
    ):
        raise ValueError("Incompatible refinement denoiser schedule")
    resolved = dict(state)
    stored = resolved.get("denoiser.sigmas")
    if stored is not None and (
        stored.dtype != sigmas.dtype or not torch.equal(stored.cpu(), sigmas)
    ):
        raise ValueError("The checkpoint uses a different denoiser schedule")
    resolved.setdefault("denoiser.sigmas", sigmas)
    key = "conditioner.embedders.0.transformer.text_model.embeddings.position_ids"
    if key in resolved:
        runtime = module.get_buffer(key).detach().cpu()
        stored = resolved[key].cpu()
        if (
            key in module.state_dict()
            or runtime.dtype != torch.int64
            or not torch.equal(runtime, torch.arange(77)[None])
            or stored.dtype != torch.float16
            or stored.shape != (1, 77)
            or not torch.isfinite(stored).all()
            or stored.min() < 0
            or stored.max() > 76
            or not (stored.diff() > 0).all()
            or not torch.allclose(stored.float(), runtime.float(), rtol=0, atol=1)
        ):
            raise ValueError("Incompatible historical CLIP token-position buffer")
        del resolved[key]
    return resolved


def checkpoint(path, key=None):
    """Read tensor weights on CPU and select the state dictionary for strict loading."""
    if not is_zipfile(path):
        raise ValueError(f"Expected a PyTorch ZIP checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if key is not None:
        if key not in state:
            raise RuntimeError(f"{path}: missing required checkpoint key {key}")
        state = state[key]
    return state


class RidgeRegression(nn.Module):
    def __init__(self, num_voxels, hidden):
        super().__init__()
        self.out_features = hidden
        self.linears = nn.ModuleList([nn.Linear(num_voxels, hidden)])

    def forward(self, x, subj_idx):
        return self.linears[subj_idx](x[:, 0]).unsqueeze(1)


class CLIPConverter(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(256, 257)
        self.linear2 = nn.Linear(1664, 1024)

    def forward(self, x):
        return self.linear2(self.linear1(x.permute(0, 2, 1)).permute(0, 2, 1))


def _params(filename):
    from importlib.resources import files

    from omegaconf import OmegaConf

    from . import mindeye2

    resource = files(mindeye2).joinpath("configs", filename)
    with resource.open(encoding="utf-8") as stream:
        return OmegaConf.to_container(OmegaConf.load(stream), resolve=True)


def _local_conditioners(c, params):
    """Change pretrained filesystem references only; native numerical configs unchanged."""
    p = deepcopy(params)
    external = Path(c["external_models"]).resolve()
    for emb in p["conditioner_config"]["params"]["emb_models"]:
        if emb["target"].endswith(".FrozenCLIPEmbedder"):
            asset = external / c["conditioners"]["clip"]
        elif "FrozenOpenCLIP" in emb["target"]:
            asset = external / c["conditioners"]["openclip"]
        else:
            continue
        if not asset.exists():
            raise FileNotFoundError(asset)
        emb.setdefault("params", {})["version"] = str(asset)
    return p


def _engine(c, kind):
    from sgm.models.diffusion import DiffusionEngine

    unclip = _params("unclip6.yaml")
    sampler = unclip.pop("sampler_config")
    sampler["params"]["num_steps"] = c["native"]["unclip_steps"]
    p = _local_conditioners(c, unclip if kind == "unclip" else _params("sd_xl_base.yaml"))
    engine = DiffusionEngine(**p, sampler_config=sampler)
    assets = Path(c["assets"])
    if kind == "unclip":
        state = checkpoint(assets / c["checkpoints"]["unclip"], "state_dict")
    else:
        from safetensors.torch import load_file

        state = load_file(str(assets / c["checkpoints"]["refinement"]))
        from sgm.util import instantiate_from_config

        denoiser_config = p["denoiser_config"]
        if denoiser_config[
            "target"
        ] != "sgm.modules.diffusionmodules.denoiser.DiscreteDenoiser" or denoiser_config[
            "params"
        ] != dict(
            num_idx=1000,
            scaling_config=dict(
                target="sgm.modules.diffusionmodules.denoiser_scaling.EpsScaling"
            ),
            discretization_config=dict(
                target="sgm.modules.diffusionmodules.discretizer.LegacyDDPMDiscretization"
            ),
        ):
            raise RuntimeError(
                "Refinement serialization exception requires the exact frozen native denoiser"
            )
        expected = instantiate_from_config(denoiser_config).sigmas
        state = refinement_state(engine, state, expected)
    strict_load(engine, state, kind)
    del state
    return engine.cuda(), p


class MindEyeVoxelModel(nn.Module):
    """Map subject-specific beta rows to the backbone and diffusion-prior feature spaces.

    Parameters
    ----------
    num_voxels : int
        Number of released voxel columns for this subject.
    hidden : int
        Width of the subject's ridge output in its original checkpoint.
    """

    def __init__(self, num_voxels, hidden=4096):
        super().__init__()
        from .mindeye2 import models

        self.ridge = RidgeRegression(num_voxels, hidden)
        self.backbone = models.BrainNetwork(
            h=hidden, in_dim=hidden, seq_len=1, clip_size=1664, out_dim=1664 * 256
        )
        prior = models.PriorNetwork(
            dim=1664,
            depth=6,
            dim_head=52,
            heads=32,
            causal=False,
            num_tokens=256,
            learned_query_mode="pos_emb",
        )
        self.diffusion_prior = models.BrainDiffusionPrior(
            net=prior,
            image_embed_dim=1664,
            condition_on_text_encodings=False,
            timesteps=100,
            cond_drop_prob=0.2,
            image_embed_scale=None,
        )

    @torch.no_grad()
    def forward(self, voxel):
        """Average reconstruction features over the three native repeats.

        Parameters
        ----------
        voxel : torch.Tensor
            One donor's three beta vectors, shaped (1, 3, num_voxels).

        Returns
        -------
        tuple of torch.Tensor
            The mean diffusion-prior input, projected image tokens and preview latent.
        """
        if voxel.ndim != 3 or voxel.shape[:2] != (1, 3):
            raise ValueError("Exactly three native repeats required per donor")
        voxel = voxel.to(next(self.parameters()).device)
        with torch.cuda.amp.autocast(dtype=torch.float16, enabled=voxel.is_cuda):
            for rep in range(3):
                ridge_features = self.ridge(voxel[:, [rep]], 0)
                prior_input, projected, preview = self.backbone(ridge_features)
                if rep == 0:
                    backbone, clipvoxels, blurry = prior_input, projected, preview[0]
                else:
                    backbone += prior_input
                    clipvoxels += projected
                    blurry += preview[0]
            backbone /= 3
            clipvoxels /= 3
            blurry /= 3
        return backbone, clipvoxels, blurry


class NativeUnrefined:
    """Generate a caption, latent preview and unCLIP reconstruction from a subject’s voxels."""

    def __init__(self, c, subject, num_voxels):
        from diffusers import AutoencoderKL
        from transformers import AutoProcessor

        self.settings = c["native"]
        _configure_inference(c)
        from .mindeye2.modeling_git import GitForCausalLMClipEmb

        assets = Path(c["assets"])
        self.model = MindEyeVoxelModel(num_voxels, c["native"]["hidden_dim"])
        path = assets / c["checkpoints"]["subject"].format(subject=subject)
        strict_load(self.model, checkpoint(path, "model_state_dict"), str(path))
        self.model.cuda()
        self.autoenc = AutoencoderKL(
            down_block_types=["DownEncoderBlock2D"] * 4,
            up_block_types=["UpDecoderBlock2D"] * 4,
            block_out_channels=[128, 256, 512, 512],
            layers_per_block=2,
            sample_size=256,
        )
        strict_load(
            self.autoenc,
            checkpoint(assets / c["checkpoints"]["autoencoder"]),
            "blurry autoencoder",
        )
        self.autoenc.cuda()
        git = str(Path(c["external_models"]) / c["conditioners"]["caption"])
        self.processor = AutoProcessor.from_pretrained(git, local_files_only=True)
        self.caption_model, loading = GitForCausalLMClipEmb.from_pretrained(
            git, local_files_only=True, output_loading_info=True
        )
        if any(
            loading.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        ):
            raise RuntimeError(
                f"GIT loading discrepancies require explicit diagnosis: {loading}"
            )
        self.caption_model.cuda().eval().requires_grad_(False)
        self.converter = CLIPConverter()
        strict_load(
            self.converter,
            checkpoint(
                assets / c["checkpoints"]["caption_converter"], "model_state_dict"
            ),
            "CLIP converter",
        )
        self.converter.cuda()
        self.engine, _ = _engine(c, "unclip")
        with torch.no_grad(), paired_rng(self.settings["seed"]):
            batch = dict(
                jpg=torch.randn(1, 3, 1, 1).cuda(),
                original_size_as_tuple=torch.ones(1, 2).cuda() * 768,
                crop_coords_top_left=torch.zeros(1, 2).cuda(),
            )
            self.vector_suffix = self.engine.conditioner(batch)["vector"].cuda()
        from .mindeye2.unclip import MindEyeUnclipSampler

        self.unclip = MindEyeUnclipSampler(self.engine, self.vector_suffix)
        self.resize = transforms.Resize((256, 256))

    @torch.no_grad()
    def generate(self, voxel, seeds):
        backbone, clipvoxels, blurry_latent = self.model(voxel)
        with torch.cuda.amp.autocast(dtype=torch.float16):
            with paired_rng(seeds["prior"]):
                prior = self.model.diffusion_prior.p_sample_loop(
                    backbone.shape,
                    text_cond=dict(text_embed=backbone),
                    cond_scale=self.settings["prior_condition_scale"],
                    timesteps=self.settings["prior_steps"],
                )
            with paired_rng(seeds["caption"]):
                ids = self.caption_model.generate(
                    pixel_values=self.converter(prior),
                    max_length=self.settings["caption_max_length"],
                )
                caption = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
            with paired_rng(seeds["unclip"]):
                pixels = self.unclip.decode(prior)
            with paired_rng(seeds["blurry"]):
                blurry = (
                    self.autoenc.decode(blurry_latent / 0.18215).sample / 2 + 0.5
                ).clamp(0, 1)
        # Native notebook resizes CPU half outputs, then converts to float.
        return dict(
            image=self.resize(pixels.cpu()).float(),
            blurry=self.resize(blurry.cpu()).float(),
            clipvoxels=clipvoxels.cpu(),
            caption=caption,
        )


class NativeRefinement:
    """Refine an unCLIP reconstruction with a caption-conditioned diffusion model."""

    def __init__(self, c):
        self.settings = c["native"]
        _configure_inference(c)
        from sgm.modules.encoders.modules import (
            FrozenCLIPEmbedder,
            FrozenOpenCLIPEmbedder2,
        )

        self.engine, p = _engine(c, "refinement")
        embs = p["conditioner_config"]["params"]["emb_models"]
        self.text1 = FrozenCLIPEmbedder(**embs[0]["params"]).cuda()
        self.text2 = FrozenOpenCLIPEmbedder2(**embs[1]["params"]).cuda()
        with torch.no_grad():
            batch = dict(
                txt="",
                original_size_as_tuple=torch.ones(1, 2).cuda() * 768,
                crop_coords_top_left=torch.zeros(1, 2).cuda(),
                target_size_as_tuple=torch.ones(1, 2).cuda() * 1024,
            )
            self.vector_suffix = self.engine.conditioner(batch)["vector"][
                :, -1536:
            ].cuda()
            batch["txt"] = c["native"]["negative_prompt"]
            out = self.engine.conditioner(batch)
            self.uc = dict(crossattn=out["crossattn"].cuda(), vector=out["vector"].cuda())
        self.engine.sampler.guider.scale = self.settings["refinement_scale"]

    @torch.no_grad()
    def generate(self, image256, caption, seed):
        if image256.shape != (1, 3, 256, 256):
            raise ValueError("Refinement must consume saved native 256px output")
        image = transforms.Resize((768, 768))(image256).float().cuda()
        from sgm.util import append_dims

        e = self.engine
        with (
            paired_rng(seed),
            torch.cuda.amp.autocast(dtype=torch.float16),
            e.ema_scope(),
        ):
            e.sampler.num_steps = self.settings["refinement_steps"]
            z = e.encode_first_stage(image * 2 - 1).repeat(1, 1, 1, 1)
            text1 = self.text1(caption)
            tokens, pooled = self.text2(caption)
            cond = dict(
                crossattn=torch.cat((text1, tokens), dim=-1),
                vector=torch.hstack((pooled, self.vector_suffix)),
            )
            noise = torch.randn_like(z)
            sigmas = e.sampler.discretization(e.sampler.num_steps).cuda()
            timepoint = self.settings["refinement_timepoint"]
            initial = (z + noise * append_dims(sigmas[-timepoint], z.ndim)) / torch.sqrt(
                1.0 + sigmas[0] ** 2.0
            )
            sigmas = sigmas[-timepoint:].repeat(1, 1)
            e.sampler.num_steps = sigmas.shape[-1] - 1
            noised, _, _, _, cond, uc = e.sampler.prepare_sampling_loop(
                initial, cond=cond, uc=self.uc, num_steps=e.sampler.num_steps
            )

            def denoiser(x, sigma, c):
                return e.denoiser(e.model, x, sigma, c)

            for t in range(e.sampler.num_steps):
                noised = e.sampler.sampler_step(
                    sigmas[:, t],
                    sigmas[:, t + 1],
                    denoiser,
                    noised,
                    cond=cond,
                    uc=uc,
                    gamma=0,
                )
            pixels = ((e.decode_first_stage(noised) + 1.0) / 2.0).clamp(0, 1)
        return transforms.Resize((256, 256))(pixels.cpu()).float()


def release_cuda():
    gc.collect()
    torch.cuda.empty_cache()
