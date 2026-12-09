"""Parity against native MindEye2 notebook operations (MedARC-AI/MindEyeV2)."""

import torch
from torchvision import transforms

from .native import paired_rng


@torch.no_grad()
def reference_unrefined(native, voxel, seeds):
    model, voxel = native.model, voxel.cuda()
    clip_convert, clip_text_model = native.converter, native.caption_model
    processor, autoenc = native.processor, native.autoenc
    with torch.cuda.amp.autocast(dtype=torch.float16):
        for rep in range(3):
            voxel_ridge = model.ridge(voxel[:, [rep]], 0)  # 0th index of subj_list
            backbone0, clip_voxels0, blurry_image_enc0 = model.backbone(voxel_ridge)
            if rep == 0:
                clip_voxels = clip_voxels0
                backbone = backbone0
                blurry_image_enc = blurry_image_enc0[0]
            else:
                clip_voxels += clip_voxels0
                backbone += backbone0
                blurry_image_enc += blurry_image_enc0[0]
        clip_voxels /= 3
        backbone /= 3
        blurry_image_enc /= 3
        with paired_rng(seeds["prior"]):
            prior_out = model.diffusion_prior.p_sample_loop(
                backbone.shape,
                text_cond=dict(text_embed=backbone),
                cond_scale=native.settings["prior_condition_scale"],
                timesteps=native.settings["prior_steps"],
            )
        with paired_rng(seeds["caption"]):
            pred_caption_emb = clip_convert(prior_out)
            generated_ids = clip_text_model.generate(
                pixel_values=pred_caption_emb,
                max_length=native.settings["caption_max_length"],
            )
            generated_caption = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )
        with paired_rng(seeds["unclip"]):
            pixels = native.unclip.decode(prior_out[[0]])
        with paired_rng(seeds["blurry"]):
            blurred_image = (
                autoenc.decode(blurry_image_enc / 0.18215).sample / 2 + 0.5
            ).clamp(0, 1)
    return dict(
        image=transforms.Resize((256, 256))(pixels.cpu()).float(),
        blurry=transforms.Resize((256, 256))(blurred_image.cpu()).float(),
        clipvoxels=clip_voxels.cpu(),
        caption=generated_caption[0],
        backbone=backbone,
        blurry_latent=blurry_image_enc,
    )


@torch.no_grad()
def reference_refined(native, image256, caption, seed):
    base_engine = native.engine
    base_text_embedder1, base_text_embedder2 = native.text1, native.text2
    image = transforms.Resize((768, 768))(image256).float().cuda()
    prompt, vector_suffix = caption, native.vector_suffix
    crossattn_uc, vector_uc = native.uc["crossattn"], native.uc["vector"]
    num_samples, img2img_timepoint = 1, native.settings["refinement_timepoint"]
    device = torch.device("cuda")
    from sgm.util import append_dims

    def denoiser(x, sigma, c):
        return base_engine.denoiser(base_engine.model, x, sigma, c)

    with (
        paired_rng(seed),
        torch.cuda.amp.autocast(dtype=torch.float16),
        base_engine.ema_scope(),
    ):
        base_engine.sampler.num_steps = native.settings["refinement_steps"]
        assert image.shape[-1] == 768
        z = base_engine.encode_first_stage(image * 2 - 1).repeat(num_samples, 1, 1, 1)

        openai_clip_text = base_text_embedder1(prompt)
        clip_text_tokenized, clip_text_emb = base_text_embedder2(prompt)
        clip_text_emb = torch.hstack((clip_text_emb, vector_suffix))
        clip_text_tokenized = torch.cat((openai_clip_text, clip_text_tokenized), dim=-1)
        c = {
            "crossattn": clip_text_tokenized.repeat(num_samples, 1, 1),
            "vector": clip_text_emb.repeat(num_samples, 1),
        }
        uc = {
            "crossattn": crossattn_uc.repeat(num_samples, 1, 1),
            "vector": vector_uc.repeat(num_samples, 1),
        }

        noise = torch.randn_like(z)
        sigmas = base_engine.sampler.discretization(base_engine.sampler.num_steps).to(
            device
        )
        init_z = (
            z + noise * append_dims(sigmas[-img2img_timepoint], z.ndim)
        ) / torch.sqrt(1.0 + sigmas[0] ** 2.0)
        sigmas = sigmas[-img2img_timepoint:].repeat(num_samples, 1)

        base_engine.sampler.num_steps = sigmas.shape[-1] - 1
        noised_z, _, _, _, c, uc = base_engine.sampler.prepare_sampling_loop(
            init_z, cond=c, uc=uc, num_steps=base_engine.sampler.num_steps
        )
        for timestep in range(base_engine.sampler.num_steps):
            noised_z = base_engine.sampler.sampler_step(
                sigmas[:, timestep],
                sigmas[:, timestep + 1],
                denoiser,
                noised_z,
                cond=c,
                uc=uc,
                gamma=0,
            )
        samples_z_base = noised_z
        samples_x = base_engine.decode_first_stage(samples_z_base)
        samples = torch.clamp((samples_x + 1.0) / 2.0, min=0.0, max=1.0)
    return transforms.Resize((256, 256))(samples[0].cpu()[None]).float()


def compare(left, right, label):
    checks = {}
    for key in ("image", "blurry", "clipvoxels"):
        if key in left:
            a, b = left[key].float(), right[key].float()
            max_error = float((a - b).abs().max())
            # Identical same-device kernels with identical seeds should be bitwise equal.
            if not torch.equal(a, b):
                raise RuntimeError(
                    f"{label}/{key}: native forward parity failed, max_abs={max_error}"
                )
            checks[key] = dict(bitwise_equal=True, max_abs=max_error)
    if "caption" in left and left["caption"] != right["caption"]:
        raise RuntimeError(f"{label}: generated caption parity failed")
    return checks
