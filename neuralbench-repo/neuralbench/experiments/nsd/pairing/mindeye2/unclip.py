"""MindEye2 image sampling for a single participant, donor and recipient seed.

Adapted from MedARC MindEye2 unCLIP reconstruction at c184718 (MIT).
"""

import torch


class MindEyeUnclipSampler:
    """Decode predicted CLIP image tokens using the released MindEye2 sampler.

    Parameters
    ----------
    engine : sgm.models.diffusion.DiffusionEngine
        Loaded unCLIP diffusion model, sampler, and first-stage pixel decoder.
    size_condition : torch.Tensor
        Frozen size and crop condition shared by the aligned and mismatched arms.
    """

    def __init__(self, engine, size_condition):
        self.engine = engine
        self.size_condition = size_condition

    @torch.no_grad()
    def decode(self, tokens):
        """Sample one reconstruction under the caller's paired random seed.

        Parameters
        ----------
        tokens : torch.Tensor
            One predicted image with shape (1, image tokens, CLIP dimensions).

        Returns
        -------
        torch.Tensor
            Decoded RGB pixels scaled and clamped to the unit interval.
        """
        if tokens.ndim != 3 or tokens.shape[0] != 1:
            raise ValueError("The paired unCLIP sampler expects a single recipient")
        with torch.cuda.amp.autocast(dtype=torch.float16), self.engine.ema_scope():
            # The native sampler draws the initial latent on CPU, then draws the
            # unconditional tokens and both additional noise terms on the model device.
            latent = torch.randn(1, 4, 96, 96, device="cpu").to(tokens.device)
            conditioned = {"crossattn": tokens, "vector": self.size_condition}
            unconditional = {
                "crossattn": torch.randn_like(tokens),
                "vector": self.size_condition,
            }
            noise = torch.randn_like(latent)
            sampler = self.engine.sampler
            sigma = sampler.discretization(sampler.num_steps)[0]
            offset = torch.randn(1, device=latent.device).reshape(1, 1, 1, 1)
            initial = (
                latent + (noise + 0.04 * offset) * sigma.to(latent.device)
            ) / torch.sqrt(1.0 + sigma**2)

            def denoise(x, sigma, condition):
                return self.engine.denoiser(self.engine.model, x, sigma, condition)

            sample = sampler(denoise, initial, cond=conditioned, uc=unconditional)
            return (self.engine.decode_first_stage(sample) * 0.8 + 0.2).clamp(0, 1)
