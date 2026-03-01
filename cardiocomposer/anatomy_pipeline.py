"""AnatomyPipeline -- pure inference pipeline for guided diffusion sampling and VAE decoding."""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from cardiocomposer.utils.sample_utils import get_sigmas_karras, sample_euler_ancestral_mask


class AnatomyPipeline(nn.Module):
    """Pure inference pipeline. Holds VAE, conditioner, mask encoder, and
    a guided diffusion denoiser. sample() runs the full generation loop."""

    def __init__(
        self,
        VAE: nn.Module,
        guided_diffusion,
        mask_encoder: Optional[nn.Module] = None,
        conditioner: Optional[nn.Module] = None,
        noise_dim: list = [3, 32, 32, 32],
        k_steps: int = 50,
        sigma_min: float = 0.01,
        sigma_max: float = 80,
        rho: float = 1,
        partial_t: float = None,
        decode_bsz: int = 1,
    ):
        super().__init__()
        self.VAE = VAE
        self.guided_diffusion = guided_diffusion
        self.mask_encoder = mask_encoder
        self.AnatomyConditioner = conditioner
        self.noise_dim = noise_dim
        self.partial_t = partial_t
        self.decode_bsz = decode_bsz

        # Precompute sigmas — register_buffer so they move with .to(device)
        sigmas = get_sigmas_karras(k_steps, sigma_min, sigma_max, rho)
        if partial_t is not None:
            crop = max(int(partial_t * len(sigmas)), 1)
            sigmas = sigmas[-crop:]
        self.register_buffer("sigmas", sigmas)

    def prepare_latent(
        self,
        seed: Float[Tensor, "batch tissues height width depth"],
        mask: Optional[Float[Tensor, "batch 1 lat_h lat_w lat_d"]],
    ):
        """Prepare latent tensors for sampling."""
        sampling_shape = [seed.shape[0]] + list(self.noise_dim)
        noise = torch.randn(sampling_shape, device=seed.device) * self.sigmas[0]
        latents_clean = None

        if self.partial_t is not None:
            with torch.inference_mode():
                latents_clean = self.VAE.get_ldm_inputs(seed.float())
                latents_start = latents_clean + noise
        else:
            latents_start = noise

        if mask is not None:
            with torch.inference_mode():
                latents_clean, _ = self.VAE.encode(seed.float())

        return latents_start, latents_clean

    def decode(
        self,
        latents: Float[Tensor, "batch latent_ch lat_h lat_w lat_d"],
        decode_bsz: int = 1,
    ) -> Float[Tensor, "batch tissues height width depth"]:
        """Decode latents to voxel space in chunks."""
        with torch.no_grad():
            n_rounds = math.ceil(latents.shape[0] / decode_bsz)
            chunks = []
            for n in range(n_rounds):
                latents_round = latents[n * decode_bsz : (n + 1) * decode_bsz]
                out = self.VAE.decode(latents_round)
                chunks.append(out)
        return torch.cat(chunks, dim=0)

    def sample(
        self,
        seed: Float[Tensor, "batch tissues height width depth"],
    ) -> Dict:
        """Full sampling with guidance."""
        if self.AnatomyConditioner is not None:
            encodings = self.AnatomyConditioner({"x": seed})
        else:
            encodings = {}

        mask = self.mask_encoder(seed) if self.mask_encoder is not None else None

        latents_start, latents_clean = self.prepare_latent(seed, mask)

        # Cache any required measurements for guidance
        self.guided_diffusion.init_seed(seed, mask)

        latents = sample_euler_ancestral_mask(
            model=self.guided_diffusion,
            x=latents_start,
            mask=mask,
            latents_0=latents_clean,
            sigmas=self.sigmas,
            extra_args={"cond": encodings, "seed": seed},
            disable=False,
        )

        x_hat = self.decode(latents, self.decode_bsz)
        self.guided_diffusion.sampling_end_callback(x_hat, encodings)

        return {
            "x_hat": x_hat,
            "latents": latents,
        }
