"""Guidance

Classes:
    Guidance — base class (stores diffusion + VAE)
    IdentityGuidance — passthrough (no guidance)
    LossGuidance — gradient-based posterior guidance with full-resolution VAE decode
    NullGuidance — two-pass classifier-free guidance base
    ClassifierFreeGuidance — CFG with zero unconditional conditioning
    AdaptiveNullMorphGuidance — CFG with symmetric re-encoding
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from cardiocomposer.guidance.loss import AnatomicLoss
from cardiocomposer.utils.encoder_utils import append_dims
from cardiocomposer.utils.sample_utils import straight_estimator_softmax


class Guidance(nn.Module):
    """Base guidance class wrapping the diffusion denoiser.

    All guidance classes receive ``diffusion`` and ``VAE`` as explicit
    constructor args (injected by the engine at instantiation time).
    Subclasses that don't need a particular component simply absorb it
    via **kwargs.
    """

    def __init__(
        self,
        diffusion: nn.Module,
        VAE: nn.Module,
        loss_fns: Dict[str, AnatomicLoss] = {},
        softmax_temp: float = 1.0,
        hardmax_temp: float = 1.0,
        weight: float = 1,
        **kwargs,
    ):
        super().__init__()
        self.diffusion = diffusion
        self.VAE = VAE
        self.loss_fns = nn.ModuleDict(loss_fns)
        self.weight = weight
        self.softmax_temp = softmax_temp
        self.hardmax_temp = hardmax_temp
        self.log_vars = {}
        self.seed_cache = {}

    def forward(
        self,
        x: Float[Tensor, "batch channels height width depth"],
        sigma: Float[Tensor, " batch"],
        **kwargs,
    ) -> Float[Tensor, "batch channels height width depth"]:
        if self.weight == 0: #Skip guidance if weight is 0
            return self.diffusion(x, sigma, **kwargs)
        else:
            return self.compute_denoised(x, sigma, **kwargs)

    def compute_denoised(
        self,
        x: Float[Tensor, "batch channels height width depth"],
        sigma: Float[Tensor, " batch"],
        **kwargs,
    ) -> Float[Tensor, "batch channels height width depth"]:
        raise NotImplementedError

    def init_seed(self, seed, mask, **kwargs):
        """Reset log_vars and cache seed targets from loss_fns."""
        self.log_vars = {}
        self.seed_cache = {}
        with torch.inference_mode(False):
            for name, fn in self.loss_fns.items():
                target, domain = fn.compute_target_encoding(seed)
                self.seed_cache[name] = {"target": target.clone(), "domain": domain}

    @torch.autocast("cuda", enabled=False)
    def decode_to_voxel(self, denoised_latent):
        """Full-resolution VAE decode -> softmax voxel."""
        logits = self.VAE.decode(denoised_latent)
        return straight_estimator_softmax(logits, self.softmax_temp, self.hardmax_temp)

    def store_vars(self, vars: Dict[str, Tensor]):
        """Minimal logging: accumulate scalars across steps."""
        for key, value in vars.items():
            val = value.unsqueeze(0).cpu().detach()
            if key not in self.log_vars:
                self.log_vars[key] = val
            else:
                self.log_vars[key] = torch.cat([self.log_vars[key], val], dim=0)

    def compute_sampling_loop_vars(self):
        """Accumulate log variables from the sampling loop."""
        return self.log_vars

    def sampling_end_callback(self, denoised_voxel, encodings, **kwargs):
        """Hook called after the sampling loop completes."""
        pass


class IdentityGuidance(Guidance):
    """Passthrough — no guidance applied."""

    def forward(
        self,
        x: Float[Tensor, "batch channels height width depth"],
        sigma: Float[Tensor, " batch"],
        **kwargs: Any,
    ) -> Float[Tensor, "batch channels height width depth"]:
        return self.diffusion(x, sigma, **kwargs)


class NullGuidance(Guidance):
    """Two-pass classifier-free guidance base.

    Runs conditional and unconditional diffusion passes, blends via
    CFG weighting: x_cfg = x_uncond + w * (x_cond - x_uncond).
    Unlike LossGuidance which computes gradients, CFG directly
    interpolates between the conditional and unconditional denoised outputs.
    Subclasses implement compute_null_cond() for the unconditional strategy.
    """

    def forward(
        self,
        x: Float[Tensor, "batch channels height width depth"],
        sigma: Float[Tensor, " batch"],
        **kwargs: Any,
    ) -> Float[Tensor, "batch channels height width depth"]:
        if self.weight == 1:
            return self.diffusion(x, sigma, **kwargs)
        else:
            return self.compute_denoised(x, sigma, **kwargs)

    def compute_denoised(
        self,
        noised_latent: Float[Tensor, "batch channels height width depth"],
        sigma: Float[Tensor, " batch"],
        **kwargs: Any,
    ) -> Float[Tensor, "batch channels height width depth"]:
        noised_latent = noised_latent.detach().clone()
        denoised_cond = self.diffusion(noised_latent, sigma, **kwargs)

        cond = kwargs["cond"]
        null_cond = self.compute_null_cond(cond, denoised_cond)
        denoised_uncond = self.diffusion(noised_latent, sigma, cond=null_cond)

        return denoised_uncond + self.weight * (denoised_cond - denoised_uncond)

    def compute_null_cond(
        self,
        cond: Dict[str, Tensor],
        denoised_latent: Float[Tensor, "batch channels height width depth"],
    ) -> Dict[str, Tensor]:
        """Compute null conditioning for the unconditional pass.

        Receives the denoised latent (not voxel) so ClassifierFreeGuidance
        avoids a wasteful VAE decode. AdaptiveNullMorphGuidance calls
        decode_to_voxel internally when needed.
        """
        raise NotImplementedError


class ClassifierFreeGuidance(NullGuidance):
    """Standard classifier-free guidance: unconditional pass uses zero conditioning."""

    def compute_null_cond(self, cond, denoised_latent):
        return {k: torch.zeros_like(v) for k, v in cond.items() if k != "features"}


class AdaptiveNullMorphGuidance(NullGuidance):
    """Adaptive CFG: re-encode denoised voxel, reflect conditioning.

    Decodes the denoised latent to a voxel, re-encodes it through the
    full AnatomyConditioner (compute_measurements + compute_conditioning),
    then computes symmetric extrapolation: null = 2*synth - target.
    """

    def __init__(self, conditioner: nn.Module, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.AnatomyConditioner = conditioner

    def compute_null_cond(self, cond, denoised_latent):
        denoised_voxel = self.decode_to_voxel(denoised_latent)
        synth = self.AnatomyConditioner({"x": denoised_voxel})
        synth.pop("features", None)
        # Symmetric extrapolation: 2*synth - target per conditioning key
        return {k: 2 * synth[k] - cond[k] for k in cond if k in synth}


class LossGuidance(Guidance):
    """Gradient-based posterior guidance with measurement-owned losses.

    Uses full-resolution VAE decoding: VAE.decode(latent) -> voxel ->
    per-loss parse_voxel.
    """

    def __init__(
        self,
        aggregate_loss: str = "sum",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.aggregate_loss = aggregate_loss

    # ------------------------------------------------------------------
    # Main denoising loop entry
    # ------------------------------------------------------------------
    @torch.autocast("cuda", enabled=False)
    def compute_denoised(
        self,
        noised_latent: Float[Tensor, "batch channels height width depth"],
        sigma: Float[Tensor, " batch"],
        **kwargs: Any,
    ) -> Float[Tensor, "batch channels height width depth"]:
        with torch.inference_mode(False):
            noised_latent = noised_latent.detach().clone().requires_grad_()
            with torch.autocast("cuda", enabled=True):
                denoised_latent = self.diffusion(noised_latent, sigma, **kwargs)

            substructures = self.decode_latents(denoised_latent)
            loss = self.compute_substructure_loss(substructures)
            loss_agg = self._aggregate_loss(loss)

        with torch.autocast("cuda", enabled=False):
            cond_grad = self._compute_grad(noised_latent, loss_agg)

        denoised_weighted = denoised_latent.detach() + self.weight * cond_grad * append_dims(
            sigma**2, noised_latent.ndim
        )
        return denoised_weighted.detach()

    # ------------------------------------------------------------------
    # Decode path
    # ------------------------------------------------------------------

    @torch.autocast("cuda", enabled=False)
    def decode_latents(self, denoised_latent):
        """Full-resolution VAE decode -> per-loss substructure extraction."""
        logits = self.VAE.decode(denoised_latent)
        return self._logits_to_substructures(logits)

    def _logits_to_substructures(self, logits):
        """Softmax + per-loss substructure extraction."""
        voxel = straight_estimator_softmax(logits, self.softmax_temp, self.hardmax_temp)
        substructures = {}
        for name, fn in self.loss_fns.items():
            domain = self.seed_cache[name]["domain"]
            substructures[name] = fn.embedder.sample_substructure_voxel(voxel, domain)
        return substructures

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def compute_substructure_loss(self, substructures):
        """Measure substructures, compare to cached targets, sum weighted losses."""
        total = torch.tensor(0.0, device=next(iter(substructures.values())).device)
        for name, fn in self.loss_fns.items():
            domain = self.seed_cache[name]["domain"]
            target = self.seed_cache[name]["target"]
            synth = fn.embedder.compute_measurements(substructures[name], domain)
            loss_out = fn.compute_loss_from_encodings(synth, target, domain)
            total = total + loss_out["loss"] * fn.weight
        return total

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _aggregate_loss(self, loss):
        if self.aggregate_loss == "sum":
            return loss.sum()
        elif self.aggregate_loss == "mean":
            return loss.mean()
        else:
            raise ValueError(f"Invalid aggregate_loss: {self.aggregate_loss}")

    def _compute_grad(self, noised_latent, loss):
        """Compute negative gradient of loss w.r.t. noised latent."""
        return -torch.autograd.grad(loss, noised_latent)[0]
