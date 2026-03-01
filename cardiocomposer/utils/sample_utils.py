"""Diffusion sampling: Karras sigma schedules and Euler-ancestral sampler."""

from typing import Callable, Optional
from functools import partial
import math
import torch
from torch import Tensor
from cardiocomposer.utils.encoder_utils import append_dims
from tqdm import trange
from jaxtyping import Float
import threading

stratified_settings = threading.local()


def stratified_uniform(shape, group=0, groups=1, dtype=None, device=None):
    """Draw stratified samples from a uniform distribution."""
    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    if group < 0 or group >= groups:
        raise ValueError(f"group must be in [0, {groups})")
    n = shape[-1] * groups
    offsets = torch.arange(group, n, groups, dtype=dtype, device=device)
    u = torch.rand(shape, dtype=dtype, device=device)
    return (offsets + u) / n


def stratified_with_settings(shape, dtype=None, device=None):
    """Draw stratified samples from a uniform distribution, using settings from a context
    manager."""
    if not hasattr(stratified_settings, "disable") or stratified_settings.disable:
        return torch.rand(shape, dtype=dtype, device=device)
    return stratified_uniform(
        shape, stratified_settings.group, stratified_settings.groups, dtype=dtype, device=device
    )


def rand_log_normal(shape, loc=0.0, scale=1.0, device="cpu", dtype=torch.float32):
    """Draw samples from a lognormal distribution."""
    u = stratified_with_settings(shape, device=device, dtype=dtype) * (1 - 2e-7) + 1e-7
    return torch.distributions.Normal(loc, scale).icdf(u).exp()


def make_sample_density(config):
    """Build a noise-level sampler from the sigma_sample_density config."""
    sd_config = config["sigma_sample_density"]
    sigma_data = config["sigma_data"]
    if sd_config["type"] == "lognormal":
        loc = sd_config["mean"] if "mean" in sd_config else sd_config["loc"]
        scale = sd_config["std"] if "std" in sd_config else sd_config["scale"]
        return partial(rand_log_normal, loc=loc, scale=scale)

    raise ValueError("Unknown sample density type")


def append_zero(x):
    """Append a zero element to the end of a 1-D tensor."""
    return torch.cat([x, x.new_zeros([1])])


def get_sigmas_karras(n, sigma_min, sigma_max, rho=7.0, device="cpu"):
    """Construct the noise schedule of Karras et al. (2022)."""
    ramp = torch.linspace(0, 1, n)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return append_zero(sigmas).to(device)


def default_noise_sampler(x):
    """Return a noise sampler that generates standard Gaussian noise matching *x*."""
    return lambda sigma, sigma_next: torch.randn_like(x)


def get_ancestral_step(sigma_from, sigma_to, eta=1.0):
    """Calculate the noise level (sigma_down) to step down to and the amount
    of noise to add (sigma_up) when doing an ancestral sampling step."""
    if not eta:
        return sigma_to, 0.0
    sigma_up = min(
        sigma_to, eta * (sigma_to**2 * (sigma_from**2 - sigma_to**2) / sigma_from**2) ** 0.5
    )
    sigma_down = (sigma_to**2 - sigma_up**2) ** 0.5
    return sigma_down, sigma_up


def to_d(x, sigma, denoised):
    """Convert a denoiser output to a Karras ODE derivative."""
    return (x - denoised) / append_dims(sigma, x.ndim)


@torch.no_grad()
def sample_euler_ancestral_mask(
    model,
    x: Float[Tensor, "batch latent_ch lat_h lat_w lat_d"],
    mask: Optional[Float[Tensor, "batch 1 lat_h lat_w lat_d"]],
    latents_0: Optional[Float[Tensor, "batch latent_ch lat_h lat_w lat_d"]],
    sigmas: Float[Tensor, " num_steps"],
    extra_args: dict = None,
    callback: Callable | None = None,
    disable: bool | None = None,
    eta: float = 1.0,
    s_noise: float = 1.0,
    noise_sampler: Callable | None = None,
) -> Float[Tensor, "batch latent_ch lat_h lat_w lat_d"]:
    """Ancestral sampling with Euler method steps and masking functionality.

    Adapted from https://github.com/crowsonkb/k-diffusion/blob/master/k_diffusion/sampling.py
    with masking functionality built in.
    """
    extra_args = {} if extra_args is None else extra_args
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler
    s_in = x.new_ones([x.shape[0]])
    # Storing the original noise seed
    noise = x.clone().detach()

    for i in trange(len(sigmas) - 1, disable=disable):
        noise = torch.randn_like(noise)
        # Fusing the current denoised output and noised seed image
        if mask is not None:
            x_orig = latents_0 + noise * append_dims(sigmas[i], x.ndim)
            x = x_orig * mask + (1.0 - mask) * x

        denoised = model(x, sigmas[i] * s_in, **extra_args)
        sigma_down, sigma_up = get_ancestral_step(sigmas[i], sigmas[i + 1], eta=eta)
        if callback is not None:
            callback(
                {
                    "x": x,
                    "i": i,
                    "sigma": sigmas[i],
                    "sigma_hat": sigmas[i],
                    "denoised": denoised,
                }
            )
        d = to_d(x, sigmas[i], denoised)
        # Euler method
        dt = sigma_down - sigmas[i]
        x = x + d * dt
        if sigmas[i + 1] > 0:
            x = x + noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * sigma_up
    return x


def straight_estimator_softmax(
    denoised_voxel_logits: Float[Tensor, "batch tissues height width depth"],
    softmax_temp: float,
    hardmax_temp: float,
) -> Float[Tensor, "batch tissues height width depth"]:
    """Apply straight-through softmax with separate soft and hard temperatures."""
    denoised_voxel_sm = torch.nn.functional.softmax(denoised_voxel_logits / softmax_temp, dim=1)
    denoised_voxel_hm = torch.nn.functional.softmax(denoised_voxel_logits / hardmax_temp, dim=1)
    denoised_voxel = denoised_voxel_hm.detach() - denoised_voxel_sm.detach() + denoised_voxel_sm
    return denoised_voxel
