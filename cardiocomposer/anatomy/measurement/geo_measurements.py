"""Geometric moment measurements and coordinate-transform utilities.

Standalone functions:
- compute_moments() — geometric moment computation (also used by parser.py)
- normalize_covariance() — trace-normalize covariance matrices
- local_to_global_mass/center/cov() — coordinate transforms

Classes:
- GeometricMomentMeasurement — local [0,1] moments (mass, center, covariance)
- SplitCovarianceGeometricMomentMeasurement — decomposed covariance variant
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor
from jaxtyping import Float
from tensordict.tensordict import TensorDict

from cardiocomposer.anatomy.measurement.measurements import MeasurementModule


# ============================================================================
# Standalone local-to-global transforms
# ============================================================================


def local_to_global_mass(
    mass: Float[Tensor, "batch combos elements"],
    jacobian: Float[Tensor, "batch combos elements 3 3"],
) -> Float[Tensor, "batch combos elements"]:
    """Scale local volume-fraction mass by |det(J)|."""
    return mass * torch.linalg.det(jacobian).abs()


def local_to_global_center(
    center: Float[Tensor, "batch combos elements 3"],
    domain_center: Float[Tensor, "batch combos elements 3"],
    jacobian: Float[Tensor, "batch combos elements 3 3"],
) -> Float[Tensor, "batch combos elements 3"]:
    """Affine transform: global = domain_center + J @ (local - 0.5)."""
    d_local = center - 0.5
    d_global = torch.einsum("...ij,...j->...i", jacobian, d_local)
    return domain_center + d_global


def local_to_global_cov(
    cov: Float[Tensor, "batch combos elements 3 3"],
    jacobian: Float[Tensor, "batch combos elements 3 3"],
) -> Float[Tensor, "batch combos elements 3 3"]:
    """Rotate covariance: J @ Sigma @ J^T."""
    return torch.einsum("...ij,...jk,...lk->...il", jacobian, cov, jacobian)


# ============================================================================
# Moment computation
# ============================================================================


def compute_moments(
    substructure: Float[Tensor, "batch combos elements sub_h sub_w sub_d"],
    clamp_val: float = 1e-8,
) -> Tuple[
    Float[Tensor, "batch combos elements"],
    Float[Tensor, "batch combos elements 3"],
    Float[Tensor, "batch combos elements 3 3"],
]:
    """Compute geometric moments (mass, center, covariance) from a substructure grid."""
    B, C, E, h, w, d = substructure.shape
    device = substructure.device
    dtype = substructure.dtype
    grid_volume = h * w * d

    z = torch.linspace(0, 1, h, device=device, dtype=dtype)
    y = torch.linspace(0, 1, w, device=device, dtype=dtype)
    x = torch.linspace(0, 1, d, device=device, dtype=dtype)
    gz, gy, gx = torch.meshgrid(z, y, x, indexing="ij")
    coords = torch.stack([gz, gy, gx], dim=-1)

    counts = substructure.sum(dim=(-3, -2, -1))
    counts_clamped = counts.clamp(min=clamp_val)
    mass = counts / grid_volume  # [B, C, E]

    sub_flat = substructure.view(B, C, E, -1, 1)
    coords_flat = coords.view(1, 1, 1, -1, 3)
    center = (sub_flat * coords_flat).sum(dim=-2) / counts_clamped.unsqueeze(-1)  # [B, C, E, 3]

    d_coords = coords_flat - center.unsqueeze(-2)
    # Weighted outer product: sum_n w_n * d_n^T d_n -> [B, C, E, 3, 3]
    cov = torch.einsum("bcenx,bceny,bcen->bcexy", d_coords, d_coords, sub_flat.squeeze(-1))
    cov = cov / (counts_clamped - 1).unsqueeze(-1).unsqueeze(-1)  # [B, C, E, 3, 3]

    return mass, center, cov


def normalize_covariance(
    cov: Float[Tensor, "*batch 3 3"], eps: float = 1e-8
) -> Float[Tensor, "*batch 3 3"]:
    """Trace-normalize covariance matrices."""
    eye = torch.eye(3, device=cov.device, dtype=cov.dtype)
    # Broadcast eye to match batch dims
    for _ in range(cov.ndim - 2):
        eye = eye.unsqueeze(0)
    cov_reg = cov + eps * eye.expand_as(cov)
    trace = cov_reg.diagonal(dim1=-2, dim2=-1).sum(-1)
    return cov_reg / (trace[..., None, None] + eps)


class GeometricMomentMeasurement(MeasurementModule):
    """Local [0,1] moments (mass, center, covariance) via compute_moments."""

    def __init__(self, clamp_val: float = 1e-8, norm_covariance: bool = True):
        super().__init__()
        self.clamp_val = clamp_val
        self.norm_covariance = norm_covariance

    def compute(
        self, substructure: Float[Tensor, "batch combos elements sub_h sub_w sub_d"], domain=None
    ) -> TensorDict:
        """Compute mass, center, and covariance from a substructure grid."""
        mass, center, cov = compute_moments(substructure, self.clamp_val)
        if domain is not None:
            J = domain._jacobian
            mass = local_to_global_mass(mass, J)
            center = local_to_global_center(center, domain.center, J)
            cov = local_to_global_cov(cov, J)
        return TensorDict(
            {"mass": mass, "center": center, "covariance": cov}, batch_size=[substructure.shape[0]]
        )

    def compute_loss(self, synth: TensorDict, target: TensorDict, domain=None) -> dict:
        """MSE loss for mass, centroid, and covariance."""
        loss_mass = (synth["mass"] - target["mass"]).pow(2)
        loss_centroid = (synth["center"] - target["center"]).pow(2).mean(-1)
        if self.norm_covariance:
            s_cov = normalize_covariance(synth["covariance"])
            t_cov = normalize_covariance(target["covariance"])
        else:
            s_cov, t_cov = synth["covariance"], target["covariance"]
        loss_covariance = (s_cov - t_cov).pow(2).mean(dim=[-2, -1])
        return {"mass": loss_mass, "centroid": loss_centroid, "covariance": loss_covariance}


class SplitCovarianceGeometricMomentMeasurement(GeometricMomentMeasurement):
    """Decomposes covariance in compute(), uses decomposed quantities in compute_loss()."""

    def __init__(self, clamp_val: float = 1e-8):
        super().__init__(clamp_val=clamp_val, norm_covariance=False)

    def compute(
        self, substructure: Float[Tensor, "batch combos elements sub_h sub_w sub_d"], domain=None
    ) -> TensorDict:
        """Compute moments with decomposed covariance (eigenvalues, extent, aspect ratio)."""
        td = super().compute(substructure, domain)
        eigvals, eigvecs = torch.linalg.eigh(td["covariance"])
        td["eigenvalues"] = eigvals
        td["eigenvectors"] = eigvecs
        td["extent"] = eigvals.sum(-1)
        td["aspect_ratio"] = eigvals / (eigvals.sum(-1, keepdim=True) + 1e-8)
        return td

    def compute_loss(self, synth: TensorDict, target: TensorDict, domain=None) -> dict:
        """Compares decomposed quantities directly."""
        return {
            "mass": (synth["mass"] - target["mass"]).pow(2),
            "centroid": (synth["center"] - target["center"]).pow(2).mean(-1),
            "extent": (synth["extent"] - target["extent"]).pow(2),
            "aspect_ratio": ((synth["aspect_ratio"] - target["aspect_ratio"]).pow(2).mean(-1)),
            "orientation": self._distance_orientation(
                synth["eigenvectors"], target["eigenvectors"]
            ),
        }

    @staticmethod
    def _distance_orientation(
        synth_eigvecs: Float[Tensor, "*batch 3 3"],
        target_eigvecs: Float[Tensor, "*batch 3 3"],
    ) -> Float[Tensor, "*batch"]:
        """Sign-invariant eigenvector alignment loss."""
        abs_dot_sq = torch.sum(synth_eigvecs * target_eigvecs, dim=-2).abs() ** 2
        return (1.0 - abs_dot_sq).mean(dim=-1)
