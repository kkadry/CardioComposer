"""
Conditioning Transforms.

Transforms raw metrics from embedders into conditioning tensors for the
diffusion model (voxels, sequences, vectors).

All transforms use keyword-based extraction via extract_by_kw() on nested
V3 TensorDicts. The `metrics` dict drives both extraction (keys) and
normalization (values = [min, max] bounds).

Pipeline: extract() → normalize() → dropout → process()

Transform Hierarchy:
    ConditioningTransform (abstract base)
        ├── Identity (passthrough with optional concat)
        ├── Scalar2Voxel (scalar/vector → voxel broadcast)
        └── EllipsoidTransform (validates mass/center/covariance)
            ├── Ellipse2ExplicitVoxel (ellipsoid params → voxel, explicit broadcast)
            └── Ellipse2ImplicitVoxel (Mahalanobis distance masks)
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from jaxtyping import Float
from tensordict import TensorDict
from torch import Tensor


def extract_by_kw(td: TensorDict, keyword: str, dim: int = 1) -> Tensor:
    """Flatten nested TD, match keyword as exact path segment, stack matches."""
    flat = td.flatten_keys(".")
    matched_keys = sorted(k for k in flat.keys() if keyword in k.split("."))
    if not matched_keys:
        raise KeyError(f"No keys matching '{keyword}' in {list(flat.keys())}")
    return torch.stack([flat[k] for k in matched_keys], dim=dim)


def normalize_metric(
    x: Tensor,
    metric_min: Optional[float],
    metric_max: Optional[float],
) -> Tensor:
    """Normalize tensor using scalar min/max scaling.

    Returns normalized tensor in [0, 1] range.
    """
    if metric_min is None or metric_max is None:
        return x

    # Simple scalar normalization - broadcasts to all elements
    return (x - metric_min) / (metric_max - metric_min + 1e-8)


def _drop_tensor(key, t, dropout_keys, sample_drop, cols):
    """Zero entire key or specific channels for dropped samples."""
    sample_drop = sample_drop.to(t.device)
    cols = cols.to(t.device)
    if key in dropout_keys:
        t[sample_drop] = 0
    t[sample_drop] = t[sample_drop].index_fill(1, cols, 0)
    return t


class ConditioningTransform(nn.Module):
    """Base class for conditioning transforms.

    Transforms raw metrics from embedders into conditioning tensors
    (voxels, sequences, vectors).

    The `metrics` dict is the single source of truth:
    - Keys are measurement keywords used for extraction via extract_by_kw()
    - Values are [min, max] normalization bounds

    Pipeline: extract() → normalize() → dropout → process()
    """

    def __init__(
        self,
        metrics: Dict[str, List[float]],
        dropout_keys: Optional[List[str]] = None,
        dropout_channels: Optional[List[int]] = None,
        dropout_prob: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.metrics = metrics
        self.dropout_keys = dropout_keys or []
        self.dropout_channels = dropout_channels or []
        self.dropout_prob = dropout_prob

    def extract(self, features: TensorDict) -> TensorDict:
        """Extract by keyword for every key in self.metrics."""
        B = features.batch_size[0]
        extracted = {key: extract_by_kw(features, key) for key in self.metrics}
        return TensorDict(extracted, batch_size=[B])

    def _normalize_tensor(self, key: str, tensor: Tensor) -> Tensor:
        lo, hi = self.metrics[key]
        return normalize_metric(tensor, lo, hi)

    def normalize(self, extracted: TensorDict) -> TensorDict:
        """Apply min/max normalization to each extracted metric."""
        return extracted.named_apply(self._normalize_tensor, nested_keys=True)  

    def _drop_mask(self, features: TensorDict) -> Optional[Tensor]:
        """Per-sample dropout mask, or None when inactive."""
        if not self.dropout_prob or (self.dropout_prob < 1 and not self.training):
            return None
        return torch.rand(features.batch_size[0], device=features.device) < self.dropout_prob

    def _apply_dropout(self, features: TensorDict, sample_drop: Tensor) -> TensorDict:
        """Zero dropped keys/channels via named_apply."""
        cols = torch.tensor(self.dropout_channels, dtype=torch.long, device=sample_drop.device)
        return features.named_apply( 
            lambda key, t: _drop_tensor(key, t, self.dropout_keys, sample_drop, cols)
        )

    def forward(self, features: TensorDict) -> Tensor:
        """Extract, normalize, dropout, and process features into conditioning tensor."""
        extracted = self.extract(features)
        normalized = self.normalize(extracted)
        sample_drop = self._drop_mask(normalized)
        if sample_drop is not None:
            normalized = self._apply_dropout(normalized.clone(), sample_drop)
        return self.process(normalized)

    def extra_repr(self) -> str:
        return f"metrics=[{', '.join(self.metrics.keys())}]"

    def process(self, features: TensorDict) -> Tensor:
        """Transform extracted features into a conditioning tensor."""
        raise NotImplementedError("Subclasses must implement process()")


class Identity(ConditioningTransform):
    """Identity embedder that returns features unchanged (concatenated)."""

    def __init__(self, concat_dim: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.concat_dim = concat_dim

    def extra_repr(self) -> str:
        return f"concat_dim={self.concat_dim}, {super().extra_repr()}"

    def process(self, features: TensorDict) -> Tensor:
        tensors = list(features.values())
        B = tensors[0].shape[0]
        flat = [t.reshape(B, -1) for t in tensors]
        return torch.cat(flat, dim=self.concat_dim)


class Scalar2Voxel(ConditioningTransform):
    """Converts multiple scalar/vector features to a voxel grid via broadcast."""

    def __init__(
        self,
        emb_vox_shape: Sequence[int],
        combine_mode: str = "concat",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.emb_vox_shape = tuple(emb_vox_shape)
        self.combine_mode = combine_mode

    def extra_repr(self) -> str:
        return f"emb_vox_shape={self.emb_vox_shape}, combine={self.combine_mode}, {super().extra_repr()}"

    def process(self, features: TensorDict) -> Float[Tensor, "batch emb_ch emb_h emb_w emb_d"]:
        """Flatten, combine, and broadcast scalar features to voxel grid."""
        tensors: list[Tensor] = list(features.values())  

        B = tensors[0].shape[0]
        H, W, D = self.emb_vox_shape

        flat_tensors = [t.reshape(B, -1) for t in tensors]

        if self.combine_mode == "concat":
            combined = torch.cat(flat_tensors, dim=1)
        elif self.combine_mode == "sum":
            combined = torch.stack(flat_tensors).sum(dim=0)
        else:
            raise ValueError(f"Unknown combine_mode: {self.combine_mode}")

        C = combined.shape[1]
        return combined.view(B, C, 1, 1, 1).expand(B, C, H, W, D)


class EllipsoidTransform(ConditioningTransform):
    """Base for transforms that consume ellipsoid parameters (mass, center, covariance).

    Validates that metrics contains mass, center, covariance keys.
    Subclasses implement process(features: TensorDict) -> Tensor.
    """

    REQUIRED_KEYS = ("mass", "center", "covariance")

    def __init__(self, emb_vox_shape=None, norm_covariance=False, **kwargs):
        super().__init__(**kwargs)
        for key in self.REQUIRED_KEYS:
            if key not in self.metrics:
                raise ValueError(
                    f"EllipsoidTransform requires '{key}' in metrics, "
                    f"got {list(self.metrics.keys())}"
                )
        if emb_vox_shape is not None:
            self.emb_vox_shape = tuple(emb_vox_shape)
        self.norm_covariance = norm_covariance

    def extra_repr(self) -> str:
        parts = []
        if hasattr(self, "emb_vox_shape"):
            parts.append(f"emb_vox_shape={self.emb_vox_shape}")
        parts.append(f"norm_cov={self.norm_covariance}")
        parts.append(super().extra_repr())
        return ", ".join(parts)

    def _normalize_covariance(
        self, cov: Float[Tensor, "*batch 3 3"]
    ) -> Float[Tensor, "*batch 3 3"]:
        """Normalize covariance matrices by trace."""
        eps = 1e-6 * torch.eye(3, device=cov.device)
        cov_stable = cov + eps
        eigvals = torch.linalg.eigvalsh(cov_stable.float())
        trace = eigvals.sum(-1)
        return cov_stable / (trace[..., None, None] + 1e-8)

    def normalize(self, extracted: TensorDict) -> TensorDict:
        """Normalize metrics, optionally trace-normalizing covariance."""
        extracted = super().normalize(extracted)
        if self.norm_covariance and "covariance" in extracted.keys():
            extracted["covariance"] = self._normalize_covariance(extracted["covariance"])
        return extracted


class Ellipse2ExplicitVoxel(EllipsoidTransform):
    """Converts ellipsoid parameters (masses, centers, covariances) to voxel grid.

    Each parameter is flattened and broadcast to a voxel grid.
    """

    def process(self, features: TensorDict) -> Float[Tensor, "batch emb_ch emb_h emb_w emb_d"]:
        """Flatten and broadcast ellipsoid parameters to voxel grid."""
        masses, centers, covs = features["mass"], features["center"], features["covariance"]
        B = masses.shape[0]
        H, W, D = self.emb_vox_shape

        # Flatten and reshape for voxel broadcast
        masses_flat = masses.reshape(B, -1)
        masses_vox = masses_flat.view(B, -1, 1, 1, 1).expand(-1, -1, H, W, D)

        centers_flat = centers.reshape(B, -1)
        centers_vox = centers_flat.view(B, -1, 1, 1, 1).expand(-1, -1, H, W, D)

        covs_flat = covs.reshape(B, -1)
        covs_vox = covs_flat.view(B, -1, 1, 1, 1).expand(-1, -1, H, W, D)

        return torch.cat([masses_vox, centers_vox, covs_vox], dim=1)


class Ellipse2ImplicitVoxel(EllipsoidTransform):
    """Converts ellipsoid parameters to voxel masks via Mahalanobis distance.

    Creates differentiable ellipsoid masks by computing the Mahalanobis distance
    from each voxel to each ellipsoid center, then applying a sigmoid activation.
    Per-tissue masks are superimposed via element-wise maximum.

    Normalization is skipped: the Mahalanobis distance ``(x-μ)ᵀ Σ⁻¹ (x-μ)``
    requires raw covariance values.  Min/max scaling would destroy the scale
    information that ``inv(Σ)`` depends on.
    """

    def __init__(self, emb_vox_shape: Sequence[int], **kwargs):
        super().__init__(emb_vox_shape=emb_vox_shape, **kwargs)

    def normalize(self, extracted: TensorDict) -> TensorDict:
        """Skip normalization — Mahalanobis distance needs raw values."""
        return extracted

    def _create_coordinate_grid(self, device: torch.device) -> Float[Tensor, "3 emb_h emb_w emb_d"]:
        """Create a normalized [0, 1] coordinate grid."""
        H, W, D = self.emb_vox_shape
        z, y, x = torch.meshgrid(
            torch.linspace(0, 1, H, device=device),
            torch.linspace(0, 1, W, device=device),
            torch.linspace(0, 1, D, device=device),
            indexing="ij",
        )
        return torch.stack([z, y, x], dim=0).float()

    def _create_ellipsoid_mask(
        self,
        cov: Float[Tensor, "3 3"],
        center: Float[Tensor, "3"],
        grid: Float[Tensor, "3 emb_h emb_w emb_d"],
    ) -> Float[Tensor, "emb_h emb_w emb_d"]:
        """Compute a differentiable ellipsoid mask via Mahalanobis distance + sigmoid."""
        device = cov.device
        if torch.isnan(cov).any():
            return torch.zeros(grid.shape[1:], dtype=grid.dtype, device=device)

        grid = grid.to(device)
        centered_coords = grid - center.view(3, 1, 1, 1)
        inv_cov = torch.linalg.inv(cov + torch.eye(3, device=device) * 1e-4)
        flat_coords = centered_coords.reshape(3, -1)
        dist = torch.sum(flat_coords * (inv_cov @ flat_coords), dim=0)
        dist = torch.sqrt(dist).reshape(grid.shape[1:])
        return torch.sigmoid(-(dist / 2) + 1.0)

    def process(self, features: TensorDict) -> Float[Tensor, "batch combos emb_h emb_w emb_d"]:
        """Compute implicit ellipsoid masks from ellipsoid parameters."""
        centers, covs = features["center"], features["covariance"]
        device = centers.device
        grid = self._create_coordinate_grid(device)

        # Ensure ellipsoid dim exists: (B, N_tissues) → (B, N_tissues, 1, ...)
        if centers.dim() == 3:
            centers = centers.unsqueeze(2)
            covs = covs.unsqueeze(2)

        B, N_tissues, N_ellipsoids = centers.shape[:3]
        result = torch.zeros(B, N_tissues, *self.emb_vox_shape, device=device)

        #This should be vectorized using einsum
        for b in range(B):
            for t in range(N_tissues):
                for e in range(N_ellipsoids):
                    mask = self._create_ellipsoid_mask(covs[b, t, e], centers[b, t, e], grid)
                    result[b, t] = torch.maximum(result[b, t], mask)

        return result
