"""
SubstructureParser — V3 Embedder Architecture, Layer 1.

Parser Hierarchy:
    SubstructureParser (abstract base, torch.nn.Module)
        |-- IdentityParser  (full volume, no interpolation)
        |-- GlobalParser    (full-volume coarse sampling)

Two public methods:
    select_tissues(voxel) -> which tissue channels to sample
    compute_domain(voxel) -> build ControlDomain defining where to sample
"""

from abc import ABC, abstractmethod
from typing import List, Sequence

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def normalize_union_combos(union_combos):
    """Normalize to List[List[int]]. Handle omegaconf ListConfig transparently."""
    from omegaconf import ListConfig

    normalized = []
    for combo in union_combos:
        if isinstance(combo, (list, ListConfig)):
            normalized.append(list(combo))
        else:
            normalized.append([combo])
    return normalized


def _compute_union_structure(
    voxel: Float[Tensor, "batch tissues height width depth"], union_combos: List[List[int]]
) -> Float[Tensor, "batch combos height width depth"]:
    """Union of channels per combo."""
    B, C, H, W, D = voxel.shape
    structures = []
    for combo in union_combos:
        union = torch.zeros(B, 1, H, W, D, device=voxel.device, dtype=voxel.dtype)
        for ch in combo:
            union = torch.maximum(union, voxel[:, ch : ch + 1])
        structures.append(union)
    return torch.cat(structures, dim=1)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class SubstructureParser(nn.Module, ABC):
    """Abstract base for substructure parsers that define sampling geometry.

    Each parser implements select_tissues() to pick channels and compute_domain()
    to build a ControlDomain that defines where and how to sample the voxel.
    """

    def __init__(
        self,
        grid_res: Sequence[int],
        grid_spacing_vox=[1, 1, 1],
        sampling_mode="bilinear",
        align_corners=True,
        **kwargs,
    ):
        super().__init__()
        self.grid_res = tuple(grid_res)
        self.grid_spacing_vox = list(grid_spacing_vox)
        self.sampling_mode = sampling_mode
        self.align_corners = align_corners
        self.domain = None

    # -- abstract interface --------------------------------------------------

    @abstractmethod
    def select_tissues(
        self, voxel: Float[Tensor, "batch tissues height width depth"]
    ) -> Float[Tensor, "batch combos height width depth"]:
        """Select and combine tissue channels for sampling."""

    @abstractmethod
    def compute_domain(self, voxel: Float[Tensor, "batch tissues height width depth"]):
        """Build ControlDomain from voxel."""

    @property
    def channel_combos(self):
        raise NotImplementedError

    # -- shared concrete methods ---------------------------------------------

    def parse_voxel(
        self, voxel: Float[Tensor, "batch tissues height width depth"], domain=None
    ) -> Float[Tensor, "batch combos elements sub_h sub_w sub_d"]:
        """Parse voxel into substructure grid."""
        if domain is None:
            domain = self.compute_domain(voxel)
        self.domain = domain
        voxel_selected = self.select_tissues(voxel)
        return domain.sample(voxel_selected.float())


# ---------------------------------------------------------------------------
# IdentityParser  (full volume, no interpolation)
# ---------------------------------------------------------------------------


class IdentityParser(SubstructureParser):
    """Full-volume parser — no interpolation, native resolution.

    Uses IdentityDomain: sample() returns structure.unsqueeze(2) directly,
    bypassing F.grid_sample entirely. E=1 always.
    """

    def __init__(self, union_combos, grid_res=None, **kwargs):
        # grid_res accepted for API compat but unused — native resolution always
        super().__init__(grid_res=(1, 1, 1), **kwargs)
        self.union_combos = normalize_union_combos(union_combos)

    def select_tissues(
        self, voxel: Float[Tensor, "batch tissues height width depth"]
    ) -> Float[Tensor, "batch combos height width depth"]:
        return _compute_union_structure(voxel, self.union_combos)

    def compute_domain(self, voxel: Float[Tensor, "batch tissues height width depth"]):
        """Create IdentityDomain covering the full volume."""
        from cardiocomposer.anatomy.control_domain import IdentityDomain

        voxel_selected = self.select_tissues(voxel)
        return IdentityDomain.from_structure(voxel_selected)

    @property
    def channel_combos(self):
        return self.union_combos


# ---------------------------------------------------------------------------
# GlobalParser  (full-volume coarse sampling)
# ---------------------------------------------------------------------------


class GlobalParser(SubstructureParser):
    """Full-volume coarse-sampling parser.

    Samples the entire voxel at a fixed grid resolution (e.g. 64³ or 32³) via
    bilinear interpolation. Domain is always center=0.5, scale=1.0 — no bbox fitting.

    Unlike IdentityParser, this uses F.grid_sample at a configurable resolution.
    One GlobalDomain per union combo, E=1.
    """

    def __init__(self, union_combos, grid_res=[64, 64, 64], **kwargs):
        super().__init__(grid_res=grid_res, **kwargs)
        self.union_combos = normalize_union_combos(union_combos)

    def select_tissues(
        self, voxel: Float[Tensor, "batch tissues height width depth"]
    ) -> Float[Tensor, "batch combos height width depth"]:
        return _compute_union_structure(voxel, self.union_combos)

    @property
    def channel_combos(self):
        return self.union_combos

    def compute_domain(self, voxel: Float[Tensor, "batch tissues height width depth"]):
        """Create GlobalDomain covering the full volume at configured grid_res."""
        from cardiocomposer.anatomy.control_domain import GlobalDomain

        B = voxel.shape[0]
        C = len(self.union_combos)
        return GlobalDomain.from_voxel_shape(
            B,
            C,
            self.grid_res,
            voxel.device,
            torch.float32,
            sampling_mode=self.sampling_mode,
            align_corners=self.align_corners,
        )
