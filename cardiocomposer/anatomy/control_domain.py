"""
Control Domain Architecture for Ellipsoid Embedders.

Domain Hierarchy:
    ControlDomain (abstract base)
        ├── GlobalDomain (full-volume at configurable coarse grid_res)
        └── IdentityDomain (full voxel grid, no interpolation)

Data flow:
    voxel → Embedder.compute_structure() → structure
                     ↓
    structure → Embedder.create_domain() → domain
                     ↓
    structure → domain.sample() → substructure
                     ↓
    substructure → compute_moments() → local moments
                     ↓
    local → local_to_global_*() → global moments
"""

from abc import ABC, abstractmethod
from typing import Sequence

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

# =============================================================================
# Domain Base Class
# =============================================================================


class ControlDomain(ABC):
    """
    Abstract base for spatial sampling domains.

    A domain knows:
    - Where to sample (build_sampling_grid)
    - How to sample (sample method handles repeat strategy)

    Subclasses implement build_sampling_grid() for their geometry.
    """

    _axis_mapping = [0, 1, 2]
    _use_res_correction = False

    def __init__(
        self,
        grid_res: Sequence[int],
        center: Float[Tensor, "batch combos elements 3"],
        scale: Float[Tensor, "batch combos elements 3"],
        rotation: Float[Tensor, "batch combos elements 3 3"],
        mask: Float[Tensor, "batch combos elements"],
        sampling_mode: str = "bilinear",
        align_corners: bool = True,
    ):
        self.grid_res = grid_res
        self.center = center
        self.scale = scale
        self.rotation = rotation
        self.mask = mask
        self.sampling_mode = sampling_mode
        self.align_corners = align_corners

        # Precompute Jacobian: J = R^T @ diag(scale)
        scale_matrix = torch.diag_embed(scale)
        rot_matrix = rotation.transpose(-1, -2)
        self._jacobian = torch.einsum("...ij,...jk->...ik", rot_matrix, scale_matrix).float()

    def _compute_half_extents(self) -> Float[Tensor, "batch combos elements 3"]:
        """Half-extents along each local grid axis."""
        scale_mapped = self.scale[..., self._axis_mapping]  # [B, C, E, 3]
        if not self._use_res_correction:
            return 0.5 * scale_mapped
        res = torch.tensor(
            [self.grid_res[i] for i in self._axis_mapping],
            device=self.scale.device,
            dtype=self.scale.dtype,
        )
        return 0.5 * scale_mapped * (res - 1) / res.clamp(min=1)

    def get_corners(self) -> Float[Tensor, "batch combos elements 8 3"]:
        """8 corner points in [0,1] space. No grid allocation."""
        half = self._compute_half_extents()  # [B, C, E, 3]
        signs = torch.tensor(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [-1, 1, -1],
                [1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [-1, 1, 1],
                [1, 1, 1],
            ],
            device=self.center.device,
            dtype=self.center.dtype,
        )
        local_corners = signs.view(1, 1, 1, 8, 3) * half.unsqueeze(3)  # [B,C,E,8,3]
        # R^T @ local_corners: transform local axis-aligned offsets to global frame
        offsets = torch.einsum("bceij,bceki->bcekj", self.rotation, local_corners)
        return self.center.unsqueeze(3) + offsets  # [B,C,E,8,3]

    @property
    def needs_repeat(self) -> bool:
        """
        Whether structure must be repeated E times for sampling.

        False (default): C structure channels map to C*E grid positions
        True: Each of C channels is repeated E times (for ray-based domains)
        """
        return False

    @abstractmethod
    def build_sampling_grid(self) -> Float[Tensor, "batch combos elements sub_h sub_w sub_d 3"]:
        """Build sampling grid in [-1, 1] space for F.grid_sample."""
        pass

    def sample(
        self, structure: Float[Tensor, "batch combos height width depth"]
    ) -> Float[Tensor, "batch combos elements sub_h sub_w sub_d"]:
        """Sample structure at domain grid points."""
        grid = self.build_sampling_grid()  # [B, C, E, h, w, d, 3]
        B, C, E, h, w, d, _ = grid.shape
        _, S, H, W, D = structure.shape

        if self.needs_repeat:
            # Ray-based: repeat each structure channel E times
            structure_flat = structure.view(B * S, 1, H, W, D).repeat_interleave(E, dim=0)
        else:
            # Direct: assume S == C*E or will broadcast appropriately
            structure_flat = structure.view(B * C * E, 1, H, W, D)

        # Prepare grid (grid_sample expects [x, y, z] but we have [z, y, x])
        grid_flat = grid.reshape(B * C * E, h, w, d, 3)[..., [2, 1, 0]]

        # Sample
        substructure = F.grid_sample(
            structure_flat,
            grid_flat,
            mode=self.sampling_mode,
            align_corners=self.align_corners,
            padding_mode="zeros",
        )

        return substructure.view(B, C, E, h, w, d)


# =============================================================================
# GlobalDomain - Full-volume at configurable coarse resolution
# =============================================================================


class GlobalDomain(ControlDomain):
    """Full-volume sampling domain at a configurable coarse resolution.

    Always covers the entire voxel grid: center=0.5, scale=1.0, rotation=identity.
    Unlike IdentityDomain (which bypasses F.grid_sample), GlobalDomain samples at a
    user-specified grid_res (e.g. 32³ or 64³) via bilinear interpolation.
    """

    def build_sampling_grid(self) -> Float[Tensor, "batch combos elements sub_h sub_w sub_d 3"]:
        """Full [0,1] range grid — identical formula to BboxDomain with scale=1."""
        B, C, E, _ = self.center.shape
        h, w, d = self.grid_res
        device = self.center.device
        dtype = self.center.dtype

        z_idx = torch.linspace(-0.5, 0.5, h, device=device, dtype=dtype)
        y_idx = torch.linspace(-0.5, 0.5, w, device=device, dtype=dtype)
        x_idx = torch.linspace(-0.5, 0.5, d, device=device, dtype=dtype)

        gz, gy, gx = torch.meshgrid(z_idx, y_idx, x_idx, indexing="ij")
        template = torch.stack([gz, gy, gx], dim=-1).view(1, 1, 1, h, w, d, 3)

        scale_exp = self.scale.view(B, C, E, 1, 1, 1, 3)
        center_exp = self.center.view(B, C, E, 1, 1, 1, 3)

        coords_01 = center_exp + template * scale_exp
        return 2 * coords_01 - 1

    @classmethod
    def from_voxel_shape(
        cls,
        B: int,
        C: int,
        grid_res: Sequence[int],
        device,
        dtype=torch.float32,
        **kwargs,
    ) -> "GlobalDomain":
        """Construct full-volume domain — no structure tensor needed."""
        center = torch.full((B, C, 1, 3), 0.5, device=device, dtype=dtype)
        scale = torch.ones(B, C, 1, 3, device=device, dtype=dtype)
        rotation = (
            torch.eye(3, device=device, dtype=dtype)
            .view(1, 1, 1, 3, 3)
            .expand(B, C, 1, 3, 3)
            .clone()
        )
        mask = torch.ones(B, C, 1, device=device, dtype=dtype)
        return cls(
            grid_res=grid_res,
            center=center,
            scale=scale,
            rotation=rotation,
            mask=mask,
            **kwargs,
        )


# =============================================================================
# IdentityDomain - Full voxel grid, no interpolation
# =============================================================================


class IdentityDomain(ControlDomain):
    """
    Identity domain — full voxel grid, no interpolation or transformation.

    Covers the entire [0,1] volume. sample() bypasses F.grid_sample
    and returns the structure tensor directly. With center=[0.5,0.5,0.5],
    scale=[1,1,1], rotation=I, the Jacobian J=I so local-to-global
    transforms are no-ops (moments pass through unchanged).
    """

    def build_sampling_grid(self) -> Float[Tensor, "batch combos elements sub_h sub_w sub_d 3"]:
        """Regular grid spanning full volume (for gamma_params API compat)."""
        B, C, E, _ = self.center.shape
        h, w, d = self.grid_res
        device = self.center.device
        dtype = self.center.dtype

        # Template grid in [-1, 1] (matching grid_sample convention)
        z_idx = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        y_idx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        x_idx = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype)

        gz, gy, gx = torch.meshgrid(z_idx, y_idx, x_idx, indexing="ij")
        grid = torch.stack([gz, gy, gx], dim=-1)  # [h, w, d, 3]

        return grid.view(1, 1, 1, h, w, d, 3).expand(B, C, E, h, w, d, 3)

    def sample(
        self, structure: Float[Tensor, "batch combos height width depth"]
    ) -> Float[Tensor, "batch combos elements height width depth"]:
        """Return structure directly — no interpolation."""
        return structure.unsqueeze(2)  # [B, C, H, W, D] → [B, C, 1, H, W, D]

    @classmethod
    def from_structure(
        cls, structure: Float[Tensor, "batch combos height width depth"], **kwargs
    ) -> "IdentityDomain":
        """Create IdentityDomain covering the full volume."""
        B, C, H, W, D = structure.shape
        device = structure.device
        dtype = torch.float32

        center = torch.full((B, C, 1, 3), 0.5, device=device, dtype=dtype)
        scale = torch.ones(B, C, 1, 3, device=device, dtype=dtype)
        rotation = (
            torch.eye(3, device=device, dtype=dtype)
            .view(1, 1, 1, 3, 3)
            .expand(B, C, 1, 3, 3)
            .clone()
        )
        mask = torch.ones(B, C, 1, device=device, dtype=dtype)

        return cls(
            grid_res=(H, W, D),
            center=center,
            scale=scale,
            rotation=rotation,
            mask=mask,
            **kwargs,
        )
