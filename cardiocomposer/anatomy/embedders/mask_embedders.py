"""Mask embedders for latent-space masking during guided diffusion.

Hierarchy::

    MaskEmbModel (base)
    ├── NullMask          — no-op, returns None
    ├── TissueMask        — tissue-channel binary mask with morphological ops
    └── BoundingBoxMask   — axis-aligned bounding box mask
"""

from typing import List, Optional

import scipy
import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from cardiocomposer.utils.encoder_utils import batchify


class MaskEmbModel(torch.nn.Module):
    """Base class for latent-space mask computation."""

    def __init__(self, mask_shape: List[int]):
        super().__init__()
        self.mask_shape = list(mask_shape)

    def compute_mask(
        self, x: Float[Tensor, "batch tissues height width depth"]
    ) -> Optional[Float[Tensor, "batch 1 lat_h lat_w lat_d"]]:
        """Compute the mask for the input tensor."""
        raise NotImplementedError

    def forward(
        self, x: Float[Tensor, "batch tissues height width depth"]
    ) -> Optional[Float[Tensor, "batch 1 lat_h lat_w lat_d"]]:
        """Compute and return the mask for the input voxel."""
        return self.compute_mask(x)

    def compute_channel_mask(
        self, x: Float[Tensor, "tissues height width depth"], matvec: List[int]
    ) -> Float[Tensor, "1 height width depth"]:
        """Compute a channel mask from specified tissue channel indices."""
        mask = torch.zeros_like(x)[0:1]
        for m in matvec:
            mask += (x[m : m + 1] == 1).float()
        return mask

    def morphological_operations(
        self,
        mask: Float[Tensor, "height width depth"],
        iterations_dil: int,
        iterations_ero: int,
    ) -> Float[Tensor, "height width depth"]:
        """Apply morphological dilation and erosion to the input mask."""
        mask = mask.detach().cpu()

        if iterations_dil > 0:
            mask = (
                torch.tensor(
                    scipy.ndimage.binary_dilation(
                        mask,
                        iterations=iterations_dil,
                        border_value=0,
                    )
                )
                .to(mask)
                .float()
            )

        if iterations_ero > 0:
            mask = (
                torch.tensor(
                    scipy.ndimage.binary_erosion(
                        mask,
                        iterations=iterations_ero,
                        border_value=0,
                    )
                )
                .to(mask)
                .float()
            )

        return mask


class NullMask(MaskEmbModel):
    """No-op mask that always returns None."""

    def __init__(self, mask_shape: List[int]) -> None:
        super().__init__(mask_shape)

    def compute_mask(self, x: Float[Tensor, "batch tissues height width depth"]) -> None:
        """Always returns None — no masking applied."""
        return None

    def forward(self, x: Float[Tensor, "batch tissues height width depth"]) -> None:
        """Forward pass — always returns None."""
        return None


class TissueMask(MaskEmbModel):
    """Tissue-channel binary mask with morphological dilation and erosion."""

    def __init__(
        self,
        mask_shape: List[int],
        channels: List[int],
        num_channels: int,
        iterations_dil: int = 1,
        iterations_ero: int = 1,
    ) -> None:
        super().__init__(mask_shape)
        self.channels = list(channels)
        self.iterations_dil = iterations_dil
        self.iterations_ero = iterations_ero
        self.matvec = list(range(0, num_channels))
        for m in self.channels:
            self.matvec.remove(m)
        self.channels_dict = {0: None}

    def compute_mask(
        self, x: Float[Tensor, "batch tissues height width depth"]
    ) -> Float[Tensor, "batch 1 lat_h lat_w lat_d"]:
        """Compute the tissue mask, downsampled to mask_shape."""
        return self.tissue_mask(x.float(), channels_dict=self.channels_dict)

    @batchify
    def tissue_mask(
        self, x: Float[Tensor, "tissues height width depth"]
    ) -> Float[Tensor, "1 lat_h lat_w lat_d"]:
        """Compute tissue mask for a single item, downsampled to mask_shape."""
        # Mask of tissues to maintain
        mask = self.compute_channel_mask(x, self.matvec)

        # Subsampling mask to be same shape as latents
        mask_coarse = (
            F.interpolate(
                mask.unsqueeze(0),
                size=self.mask_shape,
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
        )

        # Dilating the binary mask of frozen tissues
        mask_proc = self.morphological_operations(
            mask_coarse,
            self.iterations_dil,
            self.iterations_ero,
        )
        return mask_proc.unsqueeze(0)


class BoundingBoxMask(MaskEmbModel):
    """Axis-aligned bounding box mask at latent resolution."""

    def __init__(
        self,
        mask_shape: List[int],
        bbox_x: List[float],
        bbox_y: List[float],
        bbox_z: List[float],
    ):
        super().__init__(mask_shape)
        self.bbox_x_vox = [
            int(bbox_x[0] * self.mask_shape[0]),
            int(bbox_x[1] * self.mask_shape[0]),
        ]
        self.bbox_y_vox = [
            int(bbox_y[0] * self.mask_shape[1]),
            int(bbox_y[1] * self.mask_shape[1]),
        ]
        self.bbox_z_vox = [
            int(bbox_z[0] * self.mask_shape[2]),
            int(bbox_z[1] * self.mask_shape[2]),
        ]

    def compute_mask(
        self, x: Float[Tensor, "batch tissues height width depth"]
    ) -> Float[Tensor, "batch 1 lat_h lat_w lat_d"]:
        """Compute the bounding box mask at mask_shape resolution."""
        return self.bounding_box_mask(x)

    def bounding_box_mask(
        self, x: Float[Tensor, "batch tissues height width depth"]
    ) -> Float[Tensor, "batch 1 lat_h lat_w lat_d"]:
        """Create a bounding box mask at mask_shape resolution."""
        mask = torch.zeros(x.shape[0], 1, *self.mask_shape)
        mask[
            ...,
            self.bbox_x_vox[0] : self.bbox_x_vox[1],
            self.bbox_y_vox[0] : self.bbox_y_vox[1],
            self.bbox_z_vox[0] : self.bbox_z_vox[1],
        ] = 1
        return mask.to(x.device)
