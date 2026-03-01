"""Checkpoint serialization and config utilities.

Zero src.* dependencies -- suitable for release/standalone scripts.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.errors import InterpolationResolutionError


# ---------------------------------------------------------------------------
# Checkpoint Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AutoencoderCheckpointData:
    """Standardized container for autoencoder (VAE) checkpoint data."""

    state_dict: Optional[dict] = None
    cfg_autoencoder: Optional[DictConfig] = None

    def save(self, path: str):
        """Serialize autoencoder checkpoint (state_dict + config) to a .pth file."""
        torch.save(
            {
                "_type": "AutoencoderCheckpointData",
                "state_dict": self.state_dict,
                "cfg_autoencoder": self.cfg_autoencoder,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "AutoencoderCheckpointData":
        """Load autoencoder checkpoint from a .pth file, handling legacy bare state_dicts."""
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and raw.get("_type") == "AutoencoderCheckpointData":
            return cls(
                state_dict=raw["state_dict"],
                cfg_autoencoder=raw.get("cfg_autoencoder"),
            )
        # Legacy format: bare state_dict (OrderedDict of tensors)
        return cls(state_dict=raw, cfg_autoencoder=None)


@dataclass
class DiffusionCheckpointData:
    """Standardized container for diffusion model checkpoint data."""

    cfg_diffusion: Optional[DictConfig] = None
    state_dict: Optional[dict] = None
    cond_state_dict: Optional[dict] = None
    train_subjects: Optional[List[str]] = None
    val_subjects: Optional[List[str]] = None

    def save(self, path: str):
        """Serialize diffusion checkpoint (config, weights, subject splits) to a .pth file."""
        torch.save(
            {
                "_type": "DiffusionCheckpointData",
                "cfg_diffusion": self.cfg_diffusion,
                "state_dict": self.state_dict,
                "cond_state_dict": self.cond_state_dict,
                "train_subjects": self.train_subjects,
                "val_subjects": self.val_subjects,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "DiffusionCheckpointData":
        """Load diffusion checkpoint from a .pth file."""
        raw = torch.load(path, map_location=map_location, weights_only=False)
        return cls(
            cfg_diffusion=raw["cfg_diffusion"],
            state_dict=raw["state_dict"],
            cond_state_dict=raw.get("cond_state_dict"),
            train_subjects=raw["train_subjects"],
            val_subjects=raw["val_subjects"],
        )

    @classmethod
    def from_config(cls, cfg: DictConfig, map_location="cuda") -> "DiffusionCheckpointData":
        """Load from a Hydra config node with `load_path` attribute, or return empty."""
        if not cfg.load_path:
            return cls()
        return cls.load(cfg.load_path, map_location=map_location)
