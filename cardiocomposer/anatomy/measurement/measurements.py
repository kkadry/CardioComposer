"""Measurement module base class.

Provides the abstract base class for all measurement modules.
Standalone utility functions (compute_moments, local_to_global_*, normalize_covariance)
live in geo_measurements.py alongside the classes that use them.

Concrete measurement classes live in:
- geo_measurements.py — GeometricMomentMeasurement, SplitCovarianceGeometricMomentMeasurement
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor
from tensordict.tensordict import TensorDict


class MeasurementModule(nn.Module, ABC):
    """Pure function on substructure grid [B, C, E, h, w, d].

    Subclasses implement compute() which returns a TensorDict with singular
    metric keys (e.g. "mass", "center", "covariance"). Tissue-slicing is
    done uniformly by the embedder, not by measurements.
    """

    @abstractmethod
    def compute(
        self, substructure: Float[Tensor, "batch combos elements sub_h sub_w sub_d"], domain=None
    ) -> TensorDict:
        """Compute metrics from a substructure grid."""

    def _flatten_bce(self, substructure, n_chan=1):
        """Reshape [B, C, E, *spatial] -> [B*C*E, n_chan, *spatial]."""
        B, C, E, *spatial = substructure.shape
        return substructure.reshape(B * C * E, n_chan, *spatial), (B, C, E)

    def _unflatten_bce(self, tensor, bce):
        """Reshape [B*C*E, ...] -> [B, C, E, ...]."""
        B, C, E = bce
        return tensor.reshape(B, C, E, *tensor.shape[1:])

    def compute_loss(self, synth: TensorDict, target: TensorDict, domain=None) -> dict:
        """Per-measurement loss. Default returns empty dict.

        Returns LOCAL keys (e.g. 'mass', 'centroid'). The loss aggregator
        prefixes them with the measurement dict name.
        """
        return {}
