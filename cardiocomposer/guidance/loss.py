"""AnatomicLoss — measurement-owned losses with explicit domain flow.

A single generic class that delegates loss computation to each
MeasurementModule.compute_loss().

Loss keys are qualified: {measurement_dict_name}.{loss_key}, e.g. 'geo.mass'.
This is collision-proof since measurement dict names are unique per embedder.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
from torch import Tensor
from jaxtyping import Float
from tensordict import TensorDict

from cardiocomposer.anatomy.embedders.anatomic_embedder import AnatomicEmbedder
from cardiocomposer.anatomy.control_domain import ControlDomain


class AnatomicLoss(nn.Module):
    """Generic loss that delegates to MeasurementModule.compute_loss().

    Two entry points:
        compute_loss_from_encodings(synth_enc, target_enc, domain) — encoding path
        compute_loss_from_voxels(synth_voxel, target_voxel) — voxel path

    Each embedder's measurements produce local loss keys (e.g. 'mass', 'centroid').
    These are prefixed with the measurement dict name to form qualified keys
    like 'geo.mass', 'geo.centroid', etc.
    """

    def __init__(
        self,
        embedder: AnatomicEmbedder,
        measurement_weights: Dict[str, float],
        adaptive_mass_weights: bool = True,
        adaptive_mass_threshold: float = 0.0001,
        aggregate_loss: str = "mean",
        weight: float = 1.0,
    ):
        super().__init__()
        self.embedder = embedder
        self.measurement_weights = self._flatten_weights(measurement_weights)
        self.adaptive_mass_weights = adaptive_mass_weights
        self.adaptive_mass_threshold = adaptive_mass_threshold
        self.aggregate_loss = aggregate_loss
        self.weight = weight

    @staticmethod
    def _flatten_weights(d: Dict[str, float]) -> Dict[str, float]:
        """Flatten nested weight dicts: {geo: {mass: 1e7}} -> {'geo.mass': 1e7}."""
        flat = {}
        for k, v in d.items():
            if isinstance(v, Mapping):
                for sub_k, sub_v in v.items():
                    flat[f"{k}.{sub_k}"] = sub_v
            else:
                flat[k] = v
        return flat

    def compute_target_encoding(
        self,
        seed: Float[Tensor, "batch tissues height width depth"],
    ) -> Tuple[TensorDict, ControlDomain]:
        """Compute raw measurements + domain from seed voxel."""
        return self.embedder.compute_target_encoding(seed)

    def compute_loss_from_encodings(
        self,
        synth_encoding: TensorDict,
        target_encoding: TensorDict,
        domain: ControlDomain,
    ) -> dict:
        """Collect per-measurement losses, validate, gate, reduce.

        synth_encoding and target_encoding are raw (flat) measurements from
        compute_measurements(), NOT three-tier AnatomicMeasurements.
        Keys: measurement-level (e.g. 'mass', 'center', 'covariance').
        """
        synth_m = self._mask_encoding(synth_encoding, domain.mask)
        target_m = self._mask_encoding(target_encoding, domain.mask)
        loss_dict = self._compute_measurement_loss(synth_m, target_m, domain)
        self._validate_keys(loss_dict)
        loss_dict = self._apply_adaptive_mass_gating(loss_dict, synth_m)
        return self._reduce(loss_dict)

    def compute_loss_from_voxels(
        self,
        synth_voxel: Float[Tensor, "batch tissues height width depth"],
        target_voxel: Float[Tensor, "batch tissues height width depth"],
    ) -> dict:
        """Voxel-in convenience: parse, measure, compare — all in one call.

        Computes domain + target encoding from target_voxel, extracts
        synth substructure at the same domain, measures, then delegates
        to compute_loss_from_encodings() for loss reduction. Re-computes
        domain each call; for repeated evaluation use
        compute_target_encoding() + compute_loss_from_encodings().

        Returns dict with 'loss' (weighted scalar) and per-measurement
        keys like 'geo.mass', 'geo.centroid' (weighted individual terms).
        """
        target_enc, domain = self.embedder.compute_target_encoding(target_voxel)
        substructure = self.embedder.sample_substructure_voxel(synth_voxel, domain)
        synth_enc = self.embedder.compute_measurements(substructure, domain)
        return self.compute_loss_from_encodings(synth_enc, target_enc, domain)

    def _mask_encoding(self, encoding: TensorDict, mask: Optional[Tensor]) -> TensorDict:
        """Broadcast domain.mask [B,C,E] to all leaf tensors.

        encoding is a raw (flat) TensorDict from compute_measurements(),
        with measurement-level keys (e.g. 'mass', 'center', 'covariance').
        """
        if mask is None:
            return encoding

        def _apply_mask(t: Tensor) -> Tensor:
            m = mask
            # Auto-pad trailing dims: mask [B,C,E] -> [B,C,E,1,...] to match t
            while m.ndim < t.ndim:
                m = m.unsqueeze(-1)
            return t * m.expand_as(t)

        return encoding.apply(_apply_mask)

    def _compute_measurement_loss(
        self,
        synth_m: TensorDict,
        target_m: TensorDict,
        domain: ControlDomain,
    ) -> dict:
        """Qualified keys: {measurement_name}.{loss_key} — collision-proof."""
        loss_dict = {}
        for m_name, m in self.embedder.measurements.items():
            per_m = m.compute_loss(synth_m, target_m, domain)
            for k, v in per_m.items():
                loss_dict[f"{m_name}.{k}"] = v
        return loss_dict

    def _validate_keys(self, loss_dict: dict) -> None:
        """Fail loudly on unknown keys."""
        unknown = set(loss_dict) - set(self.measurement_weights)
        if unknown:
            raise KeyError(
                f"Loss keys {unknown} not in measurement_weights. "
                f"Got: {sorted(loss_dict)}. "
                f"Configured: {sorted(self.measurement_weights)}"
            )

    def _apply_adaptive_mass_gating(self, loss_dict: dict, synth_m: TensorDict) -> dict:
        """Gate non-mass terms using RAW synth mass (population threshold)."""
        if not self.adaptive_mass_weights:
            return loss_dict
        if "mass" not in synth_m.keys():
            return loss_dict
        mass_mask = (synth_m["mass"].detach() > self.adaptive_mass_threshold).float()
        return {k: v if k.endswith(".mass") else v * mass_mask for k, v in loss_dict.items()}

    def _reduce(self, loss_dict: dict) -> dict:
        """Weighted reduction over all loss terms."""
        weighted = {}
        for k, v in loss_dict.items():
            w = self.measurement_weights[k]
            if self.aggregate_loss == "mean":
                weighted[k] = v.mean() * w
            elif self.aggregate_loss == "sum":
                weighted[k] = v.sum() * w
            else:
                raise ValueError(f"Invalid aggregate_loss: {self.aggregate_loss}")
        total = sum(weighted.values())
        return {"loss": total, **weighted}
