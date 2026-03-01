"""
AnatomicEmbedder — Standalone nn.Module + MeasurementLoggingMixin.

Composes a SubstructureParser with MeasurementModules.
Produces three-tier nested TensorDicts:
    tier 1: structure_name (e.g. chamber)
    tier 2: measurement    (mass, center, covariance, ...)
    tier 3: tissue/pair    (lv, rv, la_ra, lv_rv, ...)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from jaxtyping import Float
from tensordict.tensordict import TensorDict
from torch import Tensor

from cardiocomposer.anatomy.control_domain import ControlDomain
from cardiocomposer.utils.results_utils import AnatomicMeasurements

if TYPE_CHECKING:
    from cardiocomposer.anatomy.parser import SubstructureParser


def tissue_slice(
    tensor: Float[Tensor, "batch tissues *rest"], tissue_names: List[str]
) -> TensorDict:
    """Slice dim=1 into named tissues: [B, C, ...] → TensorDict {tissue_name: [B, ...]}."""
    return TensorDict(
        {t: tensor[:, i] for i, t in enumerate(tissue_names)},
        batch_size=[tensor.shape[0]],
    )


class MeasurementLoggingMixin:
    """Formats measurements into three-tier nested TensorDicts.

    Requires: self._tissue_names, self.measurements, self.parser, self.structure_name
    """

    _tissue_names: List[str]
    structure_name: str
    channel_combos: list
    parser: SubstructureParser

    def forward(self, voxel: Tensor, domain: Optional[ControlDomain] = None) -> TensorDict:
        """Abstract — provided by concrete class."""
        raise NotImplementedError

    def log_measurements_td(self, volumes: Dict[str, Tensor]) -> AnatomicMeasurements:
        """Format measurements for evaluator consumption.

        Domain computed from the evaluated volume itself, with corners embedded.
        """
        metrics = self.forward(volumes["x"])  # domain cached on parser
        assert self.parser.domain is not None
        domain = self.parser.domain
        corners = domain.get_corners()
        sliced_corners = tissue_slice(corners, self._tissue_names)
        metrics[self.structure_name]["domain_box"] = sliced_corners
        return metrics

    def log_cond_measurements_td(self, volumes: Dict[str, Tensor]) -> TensorDict:
        """Three parallel evaluations: sample, seed, loss.

        Loss is computed per-leaf via td.apply — each leaf gets its own scalar.
        Different trailing dims (mass [B,E], center [B,E,3]) are fine:
        each flattens independently. Domain corners embedded in sample and seed.
        """
        domain = self.parser.compute_domain(volumes["seed"])
        sample = self.forward(volumes["x"], domain=domain)
        seed = self.forward(volumes["seed"], domain=domain)

        def _leaf_loss(s, t):
            return torch.abs(s.float() - t.float()).reshape(s.shape[0], -1).mean(dim=1)

        loss = sample.apply(_leaf_loss, seed)

        # Embed domain corners (after loss, so loss doesn't include domain_box)
        corners = domain.get_corners()
        sliced_corners = tissue_slice(corners, self._tissue_names)
        for td in (sample, seed):
            td[self.structure_name]["domain_box"] = sliced_corners

        batch_size = list(sample.batch_size)
        return TensorDict(
            {
                "sample": sample,
                "seed": seed,
                "loss": loss,
            },
            batch_size=batch_size,
        )

    def set_tissue_names(self, tissue_keys: Optional[List[str]] = None) -> None:
        """Set tissue names from tissue_keys or auto-generate from channel combos."""
        if not tissue_keys:
            self._tissue_names = [
                f"tissue_{'_'.join(str(c) for c in combo)}" for combo in self.channel_combos
            ]
        else:
            self._tissue_names = [
                "_".join(tissue_keys[c] for c in combo) for combo in self.channel_combos
            ]


class AnatomicEmbedder(MeasurementLoggingMixin, nn.Module):
    """Composes SubstructureParser + MeasurementModules.

    Output format (from forward):
        {structure_name: {measurement: {tissue: tensor}}}

    Example:
        {"chamber": {"mass": {"lv": [B,E], "rv": [B,E]},
                      "center": {"lv": [B,E,3], ...},
                      "covariance": {"lv": [B,E,3,3], ...}}}
    """

    def __init__(
        self,
        parser: SubstructureParser,
        measurements: Dict[str, nn.Module],
        structure_name: str = "",
        **kwargs,
    ):
        super().__init__()
        self.parser = parser
        self.measurements = nn.ModuleDict(measurements)
        self.structure_name = structure_name
        self.channel_combos = parser.channel_combos
        self.set_tissue_names(None)

    # --- Forward ---
    def forward(
        self,
        voxel: Float[Tensor, "batch tissues height width depth"],
        domain: Optional[ControlDomain] = None,
    ) -> AnatomicMeasurements:
        """Three-tier nested output: {structure: {measurement: {tissue: tensor}}}.

        Delegates to compute_measurements, then tissue-slices everything once.
        """
        if domain is None:
            domain = self.parser.compute_domain(voxel)
        substructure = self.parser.parse_voxel(voxel, domain=domain)
        raw = self.compute_measurements(substructure, domain)
        # One apply to tissue-slice everything
        sliced = raw.apply(lambda t: tissue_slice(t, self._tissue_names))
        return AnatomicMeasurements(
            {self.structure_name: sliced},
            batch_size=[substructure.shape[0]],
        )

    def compute_measurements(
        self,
        substructure: Float[Tensor, "batch combos elements sub_h sub_w sub_d"],
        domain: ControlDomain,
    ) -> TensorDict:
        """Raw measurements, stacked [B,C,E,...]. For guidance/loss vectorized ops."""
        raw = TensorDict({}, batch_size=[substructure.shape[0]])
        for name, m in self.measurements.items():
            raw.update(m.compute(substructure, domain=domain))
        return raw

    def compute_target_encoding(
        self,
        seed_voxel: Float[Tensor, "batch tissues height width depth"],
    ) -> Tuple[TensorDict, ControlDomain]:
        """For guidance: compute raw measurements + domain from seed."""
        domain = self.parser.compute_domain(seed_voxel)
        substructure = self.parser.parse_voxel(seed_voxel, domain=domain)
        raw = self.compute_measurements(substructure, domain)
        return raw, domain

    # --- Guidance ---
    def sample_substructure_voxel(
        self,
        voxel: Float[Tensor, "batch tissues height width depth"],
        domain: ControlDomain,
    ) -> Float[Tensor, "batch combos elements sub_h sub_w sub_d"]:
        """Parse voxel into substructure at the given domain."""
        return self.parser.parse_voxel(voxel, domain=domain)
