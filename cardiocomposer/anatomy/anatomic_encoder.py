"""
Modular Anatomic Encoder with Two-Phase Architecture.

Two-phase API: compute_measurements() and compute_conditioning() are explicit.
Conditioning transforms are separate ModuleDict, not nested in embedders.
Each transform handles its own key extraction from the full features dict.
"""

from contextlib import nullcontext
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from hydra.utils import instantiate
from jaxtyping import Float
from omegaconf import DictConfig
from tensordict import TensorDict
from torch import Tensor

from cardiocomposer.anatomy.conditioning_transforms import ConditioningTransform
from cardiocomposer.utils.encoder_utils import count_params
from cardiocomposer.utils.results_utils import AnatomicMeasurements


def prepare_encoder(cfg, name: str, state_dict: Optional[dict] = None) -> nn.Module:
    """Instantiate an encoder from Hydra config, optionally loading weights."""
    print(f"\nInitializing {name}")
    encoder = instantiate(cfg, _recursive_=True)
    if state_dict is not None:
        encoder.load_state_dict(state_dict)
    return encoder


class EncoderLoggingMixin:
    """Logging methods that delegate to individual embedder logging.

    Requires: self.embedders (nn.ModuleDict of embedders with
    log_measurements_td() / log_cond_measurements_td() methods).
    """

    embedders: nn.ModuleDict

    def log_eval_measurements_td(self, volumes: Dict) -> AnatomicMeasurements:
        """Log evaluation measurements as AnatomicMeasurements."""
        result = {}
        batch_size = None

        for key, embedder in self.embedders.items():
            metrics_td = embedder.log_measurements_td(volumes)
            batch_size = metrics_td.batch_size
            result.update(metrics_td)

        return AnatomicMeasurements(result, batch_size=batch_size)

    def log_cond_measurements_td(self, volumes: Dict) -> TensorDict:
        """Log conditional measurements comparing sample vs seed."""
        sample_result = {}
        seed_result = {}
        loss_result = {}
        batch_size = None

        for key, embedder in self.embedders.items():
            cond_td = embedder.log_cond_measurements_td(volumes)
            batch_size = cond_td.batch_size
            structure_key = embedder.structure_name

            sample_result[structure_key] = cond_td["sample"][structure_key]
            seed_result[structure_key] = cond_td["seed"][structure_key]
            loss_result[structure_key] = cond_td["loss"][structure_key]

        return TensorDict(
            {
                "sample": AnatomicMeasurements(sample_result, batch_size=batch_size),
                "seed": AnatomicMeasurements(seed_result, batch_size=batch_size),
                "loss": AnatomicMeasurements(loss_result, batch_size=batch_size),
            },
            batch_size=batch_size,
        )


class AnatomicEncoder(EncoderLoggingMixin, nn.Module):
    """Anatomic encoder with explicit two-phase forward pass.

    Phase 1 (compute_measurements): Run embedders to compute raw features.
    Phase 2 (compute_conditioning): Run conditioning_transforms to transform features.

    This separation allows:
    - Caching measurements for reuse (guidance, logging)
    - Independent configuration of measurement computation vs embedding
    - Easier testing and debugging
    """

    # Maps output tensor dimensions to conditioning type
    OUTPUT_DIM2KEYS = {
        2: "vector",  # (B, C) -> vector conditioning
        3: "crossattn",  # (B, N, C) -> cross-attention
        4: "concat_img",  # (B, C, H, W) -> 2D concat
        5: "concat",  # (B, C, H, W, D) -> 3D concat
    }
    KEY2CATDIM = {"vector": 1, "crossattn": 1, "concat_img": 1, "concat": 1}

    def __init__(
        self,
        embedders: DictConfig,
        conditioning_transforms: Optional[DictConfig] = None,
        tissue_keys: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__()
        self.tissue_keys = tissue_keys

        # Phase 1: Measurement computers
        self.embedders = self._init_embedders(embedders)

        # Phase 2: Conditioning transforms
        self.conditioning_transforms = self._init_conditioning_transforms(conditioning_transforms)

    def _init_embedders(self, embedders) -> nn.ModuleDict:
        """Initialize measurement computation embedders."""
        initialized = {}

        for n, (key, embedder) in enumerate(embedders.items()):
            if embedder is None or isinstance(embedder, DictConfig):
                continue

            embedder.set_tissue_names(self.tissue_keys)

            if not getattr(embedder, "null", False):
                measurements = getattr(embedder, "measurements", None)
                parser = getattr(embedder, "parser", None)
                structure = getattr(embedder, "structure_name", None)
                if measurements:
                    meas_str = ", ".join(
                        f"{k}: {m.__class__.__name__}" for k, m in measurements.items()
                    )
                    parser_str = parser.__class__.__name__ if parser else "None"
                    info = f"structure={structure}, parser={parser_str}, measurements=[{meas_str}]"
                else:
                    info = embedder.__class__.__name__
                print(f"Embedder #{n}: {info} ({count_params(embedder, False)} params)")

            initialized[key] = embedder

        return nn.ModuleDict(initialized)

    def _init_conditioning_transforms(self, conditioning_transforms) -> Optional[nn.ModuleDict]:
        """Initialize conditioning transforms."""
        if conditioning_transforms is None:
            return None

        transforms = {}
        for n, (key, transform) in enumerate(conditioning_transforms.items()):
            # Skip non-instantiated configs
            if transform is None or isinstance(transform, DictConfig):
                continue

            assert isinstance(transform, ConditioningTransform), (
                f"metric_transform {transform.__class__.__name__} must inherit from ConditioningTransform"
            )

            params = count_params(transform, False)
            params_str = f" ({params} params)" if params > 0 else ""
            print(f"CondTransform #{n}: {key} -> {transform.extra_repr()}{params_str}")

            transforms[key] = transform

        return nn.ModuleDict(transforms) if transforms else None

    def compute_measurements(
        self,
        batch: Dict,
        track_gradients: bool = False,
    ) -> TensorDict:
        """Phase 1: Compute raw measurements from all embedders."""
        features = TensorDict({}, batch_size=[batch["x"].shape[0]])

        for key, embedder in self.embedders.items():
            ctx = nullcontext if track_gradients else torch.no_grad
            with ctx():
                metrics = embedder(batch["x"])

            # Flatten into features dict
            assert isinstance(metrics, TensorDict), (
                f"embedder {key} must return TensorDict, got {type(metrics)}"
            )
            features.update(metrics)

        return features

    def compute_conditioning(
        self,
        features: TensorDict,
        track_gradients: bool = False,
    ) -> Dict[str, Tensor]:
        """Phase 2: Transform features to conditioning tensors."""
        output = {}
        if self.conditioning_transforms is None:
            return output

        for name, conditioning_transform in self.conditioning_transforms.items():
            is_trainable = any(p.requires_grad for p in conditioning_transform.parameters())
            ctx = nullcontext if (is_trainable or track_gradients) else torch.no_grad

            try:
                with ctx():
                    emb = conditioning_transform(features)
            except KeyError as e:
                print(f"[Warning] ConditioningTransform '{name}' missing key {e}, skipping")
                continue

            output = self._collect_embedding(output, emb, name)

        return output

    def _collect_embedding(
        self,
        output: Dict,
        emb: Float[Tensor, "..."],
        name: str,
    ) -> Dict:
        """Route embedding to correct output key based on dimension."""
        out_key = self.OUTPUT_DIM2KEYS.get(emb.dim())
        if out_key is None:
            raise ValueError(f"Unsupported embedding dimension {emb.dim()} for '{name}'")

        if out_key in output:
            output[out_key] = torch.cat(
                (output[out_key], emb),
                dim=self.KEY2CATDIM[out_key],
            )
        else:
            output[out_key] = emb

        return output

    def forward(
        self,
        batch: Dict,
        track_gradients: bool = False,
        **kwargs,
    ) -> Dict:
        """Combined forward pass: compute_measurements() then compute_conditioning()."""
        # Phase 1: Compute measurements
        features = self.compute_measurements(
            batch,
            track_gradients=track_gradients,
        )

        # Phase 2: Compute conditioning
        conditioning = self.compute_conditioning(
            features,
            track_gradients=track_gradients,
        )

        # Include raw features
        conditioning["features"] = features

        return conditioning
