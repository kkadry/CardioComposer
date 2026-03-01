"""Result containers for anatomic generative modeling.

Reading guide:
    AnatomicMeasurements        Three-tier TensorDict {structure: {measurement: {tissue: tensor}}}
    AnatomicSamplingResults     Generated samples [R, N], with optional conditioning
    EvalResults                 Dataclass wrapping a single run (save/load to .pth)

Public utilities:
    stack_tissues                Stack tissue keys -> numpy (also used by scene_plotter)
    MEASUREMENT_COLUMNS          Column names for ellipsoid DataFrames
"""

import dataclasses
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from tensordict import NonTensorStack, TensorDict
from torch import Tensor

# -- Constants & Helpers -------------------------------------------------------

# mass=volume fraction, cx/cy/cz=centroid coords, theta/phi=principal axis orientation,
# eig1/eig2/eig3=covariance eigenvalues (ascending order)
MEASUREMENT_COLUMNS = ["mass", "cx", "cy", "cz", "theta", "phi", "eig1", "eig2", "eig3"]


def stack_tissues(td: TensorDict) -> np.ndarray:
    """Stack tissue keys -> [n_tissues, ...] numpy array."""
    tensors = [td[t].unsqueeze(0) if td[t].ndim == 0 else td[t] for t in td.keys()]
    return torch.stack(tensors, dim=0).float().cpu().numpy()


# -- AnatomicMeasurements -----------------------------------------------------


class AnatomicMeasurements(TensorDict):
    """Three-tier anatomic metrics: {structure: {measurement: {tissue: tensor}}}."""

    @property
    def structures(self) -> List[str]:
        """Structure keys (top-level sub-TensorDicts)."""
        return [k for k in self.keys() if isinstance(self.get(k), TensorDict)]

    def measurements(self, structure: str) -> List[str]:
        """Measurement keys for a given structure."""
        return list(self[structure].keys())

    def tissues(self, structure: str, measurement: str) -> List[str]:
        """Tissue keys for a given structure and measurement."""
        return list(self[structure][measurement].keys())

    def __repr__(self):
        lines = [f"AnatomicMeasurements(batch_size={list(self.batch_size)})"]
        for s in self.structures:
            meas = self.measurements(s)
            if meas:
                t = self.tissues(s, meas[0])
                lines.append(f"  {s}: {', '.join(meas)} | tissues=[{', '.join(t)}]")
        return "\n".join(lines)


# -- Ellipsoid Accessors (_EllipsoidMixin) ------------------------------------


class _EllipsoidMixin:
    """Mixin providing ellipsoid geometry accessors for TensorDict subclasses.

    Expects ``self`` to behave like a TensorDict with source keys
    (e.g. ``"log_sample"``) mapping to nested structure TDs.
    """

    def _validate_source(self, source: str) -> None:
        """Raise KeyError if *source* is not a top-level key."""
        if source not in self.keys():
            raise KeyError(
                f"{type(self).__name__} has no source '{source}'. "
                f"Available keys: {list(self.keys())}"
            )

    def _format_repr(self) -> str:
        """Shared repr for result TensorDict subclasses."""
        lines = [f"{type(self).__name__}(batch_size={list(self.batch_size)})"]
        for key in self.keys():
            val = self.get(key)
            if isinstance(val, AnatomicMeasurements):
                lines.append(f"  {key}: AnatomicMeasurements [{', '.join(val.structures)}]")
            elif isinstance(val, torch.Tensor):
                lines.append(f"  {key}: {list(val.shape)} {val.dtype}")
            else:
                lines.append(f"  {key}: {type(val).__name__}")
        return "\n".join(lines)

    def to_ellipsoid_geom(
        self,
        structure: str,
        run: int | slice = slice(None),
        n: int | slice = slice(None),
        source: str = "log_sample",
    ) -> Dict[str, np.ndarray]:
        """All ellipsoid data -> numpy dict with 7 keys.

        Tissues stacked on axis 0: [T, *batch_dims, E, ...].
        """
        self._validate_source(source)
        geom_td = self[source][run, n][structure]
        mass = stack_tissues(geom_td["mass"])
        centroid = stack_tissues(geom_td["center"])
        cov = stack_tissues(geom_td["covariance"])

        eigvals, eigvecs = np.linalg.eigh(cov)
        v = eigvecs[..., -1].copy()
        v[v[..., 2] < 0] *= -1
        r = np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-8)
        theta = np.degrees(np.arccos(v[..., 2:3] / r)).squeeze(-1)
        phi = np.degrees(np.arctan2(v[..., 1:2], v[..., 0:1])).squeeze(-1)

        return {
            "mass": mass,
            "centroid": centroid,
            "covariance": cov,
            "eigenvalues": eigvals,
            "eigenvectors": eigvecs,
            "theta": theta,
            "phi": phi,
        }

    def ellipsoid_structures(self, source: str = "log_sample") -> List[str]:
        """Structure keys that have ellipsoid measurements (mass, center, covariance)."""
        self._validate_source(source)
        return [
            k
            for k in self[source].keys()
            if isinstance(self[source][k], TensorDict)
            and all(m in self[source][k] for m in ("mass", "center", "covariance"))
        ]

    def to_ellipsoid_dataframe(
        self,
        source: str = "log_sample",
        structures: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """All ellipsoid structures -> wide DataFrame.

        Columns: structure, tissue, run, n_vol, ellipsoid,
                 mass, cx, cy, cz, theta, phi, eig1, eig2, eig3.
        """
        self._validate_source(source)
        structures = structures or self.ellipsoid_structures(source)

        frames = []
        for structure in structures:
            geom = self.to_ellipsoid_geom(structure, source=source)
            tissue_keys = list(self[source][structure]["mass"].keys())

            mass = geom["mass"]  # [T, R, N, E]
            centroid = geom["centroid"]
            theta, phi = geom["theta"], geom["phi"]
            eigvals = geom["eigenvalues"]

            # Normalize to [T, R, N, E] -- insert R=1 if only 1D batch
            if mass.ndim == 3:
                mass = mass[:, np.newaxis]
                centroid = centroid[:, np.newaxis]
                theta = theta[:, np.newaxis]
                phi = phi[:, np.newaxis]
                eigvals = eigvals[:, np.newaxis]

            T, R, N, E = mass.shape[:4]
            idx = pd.MultiIndex.from_product(
                [tissue_keys, range(R), range(N), range(E)],
                names=["tissue", "run", "n_vol", "ellipsoid"],
            )
            data = np.column_stack(
                [
                    mass.reshape(-1, 1),
                    centroid.reshape(-1, 3),
                    theta.reshape(-1, 1),
                    phi.reshape(-1, 1),
                    eigvals.reshape(-1, 3),
                ]
            )
            df = pd.DataFrame(data, index=idx, columns=MEASUREMENT_COLUMNS).reset_index()
            df["structure"] = structure
            frames.append(df)

        if not frames:
            return pd.DataFrame(
                columns=["structure", "tissue", "run", "n_vol", "ellipsoid"] + MEASUREMENT_COLUMNS
            )
        return pd.concat(frames, ignore_index=True)

    def to_measurements_td(self, run: int = 0) -> TensorDict:
        """Extract [N] metrics TD with subjects from this result's [1, N] wrapping."""
        indexed = self[run]
        td = indexed["log_sample"]
        subj = indexed["subjects"]
        # Indexing a NonTensorStack with int returns a plain list;
        # re-wrap to avoid FutureWarning on list-to-TD assignment.
        td["subjects"] = NonTensorStack(*subj, batch_size=[len(subj)])
        return td


# -- Result TensorDicts --------------------------------------------------------


class AnatomicSamplingResults(_EllipsoidMixin, TensorDict):
    """Batch results from a generative sampling run. Always batch_size=[R, N].

    Keys:
        log_sample (AnatomicMeasurements) -- eval-logger measurements [R, N]
        cond_sample (AnatomicMeasurements, optional) -- conditioner on x_hat at seed domain
        cond_seed (AnatomicMeasurements, optional) -- conditioner on seed
        cond_loss (AnatomicMeasurements, optional) -- |cond_sample - cond_seed|
        x_hats (Tensor [R, N, H, W, D], optional) -- labelmaps
        subjects (NonTensorStack, optional) -- subject IDs

    Construction auto-unsqueezes to add run dim:
        m = AnatomicSamplingResults(batch_td)                    # [1, N] log-only
        m = AnatomicSamplingResults(batch_td, cond_td)           # [1, N] with cond
        m = AnatomicSamplingResults(batch_td, cond_td, x_hat_bin,
                                    subjects=["p01", "p02"])     # [1, N] full
    """

    def __init__(
        self,
        batch_td: "AnatomicMeasurements",
        cond_td: Optional[TensorDict] = None,
        x_hat_bin: Optional[Tensor] = None,
        subjects: Optional[List[str]] = None,
    ):
        data = {"log_sample": AnatomicMeasurements(batch_td.unsqueeze(0))}
        if cond_td is not None:
            data["cond_sample"] = AnatomicMeasurements(cond_td["sample"].unsqueeze(0))
            data["cond_seed"] = AnatomicMeasurements(cond_td["seed"].unsqueeze(0))
            data["cond_loss"] = AnatomicMeasurements(cond_td["loss"].unsqueeze(0))
        if x_hat_bin is not None:
            data["x_hats"] = x_hat_bin.argmax(dim=1).to(torch.int8).unsqueeze(0)
        if subjects is not None:
            nts = NonTensorStack(*subjects, batch_size=[len(subjects)])
            data["subjects"] = nts.unsqueeze(0)
        super().__init__(data, batch_size=[1, *batch_td.batch_size])

    def __repr__(self):
        return self._format_repr()



# -- Result Dataclasses --------------------------------------------------------


def _save_dataclass(obj, path: str):
    """Serialize a dataclass to .pth."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}, path)


def _load_dataclass(cls, path: str, **load_kwargs):
    """Deserialize a dataclass from .pth, tolerating missing/extra keys."""
    raw = torch.load(path, weights_only=False, **load_kwargs)
    field_defaults = {
        f.name: f.default for f in dataclasses.fields(cls) if f.default is not dataclasses.MISSING
    }
    return cls(**{name: raw.get(name, default) for name, default in field_defaults.items()})


@dataclass
class EvalResults:
    """Flat container for a single eval run output [1, N]."""

    anatomic_results: Optional[AnatomicSamplingResults] = None
    x_hats: Optional[Tensor] = None
    cfg_eval: Optional[DictConfig] = None
    cfg_diffusion: Optional[DictConfig] = None
    sampling_time: Optional[float] = None

    def save(self, path: str):
        _save_dataclass(self, path)

    @classmethod
    def load(cls, path: str) -> "EvalResults":
        return _load_dataclass(cls, path)
