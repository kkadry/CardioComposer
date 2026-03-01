"""Shared utilities for CardioComposer tutorial notebooks."""

import contextlib
import copy
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torchio as tio
from PIL import Image, ImageDraw
from tensordict import TensorDict

__all__ = [
    "PROJECT_ROOT",
    "SEED_PATH",
    "LABEL_COLORS",
    "WINDOW_SIZE",
    "DEFAULT_CAMERA",
    "TISSUE_KEYS",
    "DEFAULT_SCENE_CFG",
    "print_td_tree",
    "display_measurements",
    "display_measurements_comparison",
    "display_encoder",
    "display_conditioning",
    "display_cond_losses",
    "display_loss_table",
    "load_seed_voxel",
    "setup_pyvista",
    "display_labelmap",
    "suppress_stdout",
    "side_by_side",
    "load_hydra_config",
]


# ── Path Constants ──────────────────────────────────────────────────────────

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
SEED_PATH = PROJECT_ROOT / "data" / "s0891.nii.gz"


# ── Visualization Constants ─────────────────────────────────────────────────

# Label index → hex color (0=bg, 1=Aorta, 2=PA, ..., 10=Myo)
LABEL_COLORS: Dict[int, str] = {
    0: "#8DD3C7", 1: "#BC80BD", 2: "#BEBADA", 3: "#80B1D3",
    4: "#FFED6F", 5: "#B3DE69", 6: "#D9D9D9", 7: "#FFFFB3",
    8: "#CCEBB8", 9: "#FFED6F", 10: "#FDB462",
}

WINDOW_SIZE: Tuple[int, int] = (300, 300)

# Standard frontal view. Embedder notebook overrides up/zoom for oblique view.
DEFAULT_CAMERA: Dict = {
    "position": [3.5, 0, 0],
    "elevation": 60,
    "azimuth": -225,
    "up": [0, 0, 1],
    "zoom": 1.0,
    "scale": [1, 1, 1],
}

# Tissue label names indexed by voxel label value (0=bg, 1=Aorta, ..., 10=Myo)
TISSUE_KEYS: List[str] = [
    "background", "Aorta", "PA", "PV", "IVC", "SVC",
    "LA", "RA", "LV", "RV", "Myo",
]

# Default scene config for SceneRenderer — do not modify in place, use copy.deepcopy()
DEFAULT_SCENE_CFG: Dict = {
    "off_screen": True,
    "camera": DEFAULT_CAMERA,
    "entities": {
        "labelmap": {
            "type": "labelmap",
            "run": 0, "n": 0, "opacity": 1,
            "custom_color_flag": True,
            "label_colors": LABEL_COLORS,
            "boundary_style": "all",
        },
        "ellipsoids": {
            "type": "ellipsoids",
            "run": 0, "n": 0,
            "source": "measurements",
            "structure": "chamber",
            "color": "#e6194b",
            "opacity": 0.9,
        },
    },
}


# ── TensorDict Display ─────────────────────────────────────────────────────

def print_td_tree(td: TensorDict, prefix: str = "") -> None:
    """Pretty-print a nested TensorDict as a tree."""
    keys = list(td.keys())
    for i, key in enumerate(keys):
        is_last = i == len(keys) - 1
        connector = "└── " if is_last else "├── "
        child_prefix = prefix + ("    " if is_last else "│   ")
        if isinstance(td[key], TensorDict):
            print(f"{prefix}{connector}{key}")
            print_td_tree(td[key], child_prefix)
        else:
            print(f"{prefix}{connector}{key}: {list(td[key].shape)}")


def display_encoder(encoder: "torch.nn.Module") -> None:
    """Print an AnatomicEncoder as a box-drawing tree."""
    print("AnatomicEncoder")
    print("├── Embedders")
    emb_items = list(encoder.embedders.items())
    for i, (key, emb) in enumerate(emb_items):
        branch = "└──" if i == len(emb_items) - 1 else "├──"
        parser = emb.parser.__class__.__name__
        meas = ", ".join(m.__class__.__name__ for m in emb.measurements.values())
        print(f"│   {branch} {key}: {parser} → {meas}")
    print("└── Transforms")
    ct_items = list(encoder.conditioning_transforms.items())
    for i, (key, t) in enumerate(ct_items):
        branch = "└──" if i == len(ct_items) - 1 else "├──"
        print(f"    {branch} {key}: {t.__class__.__name__}({t.extra_repr()})")


_ROUTE_LABELS = {
    "vector": "2D global",
    "crossattn": "3D sequence",
    "concat_img": "4D spatial",
    "concat": "5D voxel",
}


def display_conditioning(conditioning: Dict[str, torch.Tensor]) -> None:
    """Print conditioning route shapes with dimensionality labels."""
    for key, val in conditioning.items():
        label = _ROUTE_LABELS.get(key, "")
        ch = val.shape[1]
        suffix = f"  ({ch} ch, {label})" if label else f"  ({ch} ch)"
        print(f"  {key}: {list(val.shape)}{suffix}")


def display_cond_losses(cond_td: TensorDict) -> None:
    """Print conditional logging results with a per-tissue loss table."""
    print("Keys:", ", ".join(cond_td.keys()))
    if "loss" not in cond_td.keys():
        return
    loss_td = cond_td["loss"]
    for structure in loss_td.keys():
        struct_td = loss_td[structure]
        metrics = list(struct_td.keys())
        tissues = list(struct_td[metrics[0]].keys())
        col_w = {m: max(len(m), 8) for m in metrics}
        print(f"\n{structure} losses (sample vs seed):")
        print(f"  {'tissue':<6}  " + "  ".join(f"{m:<{w}}" for m, w in col_w.items()))
        print(f"  {'─' * 6}  " + "  ".join("─" * w for w in col_w.values()))
        for tissue in tissues:
            vals = "  ".join(
                f"{struct_td[m][tissue].item():<{w}.4f}" for m, w in col_w.items()
            )
            print(f"  {tissue:<6}  {vals}")


def display_measurements(td: TensorDict) -> None:
    """Print an AnatomicMeasurements TensorDict with per-tissue values."""
    print(td)
    print()
    print_td_tree(td)
    print()
    for structure in td.keys():
        if not isinstance(td[structure], TensorDict):
            continue
        if "mass" not in td[structure].keys():
            continue
        for tissue in td[structure]["mass"].keys():
            m = td[structure]["mass"][tissue].item()
            c = td[structure]["center"][tissue].squeeze().tolist()
            cov = td[structure]["covariance"][tissue].squeeze()
            print(f"  {tissue}  mass={m:.6f}  center=[{', '.join(f'{v:.3f}' for v in c)}]")
            cov_rows = str(cov.numpy()).split("\n")
            print(f"  {' ' * len(tissue)}  covariance={cov_rows[0]}")
            for row in cov_rows[1:]:
                print(f"  {' ' * len(tissue)}              {row}")


def display_loss_table(loss_dict, title=None):
    """Print a loss dict as an aligned table with components first, then total.

    Expects dict with key "loss" (total) and component keys like "geo.mass".
    """
    if title:
        print(title)
    component_keys = [k for k in loss_dict if k != "loss"]
    col_w = max((len(k) for k in loss_dict), default=8)
    for k in component_keys:
        print(f"  {k:<{col_w}}  {loss_dict[k].item():.6f}")
    if "loss" in loss_dict:
        print(f"  {'─' * col_w}  {'─' * 10}")
        print(f"  {'total':<{col_w}}  {loss_dict['loss'].item():.6f}")


def display_measurements_comparison(named_tds, structure=None):
    """Print a compact columnar comparison of measurement TensorDicts.

    Column order follows dict insertion order: {"Seed": td1, "Uncond": td2, ...}.
    Shows mass, center, and covariance eigenvalues (= ellipsoid axis lengths).
    """
    names = list(named_tds.keys())
    tds = list(named_tds.values())
    # auto-detect structure
    if structure is None:
        structure = next(
            k for k in tds[0].keys() if isinstance(tds[0][k], TensorDict)
        )
    struct_tds = [td[structure] for td in tds]
    tissues = list(struct_tds[0]["mass"].keys())

    col_w = max(12, max(len(n) for n in names))
    header = f"  {'tissue':<10}  {'metric':<10}" + "".join(
        f"  {n:>{col_w}}" for n in names
    )
    sep = f"  {'─' * 10}  {'─' * 10}" + "".join(f"  {'─' * col_w}" for _ in names)
    print(header)
    print(sep)

    for tissue in tissues:
        # mass
        vals = [std["mass"][tissue].item() for std in struct_tds]
        print(
            f"  {tissue:<10}  {'mass':<10}"
            + "".join(f"  {v:>{col_w}.6f}" for v in vals)
        )
        # center
        for i, dim in enumerate(["cx", "cy", "cz"]):
            vals = [
                std["center"][tissue].squeeze().flatten()[:3][i].item()
                for std in struct_tds
            ]
            print(
                f"  {'':<10}  {dim:<10}"
                + "".join(f"  {v:>{col_w}.4f}" for v in vals)
            )
        # covariance eigenvalues (ellipsoid axis lengths)
        for i, eig in enumerate(["eig1", "eig2", "eig3"]):
            vals = []
            for std in struct_tds:
                cov = std["covariance"][tissue].squeeze()
                if cov.dim() > 2:
                    cov = cov.squeeze(0)  # handle [1, 3, 3] -> [3, 3]
                vals.append(torch.linalg.eigvalsh(cov)[i].item())
            print(
                f"  {'':<10}  {eig:<10}"
                + "".join(f"  {v:>{col_w}.6f}" for v in vals)
            )
        print()


# ── Data Loading ────────────────────────────────────────────────────────────

def load_seed_voxel(
    seed_path: Optional[Path] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load a NIfTI seed volume and return (voxel, vols).

    voxel is one-hot [1, C, H, W, D], vols is integer labelmap [1, 1, H, W, D].
    """
    path = seed_path or SEED_PATH
    assert path.exists(), (
        f"Seed file not found: {path}\n"
        "Run 'pixi run setup-data' from the project root to extract the dataset."
    )
    label_map = tio.LabelMap(str(path))
    voxel = label_map.data.unsqueeze(0).float()
    vols = voxel.argmax(dim=1, keepdim=True)
    return voxel, vols


# ── Visualization Setup ────────────────────────────────────────────────────

def setup_pyvista() -> None:
    """Suppress VTK warnings and configure PyVista for off-screen rendering."""
    from vtkmodules.vtkCommonCore import vtkLogger
    vtkLogger.SetStderrVerbosity(vtkLogger.VERBOSITY_OFF)
    import pyvista as pv
    pv.OFF_SCREEN = True
    pv.global_theme.background = "white"


def display_labelmap(vols, cfg=None, metrics=None, window_size=None):
    """Render a labelmap (with optional ellipsoid overlays) and return a PIL Image.

    Uses a labelmap-only subset of DEFAULT_SCENE_CFG when cfg is None.
    When cfg is provided, it is used as-is (caller controls entity selection).
    Lazily imports scene_plotter to avoid forcing PyVista at module load.
    """
    import cardiocomposer.utils.scene_plotter as sp

    if cfg is None:
        cfg = copy.deepcopy(DEFAULT_SCENE_CFG)
        cfg["entities"] = {"labelmap": cfg["entities"]["labelmap"]}
    if metrics is None:
        metrics = {}
    renderer = sp.SceneRenderer()
    p = sp.init_plotter(cfg)
    p.window_size = window_size or WINDOW_SIZE
    sp.plot_scene(p, cfg, metrics, renderer, vols=vols)
    img = Image.fromarray(p.screenshot(return_img=True))
    p.close()
    return img


# ── Output Suppression ────────────────────────────────────────────────────


@contextlib.contextmanager
def suppress_stdout():
    """Suppress stdout prints (e.g., during model loading)."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


# ── Image Composition ──────────────────────────────────────────────────────

def side_by_side(
    imgs: List[Image.Image],
    titles: List[str],
    pad: int = 10,
) -> Image.Image:
    """Create an N-panel horizontal composite with centered titles."""
    w, h = imgs[0].size
    composite = Image.new(
        "RGB", (w * len(imgs) + pad * (len(imgs) - 1), h + 30), "white"
    )
    draw = ImageDraw.Draw(composite)
    for i, (img, title) in enumerate(zip(imgs, titles)):
        x_off = i * (w + pad)
        composite.paste(img, (x_off, 30))
        bbox = draw.textbbox((0, 0), title)
        tw = bbox[2] - bbox[0]
        draw.text((x_off + (w - tw) // 2, 5), title, fill="black")
    return composite


# ── Hydra Helpers ───────────────────────────────────────────────────────────

def load_hydra_config(config_name: str = "generate", overrides: Optional[List[str]] = None):
    """Load a Hydra config, clearing any prior GlobalHydra state.

    Assumes cwd is PROJECT_ROOT (call os.chdir(PROJECT_ROOT) before this).
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    config_dir = str(PROJECT_ROOT / "configs")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=config_name, overrides=overrides or [])
    return cfg
