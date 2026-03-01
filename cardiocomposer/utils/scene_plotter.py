"""Two-layer scene plotter for anatomic 3D visualization.

Layer 1 — SceneRenderer: stateless renderer, accepts raw numpy arrays.
Layer 2 — dispatch functions: parse entity configs, pull from SamplingResults.

Typical usage::

    renderer = SceneRenderer()
    p = init_plotter(cfg)
    plot_scene(p, cfg, metrics, renderer)
    img = p.screenshot(return_img=True)

    # Multi-sample grid
    p = plot_multi_scene(cfg, metrics, renderer, n_vals_mat=[[0, 1], [2, 3]])

Entity config keys (inside cfg["entities"][name]):
    type         : str  — "labelmap" | "ellipsoids" | "domain"
    enabled      : bool — skip if False (default True)
    run / n      : int  — which [run, n_vol] to pull from metrics (or via sel_dict)
    sel_dict     : dict — optional dict with run/n_vols/n keys (legacy YAML compat)
    source       : str  — metrics top-level key, e.g. "log_sample", "cond_seed"
    structure    : str  — structure key in metrics, e.g. "chamber"
    opacity      : float
    color        : str  — hex or named color
    label_colors : dict[int, str]
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv
import torch
from jaxtyping import Float
from omegaconf import OmegaConf
from torch import Tensor

from cardiocomposer.utils.results_utils import stack_tissues

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Center of the normalized [0, 1]³ voxel coordinate system.
VOXEL_CENTER = np.array([0.5, 0.5, 0.5])

# 12 edges of a cuboid, connecting 8 corner points (0-7).
# Format for PyVista lines: [n_points_in_segment, idx0, idx1, ...]
LINES = [
    [2, 0, 1],
    [2, 2, 3],
    [2, 4, 5],
    [2, 6, 7],  # H edges
    [2, 0, 2],
    [2, 1, 3],
    [2, 4, 6],
    [2, 5, 7],  # W edges
    [2, 0, 4],
    [2, 1, 5],
    [2, 2, 6],
    [2, 3, 7],  # D edges
]


# ---------------------------------------------------------------------------
# Standalone utility functions (no class needed)
# ---------------------------------------------------------------------------


def create_ellipsoid_mesh(
    center: np.ndarray,
    eigenvectors: np.ndarray,
    axis_lengths: np.ndarray,
    n_points: int = 180,
) -> pv.PolyData:
    """Create an ellipsoid mesh from eigendecomposition parameters."""
    sphere = pv.Sphere(
        radius=1, center=(0, 0, 0), theta_resolution=n_points, phi_resolution=n_points
    )
    transform = np.zeros((4, 4))
    transform[:3, :3] = eigenvectors @ np.diag(axis_lengths * 2)
    transform[:3, 3] = center
    transform[3, 3] = 1.0
    return sphere.transform(transform, inplace=False)


def point_in_oriented_box(
    grid_coords: Float[Tensor, "height width depth 3"],
    corner_sets: Float[Tensor, "n_boxes 8 3"],
) -> Float[Tensor, "height width depth n_boxes"]:
    """Check if 3D coordinates are within oriented bounding boxes defined by corner_sets."""
    h, w, d, _ = grid_coords.shape
    p0 = corner_sets[:, 0]
    axes = torch.stack(
        [corner_sets[:, 1] - p0, corner_sets[:, 2] - p0, corner_sets[:, 4] - p0], dim=1
    )

    corners_from_p0 = corner_sets - p0.unsqueeze(1)
    corner_projs = torch.stack(
        [(corners_from_p0 * axes[:, i].unsqueeze(1)).sum(dim=-1) for i in range(3)], dim=1
    )

    proj_mins = corner_projs.min(dim=2).values
    p0 = p0 + (proj_mins.unsqueeze(-1) * axes).sum(dim=1)

    corners_from_p0 = corner_sets - p0.unsqueeze(1)
    corner_projs = torch.stack(
        [(corners_from_p0 * axes[:, i].unsqueeze(1)).sum(dim=-1) for i in range(3)], dim=1
    )
    proj_mins = corner_projs.min(dim=2).values
    proj_maxs = corner_projs.max(dim=2).values

    grid_flat = grid_coords.reshape(-1, 3)
    delta = grid_flat.unsqueeze(1) - p0.unsqueeze(0)
    grid_projs = torch.stack(
        [(delta * axes[:, i].unsqueeze(0)).sum(dim=-1) for i in range(3)], dim=-1
    )

    axis_lens_sq = (axes * axes).sum(dim=-1)
    thickness_threshold = 1e-6
    plane_envelope = 1.0 / 128.0
    is_thin = axis_lens_sq < thickness_threshold

    in_box = torch.ones_like(grid_projs[..., 0], dtype=torch.bool)
    for i in range(3):
        envelope = torch.where(is_thin[:, i], plane_envelope, 0.0)
        in_box &= (grid_projs[..., i] >= proj_mins[:, i].unsqueeze(0) - envelope) & (
            grid_projs[..., i] <= proj_maxs[:, i].unsqueeze(0) + envelope
        )

    return in_box.reshape(h, w, d, -1)


def combine_plotters(pl_full: pv.Plotter, pl_list: List[pv.Plotter]) -> pv.Plotter:
    """Transfer all actors from pl_list into pl_full."""
    for pl in pl_list:
        for name, actor in pl.actors.items():
            pl_full.add_actor(
                actor,
                reset_camera=False,
                name=None,
                culling=False,
                pickable=True,
                render=True,
                remove_existing_actor=False,
            )
    return pl_full


# ---------------------------------------------------------------------------
# Module-level surface helpers
# ---------------------------------------------------------------------------


def _compute_surface_from_labels(
    labelmap: np.ndarray,
    boundary_style: str = "all",
) -> pv.PolyData:
    """Contour a label volume into a PolyData surface mesh."""
    grid = pv.ImageData()
    grid.dimensions = labelmap.shape
    grid.point_data["values"] = labelmap.ravel(order="F")

    surface = grid.contour_labels(
        boundary_style=boundary_style,
        smoothing=False,
        output_mesh_type="quads",
        pad_background=False,
        simplify_output=False,
    )
    dims = np.array(labelmap.shape, dtype=np.float32)
    surface.points = surface.points / dims - VOXEL_CENTER
    return surface


def _compute_surface_colors(
    surface: pv.PolyData,
    custom_color_flag: bool = False,
    label_colors: Optional[Dict[int, str]] = None,
) -> Tuple[Optional[np.ndarray], Optional[List[str]], bool]:
    """Compute per-cell labels and colormap from surface mesh."""
    if custom_color_flag and label_colors is not None:
        labels = surface.cell_data["boundary_labels"][:, 0]
        max_label = max(label_colors.keys())
        cmap = ["gray"] * (max_label + 1)
        for label, color_val in label_colors.items():
            cmap[label] = color_val
        return labels, cmap, False
    return None, None, True


def _mask_labelmap_by_domain(
    labelmap: Float[Tensor, "channels height width depth"],
    domain_corners: Float[Tensor, "n_boxes 8 3"],
    background_label: int = 0,
) -> Float[Tensor, "channels height width depth"]:
    """Zero voxels outside domain boxes."""
    h, w, d = labelmap.shape[-3:]
    domain_corners = domain_corners.reshape(-1, 8, 3)

    grid_coords = torch.stack(
        torch.meshgrid(
            torch.linspace(0, 1, h, device=labelmap.device),
            torch.linspace(0, 1, w, device=labelmap.device),
            torch.linspace(0, 1, d, device=labelmap.device),
            indexing="ij",
        ),
        dim=-1,
    )
    voxel_mask = point_in_oriented_box(grid_coords, domain_corners.to(labelmap.device))
    combined_mask = voxel_mask.any(dim=-1)
    return torch.where(
        combined_mask,
        labelmap,
        torch.tensor(background_label, dtype=labelmap.dtype, device=labelmap.device),
    )


# ---------------------------------------------------------------------------
# Layer 1: SceneRenderer
# ---------------------------------------------------------------------------


class SceneRenderer:
    """Lightweight 3D renderer. No config or TensorDict required.

    Usage:
        renderer = SceneRenderer()
        p = pv.Plotter(off_screen=True)
        renderer.render_ellipsoids(p, centers, covariances, color="red")
        renderer.render_labelmap(p, labelmap)
        p.screenshot("scene.png")
    """

    # -- Render methods ---------------------------------------------------

    def render_labelmap(
        self,
        plotter: pv.Plotter,
        labelmap: np.ndarray,
        global_transform: np.ndarray = np.eye(4),
        opacity: float = 0.8,
        custom_color_flag: bool = True,
        label_colors: Optional[Dict[int, str]] = None,
        filter_labels: Optional[List[int]] = None,
        domain_corners: Optional[np.ndarray] = None,
        boundary_style: str = "all",
        **kwargs,
    ) -> None:
        """Render a labelmap as a contoured surface mesh."""
        labelmap_t = torch.tensor(labelmap)
        labelmap_t = torch.nn.functional.pad(labelmap_t, (1, 1, 1, 1, 1, 1), value=0)

        if domain_corners is not None:
            domain_tensor = torch.tensor(domain_corners, dtype=torch.float32)
            labelmap_t = _mask_labelmap_by_domain(labelmap_t.squeeze(), domain_tensor)
            if labelmap_t.ndim == 3:
                labelmap_t = labelmap_t.unsqueeze(0)

        if filter_labels:
            mask = torch.isin(labelmap_t, torch.tensor(filter_labels))
            labelmap_t = torch.where(mask, labelmap_t, torch.zeros_like(labelmap_t))

        label_vol = labelmap_t.squeeze().cpu().numpy()
        surface = _compute_surface_from_labels(label_vol, boundary_style=boundary_style)
        if surface.n_points == 0:
            print("Warning: Surface has no points, skipping")
            return

        labels, cmap, show_scalar_bar = _compute_surface_colors(
            surface, custom_color_flag, label_colors
        )

        global_transform = np.asarray(global_transform).squeeze()
        if not np.allclose(global_transform, np.eye(4)):
            surface.transform(global_transform, inplace=True)

        plotter.add_mesh(
            surface,
            scalars=labels,
            cmap=cmap,
            opacity=opacity,
            show_scalar_bar=show_scalar_bar,
            show_edges=False,
        )

    def render_ellipsoids(
        self,
        plotter: pv.Plotter,
        centers: np.ndarray,
        covariances: np.ndarray,
        color: str = "red",
        opacity: float = 0.9,
        valid_range: float = 0.2,
        **kwargs,
    ) -> None:
        """Render ellipsoids from centers and covariance matrices.

        Ellipsoids whose (pre-origin-subtraction) centroid lies outside
        [-valid_range, 1+valid_range] in any axis are skipped — this filters
        degenerate measurements from empty segmentations (e.g. label not present
        in a synthetic volume) that would otherwise collapse the camera framing.
        Valid centroids for cardiocompose anatomy lie within [0, 1].
        """
        raw_centers = np.asarray(centers).reshape(-1, 3)
        covariances = np.asarray(covariances).reshape(-1, 3, 3)
        centers = raw_centers - VOXEL_CENTER  # shift to renderer origin

        n_skipped = 0
        for raw_c, center, covariance in zip(raw_centers, centers, covariances):
            # Skip NaN / Inf centers
            if np.isnan(raw_c).any() or np.isinf(raw_c).any():
                n_skipped += 1
                continue
            # Skip centroids that are far outside [0, 1] voxel space
            if np.any(raw_c < -valid_range) or np.any(raw_c > 1 + valid_range):
                n_skipped += 1
                continue
            if np.isnan(covariance).any():
                n_skipped += 1
                continue
            covariance_stable = covariance + 1e-6 * np.eye(3)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance_stable)
            axis_lengths = np.sqrt(np.abs(eigenvalues))

            ellipsoid_surface = create_ellipsoid_mesh(center, eigenvectors, axis_lengths)
            plotter.add_mesh(
                ellipsoid_surface,
                color=color,
                opacity=opacity,
                smooth_shading=False,
                culling=False,
            )
        if n_skipped:
            print(
                f"  render_ellipsoids: skipped {n_skipped}/{len(raw_centers)} "
                f"out-of-range or NaN ellipsoids"
            )

    def render_domain(
        self,
        plotter: pv.Plotter,
        domain_corners: np.ndarray,
        color: str = "black",
        **kwargs,
    ) -> None:
        """Render wireframe sampling boxes from corner points."""
        domain_corners = np.asarray(domain_corners).reshape(-1, 8, 3)
        all_scaled_corners = domain_corners - VOXEL_CENTER
        flat_lines = np.hstack(LINES)
        for scaled_corners in all_scaled_corners:
            box_polydata = pv.PolyData(scaled_corners, lines=flat_lines)
            plotter.add_mesh(box_polydata, style="wireframe", color=color, line_width=2)


# ---------------------------------------------------------------------------
# Layer 2: Composition functions
# ---------------------------------------------------------------------------


def _apply_vtk_camera(plotter, pos, focal, up, elevation, azimuth, zoom, scale=(1, 1, 1)):
    """Set camera via VTK directly — bypasses PyVista property/method ambiguity."""
    vtk_cam = plotter.renderer.GetActiveCamera()
    vtk_cam.SetPosition(*pos)
    vtk_cam.SetFocalPoint(*focal)
    vtk_cam.SetViewUp(*up)
    vtk_cam.Elevation(elevation)
    vtk_cam.Azimuth(azimuth)
    vtk_cam.OrthogonalizeViewUp()
    # Sync VTK camera state to PyVista so off-screen rendering picks up
    # the position computed by Elevation/Azimuth rotations.
    plotter.camera_position = [
        vtk_cam.GetPosition(),
        vtk_cam.GetFocalPoint(),
        vtk_cam.GetViewUp(),
    ]
    if zoom != 1.0:
        vtk_cam.Zoom(zoom)
    plotter.set_scale(*scale)
    plotter.renderer.ResetCameraClippingRange()


def _setup_plotter_camera(plotter: pv.Plotter, cam_cfg: dict) -> None:
    """Apply camera settings from a cfg camera block to plotter."""
    if not cam_cfg:
        return
    _apply_vtk_camera(
        plotter,
        pos=list(cam_cfg.get("position", [3.5, 0, 0])),
        focal=[0, 0, 0],
        up=list(cam_cfg.get("up", [0, 0, 1])),
        elevation=cam_cfg.get("elevation", 0),
        azimuth=cam_cfg.get("azimuth", 0),
        zoom=cam_cfg.get("zoom", 1.0),
        scale=cam_cfg.get("scale", [1, 1, 1]),
    )


def init_plotter(cfg) -> pv.Plotter:
    """Create and configure a PyVista plotter from scene config."""
    plotter = pv.Plotter(off_screen=cfg.get("off_screen", True))
    plotter.enable_lightkit()
    return plotter


def plot_scene(
    plotter: pv.Plotter,
    cfg,
    metrics,
    renderer: SceneRenderer,
    vols=None,
) -> pv.Plotter:
    """Render all entities from cfg["entities"] onto plotter."""
    entities = cfg.get("entities", {})
    for name, entity_cfg in entities.items():
        if entity_cfg.get("enabled", True):
            plot_entity(plotter, name, entity_cfg, metrics, renderer, vols=vols)
    _setup_plotter_camera(plotter, cfg.get("camera", {}))
    return plotter


def plot_multi_scene(
    cfg,
    metrics,
    renderer: SceneRenderer,
    n_vals_mat: List[List[int]],
    run: int = 0,
    show_text: bool = False,
    vols=None,
) -> pv.Plotter:
    """Render a grid of scenes for different n values.

    n_vals_mat is a list of rows; each row is a list of n indices to show.
    All subplots share the same run index.
    """
    nrows = len(n_vals_mat)
    ncols = max(len(r) for r in n_vals_mat) if n_vals_mat else 1
    p_full = pv.Plotter(shape=(nrows, ncols), border=True, border_width=5)

    for i, n_val_list in enumerate(n_vals_mat):
        for j, n_val in enumerate(n_val_list):
            cfg_plot = _override_run_n(cfg, run, n_val)
            p = init_plotter(cfg_plot)
            plot_scene(p, cfg_plot, metrics, renderer, vols=vols)
            p_full.subplot(i, j)
            if show_text:
                p_full.add_text(f"n={n_val}", font_size=12, position="upper_edge")
            combine_plotters(p_full, [p])

    p_full.link_views()
    _setup_plotter_camera(p_full, cfg.get("camera", {}))
    return p_full


# ---------------------------------------------------------------------------
# Entity handlers — each extracts data from config, calls renderer
# ---------------------------------------------------------------------------


def _get_run_n(entity_cfg) -> Tuple[int, int]:
    """Extract (run, n) from entity config dict, with sel_dict fallback."""
    run = entity_cfg.get("run", 0)
    n = entity_cfg.get("n", 0)
    sel_dict = entity_cfg.get("sel_dict") or {}
    run = sel_dict.get("run", run)
    n = sel_dict.get("n_vols", sel_dict.get("n", n))
    return int(run), int(n)


def plot_entity(plotter, entity_name, entity_cfg, metrics, renderer, **kwargs):
    """Dispatch one entity to its handler. Failures print a warning, don't crash."""
    handler = ENTITY_HANDLERS.get(entity_cfg.get("type"))
    if handler is None:
        print(f"Unknown entity type: {entity_cfg.get('type')}")
        return
    try:
        handler(plotter, entity_cfg, metrics, renderer, **kwargs)
    except Exception as e:
        print(f"Skipping {entity_name}: {e}")


def _handle_labelmap(plotter, entity_cfg, metrics, renderer, vols=None, **kwargs):
    run, n = _get_run_n(entity_cfg)
    if vols is None:
        raise ValueError("No labelmap data: pass vols to plot_scene()")
    labelmap = vols[run, n].cpu().numpy()

    domain_corners = None
    if entity_cfg.get("mask_by_domain", False):
        structure = entity_cfg.get("structure")
        source = entity_cfg.get("source", "log_sample")
        sample = metrics[source][run, n]
        if structure in sample.keys() and "domain_box" in sample[structure].keys():
            domain_corners = stack_tissues(sample[structure]["domain_box"])

    renderer.render_labelmap(
        plotter,
        labelmap,
        domain_corners=domain_corners,
        opacity=entity_cfg.get("opacity", 0.8),
        custom_color_flag=entity_cfg.get("custom_color_flag", True),
        label_colors=entity_cfg.get("label_colors"),
        filter_labels=entity_cfg.get("filter_labels"),
        boundary_style=entity_cfg.get("boundary_style", "all"),
    )


def _validate_source_structure(metrics, source, structure):
    """Check source/structure exist, return source TD or None."""
    if source not in metrics.keys():
        print(f"  Skipping: source '{source}' not in metrics (available: {list(metrics.keys())})")
        return None
    if structure not in metrics[source].keys():
        print(
            f"  Skipping: structure '{structure}' not in {source} "
            f"(available: {list(metrics[source].keys())})"
        )
        return None
    return metrics[source]


def _handle_ellipsoids(plotter, entity_cfg, metrics, renderer, **kwargs):
    run, n = _get_run_n(entity_cfg)
    structure = entity_cfg.get("structure")
    source = entity_cfg.get("source", "log_sample")
    source_td = _validate_source_structure(metrics, source, structure)
    if source_td is None:
        return
    geom_td = source_td[run, n][structure]
    if "center" not in geom_td.keys() or "covariance" not in geom_td.keys():
        print(
            f"  Skipping ellipsoids for {source}/{structure}: "
            f"missing center/covariance (keys: {list(geom_td.keys())})"
        )
        return
    centroid = stack_tissues(geom_td["center"])
    covariance = stack_tissues(geom_td["covariance"])
    renderer.render_ellipsoids(
        plotter,
        centroid,
        covariance,
        color=entity_cfg.get("color", "red"),
        opacity=entity_cfg.get("opacity", 0.9),
    )


def _handle_domain(plotter, entity_cfg, metrics, renderer, **kwargs):
    run, n = _get_run_n(entity_cfg)
    structure = entity_cfg.get("structure")
    source = entity_cfg.get("source", "log_sample")
    source_td = _validate_source_structure(metrics, source, structure)
    if source_td is None:
        return
    struct_td = source_td[run, n][structure]
    if "domain_box" not in struct_td.keys():
        print(
            f"  Skipping domain for {source}/{structure}: "
            f"no domain_box (keys: {list(struct_td.keys())})"
        )
        return
    domain = stack_tissues(struct_td["domain_box"])
    renderer.render_domain(
        plotter,
        domain,
        color=entity_cfg.get("color", "black"),
    )


ENTITY_HANDLERS = {
    "labelmap": _handle_labelmap,
    "ellipsoids": _handle_ellipsoids,
    "measured_ellipsoids": _handle_ellipsoids,
    "domain": _handle_domain,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _override_run_n(cfg, run, n):
    """Deep-copy cfg and set run/n directly on all entity configs.

    OmegaConf interpolations are resolved at compose-time, so we mutate
    entity dicts directly rather than changing any global interpolation source.
    """
    cfg_copy = copy.deepcopy(cfg)
    OmegaConf.set_struct(cfg_copy, False)
    for entity_cfg in cfg_copy.get("entities", {}).values():
        entity_cfg["run"] = run
        entity_cfg["n"] = n
    return cfg_copy
