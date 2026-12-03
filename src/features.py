"""Per-region spatio-temporal crowd dynamics feature extraction.

Computes the 12 per-region scalar parameters for each frame t and region (r, c):
  0: speed         - Mean optical flow magnitude in region
  1: direction     - Dominant motion direction in [-pi, pi] (circular mean)
  2: acceleration  - Frame-to-frame speed change a_t = speed_t - speed_{t-1}
  3: density       - Normalized pedestrian density rho = N / A from density map
  4: divergence    - Spatial divergence div(v) = dv_x/dx + dv_y/dy averaged over region
  5: entropy       - Shannon entropy H (bits) over B-bin motion direction histogram
  6: delta_a       - Temporal difference of acceleration: a_t - a_{t-1}
  7: delta_rho     - Temporal difference of density: rho_t - rho_{t-1}
  8: delta_H       - Temporal difference of motion entropy: H_t - H_{t-1}
  9: delta_P       - Temporal difference of kinetic crowd-pressure proxy P_t = rho_t * Var(v_t)
 10: R_app         - Mean neighbor approach rate -dD_ab/dt across 4-connected neighbor regions
 11: V_rel         - Mean relative velocity magnitude ||V_a - V_b||_2 across 4-connected neighbors
"""
from __future__ import annotations

import numpy as np

from src.regions import (
    cluster_position_velocity_regions,
    get_grid_centroids,
    get_grid_neighbors,
    get_grid_slices,
)

FEATURE_NAMES: tuple[str, ...] = (
    "speed",
    "direction",
    "acceleration",
    "density",
    "divergence",
    "entropy",
    "delta_a",
    "delta_rho",
    "delta_H",
    "delta_P",
    "R_app",
    "V_rel",
)

NUM_REGION_FEATURES: int = len(FEATURE_NAMES)


def compute_mean_speed_and_direction(flow_patch: np.ndarray, eps: float = 1e-6) -> tuple[float, float, np.ndarray]:
    """Compute mean speed, circular-mean dominant direction in [-pi, pi], and mean velocity vector [vx, vy]."""
    vx = flow_patch[..., 0].astype(np.float64)
    vy = flow_patch[..., 1].astype(np.float64)
    mag = np.sqrt(vx * vx + vy * vy)
    mean_speed = float(np.mean(mag))
    mean_vx = float(np.mean(vx))
    mean_vy = float(np.mean(vy))
    if abs(mean_vx) < eps and abs(mean_vy) < eps:
        direction = 0.0
    else:
        direction = float(np.arctan2(mean_vy, mean_vx))
    return mean_speed, direction, np.array([mean_vx, mean_vy], dtype=np.float64)


def compute_flow_divergence(flow_dxdy: np.ndarray) -> np.ndarray:
    """Compute pixel-wise 2D divergence dv_x/dx + dv_y/dy for an (H, W, 2) flow field."""
    vx = flow_dxdy[..., 0].astype(np.float64)
    vy = flow_dxdy[..., 1].astype(np.float64)
    # np.gradient along axis=1 is d/dx, along axis=0 is d/dy
    dvx_dx = np.gradient(vx, axis=1)
    dvy_dy = np.gradient(vy, axis=0)
    return (dvx_dx + dvy_dy).astype(np.float32)


def compute_direction_entropy(
    flow_patch: np.ndarray,
    num_bins: int = 8,
    min_speed: float = 1e-3,
    eps: float = 1e-12,
) -> float:
    """Compute Shannon entropy H (in bits) of motion directions in [-pi, pi] over a region."""
    vx = flow_patch[..., 0].reshape(-1).astype(np.float64)
    vy = flow_patch[..., 1].reshape(-1).astype(np.float64)
    mag = np.hypot(vx, vy)
    active = mag >= min_speed
    if not np.any(active):
        return 0.0
    angles = np.arctan2(vy[active], vx[active])
    hist, _ = np.histogram(angles, bins=num_bins, range=(-np.pi, np.pi))
    total = float(np.sum(hist))
    if total <= 0.0:
        return 0.0
    probs = hist.astype(np.float64) / total
    nonzero = probs > 0.0
    entropy = -float(np.sum(probs[nonzero] * np.log2(probs[nonzero] + eps)))
    return entropy


def compute_region_density(density_patch: np.ndarray) -> float:
    """Compute region density rho = N / A where N is integrated count and A is pixel area."""
    area = float(max(density_patch.size, 1))
    total_count = float(np.sum(density_patch))
    return total_count / area


def compute_crowd_pressure_proxy(density_rho: float, flow_patch: np.ndarray) -> float:
    """Compute kinetic-theory-inspired crowd-pressure proxy P = rho * (Var(vx) + Var(vy)).

    Explicitly documented as a kinematic/kinetic proxy for local velocity dispersion
    under compression, not a direct measurement of physical contact pressure (N/m^2).
    """
    vx = flow_patch[..., 0].astype(np.float64)
    vy = flow_patch[..., 1].astype(np.float64)
    vel_var = float(np.var(vx) + np.var(vy))
    return float(density_rho * vel_var)


def compute_neighbor_interactions(
    mean_vel_grid: np.ndarray,
    prev_centroids: np.ndarray,
    curr_centroids: np.ndarray,
    neighbors: dict[tuple[int, int], list[tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute R_app = -dD_ab/dt and V_rel = ||V_a - V_b||_2 averaged over 4-connected neighbors.

    Args:
        mean_vel_grid: Shape (G, G, 2) with (vx, vy) per region at time t.
        prev_centroids: Shape (G, G, 2) with (x, y) dynamic centroids at time t-1.
        curr_centroids: Shape (G, G, 2) with (x, y) dynamic centroids at time t.
        neighbors: Mapping (r, c) -> list of neighbor (nr, nc).

    Returns:
        r_app_grid: Shape (G, G) mean approach rate (positive when regions approach each other).
        v_rel_grid: Shape (G, G) mean relative velocity magnitude.
    """
    g = mean_vel_grid.shape[0]
    r_app_grid = np.zeros((g, g), dtype=np.float32)
    v_rel_grid = np.zeros((g, g), dtype=np.float32)

    for r in range(g):
        for c in range(g):
            nbrs = neighbors[(r, c)]
            if not nbrs:
                continue
            va = mean_vel_grid[r, c]
            ca_prev = prev_centroids[r, c]
            ca_curr = curr_centroids[r, c]
            r_apps: list[float] = []
            v_rels: list[float] = []
            for nr, nc in nbrs:
                vb = mean_vel_grid[nr, nc]
                cb_prev = prev_centroids[nr, nc]
                cb_curr = curr_centroids[nr, nc]

                v_rel = float(np.linalg.norm(va - vb))
                d_prev = float(np.linalg.norm(ca_prev - cb_prev))
                d_curr = float(np.linalg.norm(ca_curr - cb_curr))
                # R_app = -dD_ab/dt = D_ab(t-1) - D_ab(t)
                r_app = d_prev - d_curr
                v_rels.append(v_rel)
                r_apps.append(r_app)
            r_app_grid[r, c] = float(np.mean(r_apps))
            v_rel_grid[r, c] = float(np.mean(v_rels))
    return r_app_grid, v_rel_grid


def extract_clip_region_features(
    raw_flows: np.ndarray,
    density_maps: np.ndarray,
    grid_size: int = 7,
    region_mode: str = "grid",
    num_entropy_bins: int = 8,
) -> np.ndarray:
    """Extract the 12 per-region spatio-temporal scalar features across a T-frame clip.

    Args:
        raw_flows: Array of shape (T, H, W, 2) with (dx, dy) optical flow.
        density_maps: Array of shape (T, H, W) or (T, H, W, 1) with non-negative density estimates.
        grid_size: Spatial grid resolution G.
        region_mode: 'grid' (regular GxG cells) or 'cluster' (position+velocity clustering ablation).
        num_entropy_bins: Number of bins in [-pi, pi] for motion direction entropy.

    Returns:
        features: Float32 array of shape (T, G, G, 12) matching FEATURE_NAMES order.
    """
    if density_maps.ndim == 4:
        density_maps = density_maps[..., 0]
    t_len, h, w, _ = raw_flows.shape
    g = grid_size

    slices = get_grid_slices(h, w, g)
    neighbors = get_grid_neighbors(g)
    base_centroids_yx = get_grid_centroids(h, w, g)
    # Convert (y, x) in [0, 1] to pixel (x, y) coordinates
    base_centroids_xy = np.stack(
        [base_centroids_yx[..., 1] * w, base_centroids_yx[..., 0] * h],
        axis=-1,
    ).astype(np.float64)

    speed_seq = np.zeros((t_len, g, g), dtype=np.float32)
    dir_seq = np.zeros((t_len, g, g), dtype=np.float32)
    rho_seq = np.zeros((t_len, g, g), dtype=np.float32)
    div_seq = np.zeros((t_len, g, g), dtype=np.float32)
    ent_seq = np.zeros((t_len, g, g), dtype=np.float32)
    press_seq = np.zeros((t_len, g, g), dtype=np.float32)
    vel_seq = np.zeros((t_len, g, g, 2), dtype=np.float64)
    centroid_seq = np.zeros((t_len, g, g, 2), dtype=np.float64)

    for t in range(t_len):
        flow_t = raw_flows[t]
        dens_t = density_maps[t]
        div_full = compute_flow_divergence(flow_t)

        if region_mode == "cluster":
            label_map = cluster_position_velocity_regions(flow_t, grid_size=g)
        else:
            label_map = None

        for r in range(g):
            for c in range(g):
                if label_map is not None:
                    cid = r * g + c
                    mask = label_map == cid
                    if not np.any(mask):
                        ys, xs = slices[r][c]
                        f_patch = flow_t[ys, xs]
                        d_patch = dens_t[ys, xs]
                        div_patch = div_full[ys, xs]
                    else:
                        f_patch = flow_t[mask]
                        d_patch = dens_t[mask]
                        div_patch = div_full[mask]
                else:
                    ys, xs = slices[r][c]
                    f_patch = flow_t[ys, xs]
                    d_patch = dens_t[ys, xs]
                    div_patch = div_full[ys, xs]

                spd, direction, mean_vel = compute_mean_speed_and_direction(f_patch)
                rho = compute_region_density(d_patch)
                div_val = float(np.mean(div_patch))
                ent_val = compute_direction_entropy(f_patch, num_bins=num_entropy_bins)
                press_val = compute_crowd_pressure_proxy(rho, f_patch)

                speed_seq[t, r, c] = spd
                dir_seq[t, r, c] = direction
                rho_seq[t, r, c] = rho
                div_seq[t, r, c] = div_val
                ent_seq[t, r, c] = ent_val
                press_seq[t, r, c] = press_val
                vel_seq[t, r, c] = mean_vel
                # Dynamic region position P_a(t) displaced by instantaneous velocity
                centroid_seq[t, r, c] = base_centroids_xy[r, c] + mean_vel

    # Acceleration a_t = speed_t - speed_{t-1}
    acc_seq = np.zeros_like(speed_seq)
    acc_seq[1:] = speed_seq[1:] - speed_seq[:-1]

    # Temporal differences: delta_a, delta_rho, delta_H, delta_P
    delta_a = np.zeros_like(acc_seq)
    delta_a[1:] = acc_seq[1:] - acc_seq[:-1]

    delta_rho = np.zeros_like(rho_seq)
    delta_rho[1:] = rho_seq[1:] - rho_seq[:-1]

    delta_h = np.zeros_like(ent_seq)
    delta_h[1:] = ent_seq[1:] - ent_seq[:-1]

    delta_p = np.zeros_like(press_seq)
    delta_p[1:] = press_seq[1:] - press_seq[:-1]

    # Neighbor interactions R_app and V_rel
    r_app_seq = np.zeros_like(speed_seq)
    v_rel_seq = np.zeros_like(speed_seq)
    for t in range(t_len):
        prev_c = centroid_seq[t - 1] if t > 0 else base_centroids_xy
        curr_c = centroid_seq[t]
        r_app_t, v_rel_t = compute_neighbor_interactions(vel_seq[t], prev_c, curr_c, neighbors)
        r_app_seq[t] = r_app_t
        v_rel_seq[t] = v_rel_t

    features = np.stack(
        [
            speed_seq,
            dir_seq,
            acc_seq,
            rho_seq,
            div_seq,
            ent_seq,
            delta_a,
            delta_rho,
            delta_h,
            delta_p,
            r_app_seq,
            v_rel_seq,
        ],
        axis=-1,
    ).astype(np.float32)
    return features


def to_global_baseline_features(region_features: np.ndarray) -> np.ndarray:
    """Convert per-region spatio-temporal features (..., G, G, 12) to global instantaneous baseline.

    Replaces spatial grid variation with scene-wide spatial averages for instantaneous features
    [speed, direction, acceleration, density, divergence, entropy] and zeros out all
    temporal difference and inter-region interaction features [delta_a, delta_rho, delta_H,
    delta_P, R_app, V_rel].
    """
    global_feats = np.zeros_like(region_features, dtype=np.float32)
    # Average over the (G, G) spatial axes (-3, -2) for instantaneous indices 0..5
    inst_mean = np.mean(region_features[..., :6], axis=(-3, -2), keepdims=True)
    global_feats[..., :6] = np.broadcast_to(inst_mean, region_features[..., :6].shape)
    return global_feats


def mask_ablation_features(region_features: np.ndarray, drop_names: list[str]) -> np.ndarray:
    """Zero out specified feature channels by name for feature ablation experiments."""
    out = region_features.copy()
    for name in drop_names:
        if name not in FEATURE_NAMES:
            raise ValueError(f"Unknown feature name '{name}'. Valid: {FEATURE_NAMES}")
        idx = FEATURE_NAMES.index(name)
        out[..., idx] = 0.0
    return out

