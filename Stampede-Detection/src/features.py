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
    speed_map = np.sqrt(vx * vx + vy * vy)
    mean_speed = float(np.mean(speed_map))
    mean_vx = float(np.mean(vx))
    mean_vy = float(np.mean(vy))
    direction = 0.0 if (abs(mean_vx) < eps and abs(mean_vy) < eps) else float(np.arctan2(mean_vy, mean_vx))
    return mean_speed, direction, np.array([mean_vx, mean_vy], dtype=np.float64)


def compute_flow_divergence(flow_dxdy: np.ndarray) -> np.ndarray:
    """Compute pixel-wise 2D divergence dv_x/dx + dv_y/dy for an (H, W, 2) flow field."""
    vx = flow_dxdy[..., 0].astype(np.float64)
    vy = flow_dxdy[..., 1].astype(np.float64)
    # In image coordinates (H, W), axis=1 is x and axis=0 is y.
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
    speeds = np.hypot(vx, vy)
    moving_mask = speeds >= min_speed
    if not np.any(moving_mask):
        return 0.0

    angles = np.arctan2(vy[moving_mask], vx[moving_mask])
    angle_hist, _ = np.histogram(angles, bins=num_bins, range=(-np.pi, np.pi))
    total_samples = float(np.sum(angle_hist))
    if total_samples <= 0.0:
        return 0.0

    probs = angle_hist.astype(np.float64) / total_samples
    nonzero_mask = probs > 0.0
    return -float(np.sum(probs[nonzero_mask] * np.log2(probs[nonzero_mask] + eps)))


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
    velocity_variance = float(np.var(vx) + np.var(vy))
    return float(density_rho * velocity_variance)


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
    grid_size = mean_vel_grid.shape[0]
    r_app_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    v_rel_grid = np.zeros((grid_size, grid_size), dtype=np.float32)

    for row_idx in range(grid_size):
        for col_idx in range(grid_size):
            cell_neighbors = neighbors[(row_idx, col_idx)]
            if not cell_neighbors:
                continue

            vel_a = mean_vel_grid[row_idx, col_idx]
            prev_pos_a = prev_centroids[row_idx, col_idx]
            curr_pos_a = curr_centroids[row_idx, col_idx]

            approach_rates: list[float] = []
            relative_speeds: list[float] = []
            for neighbor_row, neighbor_col in cell_neighbors:
                vel_b = mean_vel_grid[neighbor_row, neighbor_col]
                prev_pos_b = prev_centroids[neighbor_row, neighbor_col]
                curr_pos_b = curr_centroids[neighbor_row, neighbor_col]

                rel_speed = float(np.linalg.norm(vel_a - vel_b))
                prev_dist = float(np.linalg.norm(prev_pos_a - prev_pos_b))
                curr_dist = float(np.linalg.norm(curr_pos_a - curr_pos_b))
                # Positive approach rate means neighboring crowd regions moved closer together.
                approach_rates.append(prev_dist - curr_dist)
                relative_speeds.append(rel_speed)

            r_app_grid[row_idx, col_idx] = float(np.mean(approach_rates))
            v_rel_grid[row_idx, col_idx] = float(np.mean(relative_speeds))
    return r_app_grid, v_rel_grid


def _extract_region_patches(
    flow_frame: np.ndarray,
    density_frame: np.ndarray,
    divergence_frame: np.ndarray,
    label_map: np.ndarray | None,
    grid_slices: list[list[tuple[slice, slice]]],
    row_idx: int,
    col_idx: int,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select pixels for region (row_idx, col_idx), falling back to the regular grid cell if a cluster is empty."""
    if label_map is not None:
        cluster_mask = label_map == (row_idx * grid_size + col_idx)
        if np.any(cluster_mask):
            return flow_frame[cluster_mask], density_frame[cluster_mask], divergence_frame[cluster_mask]

    row_slice, col_slice = grid_slices[row_idx][col_idx]
    return (
        flow_frame[row_slice, col_slice],
        density_frame[row_slice, col_slice],
        divergence_frame[row_slice, col_slice],
    )


def _compute_temporal_differences(series: np.ndarray) -> np.ndarray:
    """Compute first-order backward difference along time axis 0, with zero at t=0."""
    diff = np.zeros_like(series)
    diff[1:] = series[1:] - series[:-1]
    return diff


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
    num_frames, height, width, _ = raw_flows.shape

    grid_slices = get_grid_slices(height, width, grid_size)
    neighbors = get_grid_neighbors(grid_size)
    base_centroids_yx = get_grid_centroids(height, width, grid_size)
    # Convert normalized (y, x) centroids into pixel (x, y) coordinates.
    base_centroids_xy = np.stack(
        [base_centroids_yx[..., 1] * width, base_centroids_yx[..., 0] * height],
        axis=-1,
    ).astype(np.float64)

    speed_seq = np.zeros((num_frames, grid_size, grid_size), dtype=np.float32)
    direction_seq = np.zeros((num_frames, grid_size, grid_size), dtype=np.float32)
    density_seq = np.zeros((num_frames, grid_size, grid_size), dtype=np.float32)
    divergence_seq = np.zeros((num_frames, grid_size, grid_size), dtype=np.float32)
    entropy_seq = np.zeros((num_frames, grid_size, grid_size), dtype=np.float32)
    pressure_seq = np.zeros((num_frames, grid_size, grid_size), dtype=np.float32)
    mean_vel_seq = np.zeros((num_frames, grid_size, grid_size, 2), dtype=np.float64)
    centroid_seq = np.zeros((num_frames, grid_size, grid_size, 2), dtype=np.float64)

    for frame_idx in range(num_frames):
        flow_frame = raw_flows[frame_idx]
        density_frame = density_maps[frame_idx]
        divergence_frame = compute_flow_divergence(flow_frame)
        label_map = (
            cluster_position_velocity_regions(flow_frame, grid_size=grid_size)
            if region_mode == "cluster"
            else None
        )

        for row_idx in range(grid_size):
            for col_idx in range(grid_size):
                flow_patch, density_patch, div_patch = _extract_region_patches(
                    flow_frame,
                    density_frame,
                    divergence_frame,
                    label_map,
                    grid_slices,
                    row_idx,
                    col_idx,
                    grid_size,
                )
                speed, direction, mean_vel = compute_mean_speed_and_direction(flow_patch)
                density = compute_region_density(density_patch)

                speed_seq[frame_idx, row_idx, col_idx] = speed
                direction_seq[frame_idx, row_idx, col_idx] = direction
                density_seq[frame_idx, row_idx, col_idx] = density
                divergence_seq[frame_idx, row_idx, col_idx] = float(np.mean(div_patch))
                entropy_seq[frame_idx, row_idx, col_idx] = compute_direction_entropy(
                    flow_patch, num_bins=num_entropy_bins
                )
                pressure_seq[frame_idx, row_idx, col_idx] = compute_crowd_pressure_proxy(density, flow_patch)
                mean_vel_seq[frame_idx, row_idx, col_idx] = mean_vel
                # Advect each region's reference position by its instantaneous mean velocity.
                centroid_seq[frame_idx, row_idx, col_idx] = base_centroids_xy[row_idx, col_idx] + mean_vel

    acceleration_seq = _compute_temporal_differences(speed_seq)
    delta_acceleration = _compute_temporal_differences(acceleration_seq)
    delta_density = _compute_temporal_differences(density_seq)
    delta_entropy = _compute_temporal_differences(entropy_seq)
    delta_pressure = _compute_temporal_differences(pressure_seq)

    r_app_seq = np.zeros_like(speed_seq)
    v_rel_seq = np.zeros_like(speed_seq)
    for frame_idx in range(num_frames):
        prev_centroids = centroid_seq[frame_idx - 1] if frame_idx > 0 else base_centroids_xy
        curr_centroids = centroid_seq[frame_idx]
        r_app_frame, v_rel_frame = compute_neighbor_interactions(
            mean_vel_seq[frame_idx], prev_centroids, curr_centroids, neighbors
        )
        r_app_seq[frame_idx] = r_app_frame
        v_rel_seq[frame_idx] = v_rel_frame

    return np.stack(
        [
            speed_seq,
            direction_seq,
            acceleration_seq,
            density_seq,
            divergence_seq,
            entropy_seq,
            delta_acceleration,
            delta_density,
            delta_entropy,
            delta_pressure,
            r_app_seq,
            v_rel_seq,
        ],
        axis=-1,
    ).astype(np.float32)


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

