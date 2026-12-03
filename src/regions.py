"""Spatial region partitioning: regular GxG grid and position+velocity clustering ablation."""
from __future__ import annotations

import numpy as np


def get_grid_slices(height: int, width: int, grid_size: int = 7) -> list[list[tuple[slice, slice]]]:
    """Return a GxG nested list of (row_slice, col_slice) covering an (H, W) frame."""
    y_edges = np.linspace(0, height, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_size + 1, dtype=int)
    grid: list[list[tuple[slice, slice]]] = []
    for r in range(grid_size):
        row: list[tuple[slice, slice]] = []
        for c in range(grid_size):
            row.append((slice(int(y_edges[r]), int(y_edges[r + 1])), slice(int(x_edges[c]), int(x_edges[c + 1]))))
        grid.append(row)
    return grid


def get_grid_centroids(height: int, width: int, grid_size: int = 7) -> np.ndarray:
    """Return normalized (y, x) centroids in [0, 1]^2 for each GxG grid cell, shape (G, G, 2)."""
    slices = get_grid_slices(height, width, grid_size)
    centroids = np.zeros((grid_size, grid_size, 2), dtype=np.float32)
    for r in range(grid_size):
        for c in range(grid_size):
            ys, xs = slices[r][c]
            cy = 0.5 * (ys.start + ys.stop) / max(height, 1)
            cx = 0.5 * (xs.start + xs.stop) / max(width, 1)
            centroids[r, c] = [cy, cx]
    return centroids


def get_grid_neighbors(grid_size: int = 7) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Return 4-connected spatial neighbors for each (r, c) cell in a GxG grid."""
    neighbors: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r in range(grid_size):
        for c in range(grid_size):
            nbrs: list[tuple[int, int]] = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    nbrs.append((nr, nc))
            neighbors[(r, c)] = nbrs
    return neighbors


def cluster_position_velocity_regions(
    flow_dxdy: np.ndarray,
    grid_size: int = 7,
    vel_weight: float = 0.5,
    seed: int = 42,
    stride: int = 4,
) -> np.ndarray:
    """Cluster pixels into G*G regions based on normalized position and optical flow velocity.

    Used as the region-definition ablation (clustering on position+velocity vs regular GxG grid).
    Clusters are ordered lexicographically by their spatial centroid (y, x) so they map
    consistently onto a (G, G) region topology.

    Args:
        flow_dxdy: Optical flow of shape (H, W, 2).
        grid_size: Grid dimension G (total clusters = G * G).
        vel_weight: Relative weight of normalized velocity components in clustering.
        seed: Random seed for deterministic clustering.
        stride: Subsampling stride for fitting K-means quickly.

    Returns:
        label_map: Integer array of shape (H, W) with cluster labels in [0, G*G - 1].
    """
    h, w, _ = flow_dxdy.shape
    n_clusters = grid_size * grid_size

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    vx = flow_dxdy[..., 0]
    vy = flow_dxdy[..., 1]
    v_scale = float(np.percentile(np.hypot(vx, vy), 95)) + 1e-4
    vx_norm = np.clip(vx / v_scale, -2.0, 2.0) * vel_weight
    vy_norm = np.clip(vy / v_scale, -2.0, 2.0) * vel_weight

    feats = np.stack([yy, xx, vy_norm, vx_norm], axis=-1)
    sub_feats = feats[::stride, ::stride].reshape(-1, 4)

    # Initialize K-means cluster centroids on a regular spatial grid
    grid_yx = get_grid_centroids(h, w, grid_size).reshape(n_clusters, 2)
    centers = np.zeros((n_clusters, 4), dtype=np.float32)
    centers[:, :2] = grid_yx

    for _ in range(10):
        # Compute squared Euclidean distance from sub_feats (M, 4) to centers (K, 4)
        diffs = sub_feats[:, None, :] - centers[None, :, :]
        dists = np.sum(diffs * diffs, axis=-1)
        assign = np.argmin(dists, axis=1)
        for k in range(n_clusters):
            mask = assign == k
            if np.any(mask):
                centers[k] = np.mean(sub_feats[mask], axis=0)

    full_flat = feats.reshape(-1, 4)
    full_diffs = full_flat[:, None, :] - centers[None, :, :]
    raw_labels = np.argmin(np.sum(full_diffs * full_diffs, axis=-1), axis=1).reshape(h, w)

    # Order clusters by spatial (y, x) center so reshape to (G, G) preserves 2D locality
    y_order = np.argsort(centers[:, 0])
    ordered_ids = np.zeros(n_clusters, dtype=np.int32)
    for row_idx in range(grid_size):
        row_clusters = y_order[row_idx * grid_size : (row_idx + 1) * grid_size]
        col_order = row_clusters[np.argsort(centers[row_clusters, 1])]
        for col_idx, old_id in enumerate(col_order):
            ordered_ids[old_id] = row_idx * grid_size + col_idx

    return ordered_ids[raw_labels]
