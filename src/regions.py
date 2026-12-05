"""Spatial region partitioning: regular GxG grid and position+velocity clustering ablation."""
from __future__ import annotations

import numpy as np


def get_grid_slices(height: int, width: int, grid_size: int = 7) -> list[list[tuple[slice, slice]]]:
    """Return a GxG nested list of (row_slice, col_slice) covering an (H, W) frame."""
    y_edges = np.linspace(0, height, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_size + 1, dtype=int)
    grid: list[list[tuple[slice, slice]]] = []
    for row_idx in range(grid_size):
        row_slices: list[tuple[slice, slice]] = []
        for col_idx in range(grid_size):
            row_slices.append(
                (
                    slice(int(y_edges[row_idx]), int(y_edges[row_idx + 1])),
                    slice(int(x_edges[col_idx]), int(x_edges[col_idx + 1])),
                )
            )
        grid.append(row_slices)
    return grid


def get_grid_centroids(height: int, width: int, grid_size: int = 7) -> np.ndarray:
    """Return normalized (y, x) centroids in [0, 1]^2 for each GxG grid cell, shape (G, G, 2)."""
    slices = get_grid_slices(height, width, grid_size)
    centroids = np.zeros((grid_size, grid_size, 2), dtype=np.float32)
    for row_idx in range(grid_size):
        for col_idx in range(grid_size):
            row_slice, col_slice = slices[row_idx][col_idx]
            center_y = 0.5 * (row_slice.start + row_slice.stop) / max(height, 1)
            center_x = 0.5 * (col_slice.start + col_slice.stop) / max(width, 1)
            centroids[row_idx, col_idx] = [center_y, center_x]
    return centroids


def get_grid_neighbors(grid_size: int = 7) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Return 4-connected spatial neighbors for each (row_idx, col_idx) cell in a GxG grid."""
    neighbors: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for row_idx in range(grid_size):
        for col_idx in range(grid_size):
            cell_neighbors: list[tuple[int, int]] = []
            for d_row, d_col in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor_row, neighbor_col = row_idx + d_row, col_idx + d_col
                if 0 <= neighbor_row < grid_size and 0 <= neighbor_col < grid_size:
                    cell_neighbors.append((neighbor_row, neighbor_col))
            neighbors[(row_idx, col_idx)] = cell_neighbors
    return neighbors


def _order_clusters_by_spatial_centroid(
    centers: np.ndarray,
    raw_labels: np.ndarray,
    grid_size: int,
) -> np.ndarray:
    """Remap cluster IDs row-major by (y, x) spatial center to preserve 2D grid locality."""
    num_clusters = grid_size * grid_size
    y_order = np.argsort(centers[:, 0])
    ordered_ids = np.zeros(num_clusters, dtype=np.int32)
    for row_idx in range(grid_size):
        row_clusters = y_order[row_idx * grid_size : (row_idx + 1) * grid_size]
        col_order = row_clusters[np.argsort(centers[row_clusters, 1])]
        for col_idx, old_id in enumerate(col_order):
            ordered_ids[old_id] = row_idx * grid_size + col_idx
    return ordered_ids[raw_labels]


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
        seed: Retained in signature for API compatibility (clustering uses deterministic grid init).
        stride: Subsampling stride for fitting K-means quickly.

    Returns:
        label_map: Integer array of shape (H, W) with cluster labels in [0, G*G - 1].
    """
    _ = seed  # Deterministic spatial-grid initialization makes clustering reproducible without RNG.
    height, width, _ = flow_dxdy.shape
    num_clusters = grid_size * grid_size

    y_coords, x_coords = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    vx = flow_dxdy[..., 0]
    vy = flow_dxdy[..., 1]
    velocity_scale = float(np.percentile(np.hypot(vx, vy), 95)) + 1e-4
    vx_norm = np.clip(vx / velocity_scale, -2.0, 2.0) * vel_weight
    vy_norm = np.clip(vy / velocity_scale, -2.0, 2.0) * vel_weight

    pixel_features = np.stack([y_coords, x_coords, vy_norm, vx_norm], axis=-1)
    sampled_features = pixel_features[::stride, ::stride].reshape(-1, 4)

    centers = np.zeros((num_clusters, 4), dtype=np.float32)
    centers[:, :2] = get_grid_centroids(height, width, grid_size).reshape(num_clusters, 2)

    for _ in range(10):
        sq_dists = np.sum((sampled_features[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assignments = np.argmin(sq_dists, axis=1)
        for cluster_idx in range(num_clusters):
            member_mask = assignments == cluster_idx
            if np.any(member_mask):
                centers[cluster_idx] = np.mean(sampled_features[member_mask], axis=0)

    all_pixel_features = pixel_features.reshape(-1, 4)
    full_sq_dists = np.sum((all_pixel_features[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    raw_labels = np.argmin(full_sq_dists, axis=1).reshape(height, width)

    return _order_clusters_by_spatial_centroid(centers, raw_labels, grid_size)
