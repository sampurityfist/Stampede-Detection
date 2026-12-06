"""Spatial region partitioning on a regular GxG grid."""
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
