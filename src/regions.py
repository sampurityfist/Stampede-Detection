import numpy as np


def get_grid_slices(height, width, grid_size=7):
    y_edges = np.linspace(0, height, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_size + 1, dtype=int)
    grid = []
    for row in range(grid_size):
        row_slices = []
        for col in range(grid_size):
            r_slice = slice(int(y_edges[row]), int(y_edges[row + 1]))
            c_slice = slice(int(x_edges[col]), int(x_edges[col + 1]))
            row_slices.append((r_slice, c_slice))
        grid.append(row_slices)
    return grid


def get_grid_centroids(height, width, grid_size=7):
    slices = get_grid_slices(height, width, grid_size)
    centroids = np.zeros((grid_size, grid_size, 2), dtype=np.float32)
    for row in range(grid_size):
        for col in range(grid_size):
            r_slice, c_slice = slices[row][col]
            cy = 0.5 * (r_slice.start + r_slice.stop) / max(height, 1)
            cx = 0.5 * (c_slice.start + c_slice.stop) / max(width, 1)
            centroids[row, col] = [cy, cx]
    return centroids


def get_grid_neighbors(grid_size=7):
    # 4-connected neighbors (up, down, left, right)
    neighbors = {}
    for row in range(grid_size):
        for col in range(grid_size):
            cell_neighbors = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = row + dr, col + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    cell_neighbors.append((nr, nc))
            neighbors[(row, col)] = cell_neighbors
    return neighbors
