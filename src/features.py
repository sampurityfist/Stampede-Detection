import numpy as np

from src.regions import get_grid_centroids, get_grid_neighbors, get_grid_slices

FEATURE_NAMES = (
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

NUM_REGION_FEATURES = len(FEATURE_NAMES)


def compute_mean_speed_and_direction(flow_patch, eps=1e-6):
    vx = flow_patch[..., 0].astype(np.float64)
    vy = flow_patch[..., 1].astype(np.float64)
    speed_map = np.sqrt(vx * vx + vy * vy)
    mean_speed = float(np.mean(speed_map))
    mean_vx = float(np.mean(vx))
    mean_vy = float(np.mean(vy))
    if abs(mean_vx) < eps and abs(mean_vy) < eps:
        direction = 0.0
    else:
        direction = float(np.arctan2(mean_vy, mean_vx))
    return mean_speed, direction, np.array([mean_vx, mean_vy], dtype=np.float64)


def compute_flow_divergence(flow_dxdy):
    vx = flow_dxdy[..., 0].astype(np.float64)
    vy = flow_dxdy[..., 1].astype(np.float64)
    dvx_dx = np.gradient(vx, axis=1)
    dvy_dy = np.gradient(vy, axis=0)
    return (dvx_dx + dvy_dy).astype(np.float32)


def compute_direction_entropy(flow_patch, num_bins=8, min_speed=1e-3, eps=1e-12):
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


def compute_region_density(density_patch):
    area = float(max(density_patch.size, 1))
    total_count = float(np.sum(density_patch))
    return total_count / area


def compute_crowd_pressure_proxy(density_rho, flow_patch):
    vx = flow_patch[..., 0].astype(np.float64)
    vy = flow_patch[..., 1].astype(np.float64)
    velocity_variance = float(np.var(vx) + np.var(vy))
    return float(density_rho * velocity_variance)


def compute_neighbor_interactions(mean_vel_grid, prev_centroids, curr_centroids, neighbors):
    grid_size = mean_vel_grid.shape[0]
    r_app_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    v_rel_grid = np.zeros((grid_size, grid_size), dtype=np.float32)

    for row in range(grid_size):
        for col in range(grid_size):
            cell_neighbors = neighbors[(row, col)]
            if not cell_neighbors:
                continue

            vel_a = mean_vel_grid[row, col]
            prev_pos_a = prev_centroids[row, col]
            curr_pos_a = curr_centroids[row, col]

            approach_rates = []
            relative_speeds = []
            for nr, nc in cell_neighbors:
                vel_b = mean_vel_grid[nr, nc]
                prev_pos_b = prev_centroids[nr, nc]
                curr_pos_b = curr_centroids[nr, nc]

                rel_speed = float(np.linalg.norm(vel_a - vel_b))
                prev_dist = float(np.linalg.norm(prev_pos_a - prev_pos_b))
                curr_dist = float(np.linalg.norm(curr_pos_a - curr_pos_b))
                # positive means neighboring regions moved closer together
                approach_rates.append(prev_dist - curr_dist)
                relative_speeds.append(rel_speed)

            r_app_grid[row, col] = float(np.mean(approach_rates))
            v_rel_grid[row, col] = float(np.mean(relative_speeds))
    return r_app_grid, v_rel_grid


def _extract_region_patches(flow_frame, density_frame, divergence_frame, label_map, grid_slices, row, col, grid_size):
    if label_map is not None:
        cluster_mask = label_map == (row * grid_size + col)
        if np.any(cluster_mask):
            return flow_frame[cluster_mask], density_frame[cluster_mask], divergence_frame[cluster_mask]

    r_slice, c_slice = grid_slices[row][col]
    return (
        flow_frame[r_slice, c_slice],
        density_frame[r_slice, c_slice],
        divergence_frame[r_slice, c_slice],
    )


def _compute_temporal_differences(series):
    diff = np.zeros_like(series)
    diff[1:] = series[1:] - series[:-1]
    return diff


def extract_clip_region_features(raw_flows, density_maps, grid_size=7, region_mode="grid", num_entropy_bins=8):
    if density_maps.ndim == 4:
        density_maps = density_maps[..., 0]
    num_frames, height, width, _ = raw_flows.shape

    grid_slices = get_grid_slices(height, width, grid_size)
    neighbors = get_grid_neighbors(grid_size)
    base_centroids_yx = get_grid_centroids(height, width, grid_size)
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

    for t in range(num_frames):
        flow_frame = raw_flows[t]
        density_frame = density_maps[t]
        divergence_frame = compute_flow_divergence(flow_frame)
        label_map = None

        for row in range(grid_size):
            for col in range(grid_size):
                flow_patch, density_patch, div_patch = _extract_region_patches(
                    flow_frame,
                    density_frame,
                    divergence_frame,
                    label_map,
                    grid_slices,
                    row,
                    col,
                    grid_size,
                )
                speed, direction, mean_vel = compute_mean_speed_and_direction(flow_patch)
                density = compute_region_density(density_patch)

                speed_seq[t, row, col] = speed
                direction_seq[t, row, col] = direction
                density_seq[t, row, col] = density
                divergence_seq[t, row, col] = float(np.mean(div_patch))
                entropy_seq[t, row, col] = compute_direction_entropy(flow_patch, num_bins=num_entropy_bins)
                pressure_seq[t, row, col] = compute_crowd_pressure_proxy(density, flow_patch)
                mean_vel_seq[t, row, col] = mean_vel
                centroid_seq[t, row, col] = base_centroids_xy[row, col] + mean_vel

    acceleration_seq = _compute_temporal_differences(speed_seq)
    delta_acceleration = _compute_temporal_differences(acceleration_seq)
    delta_density = _compute_temporal_differences(density_seq)
    delta_entropy = _compute_temporal_differences(entropy_seq)
    delta_pressure = _compute_temporal_differences(pressure_seq)

    r_app_seq = np.zeros_like(speed_seq)
    v_rel_seq = np.zeros_like(speed_seq)
    for t in range(num_frames):
        prev_centroids = centroid_seq[t - 1] if t > 0 else base_centroids_xy
        curr_centroids = centroid_seq[t]
        r_app_frame, v_rel_frame = compute_neighbor_interactions(
            mean_vel_seq[t], prev_centroids, curr_centroids, neighbors
        )
        r_app_seq[t] = r_app_frame
        v_rel_seq[t] = v_rel_frame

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
