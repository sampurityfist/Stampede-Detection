import cv2
import numpy as np


def _to_grayscale(frame):
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def compute_farneback_flow(
    prev_gray,
    next_gray,
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
):
    prev_gray = _to_grayscale(prev_gray)
    next_gray = _to_grayscale(next_gray)

    if prev_gray.dtype != np.uint8:
        prev_gray = prev_gray.astype(np.uint8)
    if next_gray.dtype != np.uint8:
        next_gray = next_gray.astype(np.uint8)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        next_gray,
        None,
        pyr_scale,
        levels,
        winsize,
        iterations,
        poly_n,
        poly_sigma,
        0,
    )
    return flow.astype(np.float32)


def flow_to_mag_sincos(flow, eps=1e-6):
    dx = flow[..., 0]
    dy = flow[..., 1]
    magnitude = np.sqrt(dx * dx + dy * dy)
    safe_denom = np.maximum(magnitude, eps)
    sin_theta = np.where(magnitude > eps, dy / safe_denom, 0.0)
    cos_theta = np.where(magnitude > eps, dx / safe_denom, 0.0)
    return np.stack([magnitude, sin_theta, cos_theta], axis=-1).astype(np.float32)


def compute_clip_flow_sequence(frames, mode="mag_sincos"):
    num_frames = frames.shape[0]
    if num_frames < 2:
        raise ValueError(f"Need at least 2 frames to compute optical flow, got {num_frames}")

    height, width = frames.shape[1], frames.shape[2]
    raw_flows = np.zeros((num_frames, height, width, 2), dtype=np.float32)
    for i in range(1, num_frames):
        raw_flows[i] = compute_farneback_flow(frames[i - 1], frames[i])

    # copy frame 1 flow to frame 0 so frame 0 isn't all zeros
    raw_flows[0] = raw_flows[1].copy()

    if mode == "mag_sincos":
        encoded = flow_to_mag_sincos(raw_flows)
    elif mode == "dxdy":
        encoded = raw_flows.copy()
    else:
        raise ValueError(f"Unknown flow encoding mode: {mode}")
    return raw_flows, encoded


def flip_flow_horizontal(flow_dxdy):
    flipped = np.flip(flow_dxdy, axis=-2).copy()
    flipped[..., 0] = -flipped[..., 0]
    return flipped
