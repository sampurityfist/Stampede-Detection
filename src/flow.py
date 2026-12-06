"""Optical flow extraction and flow-aware spatial augmentations.

Uses OpenCV Gunnar Farneback dense optical flow (no pretrained weights).
Provides flow representation in (magnitude, sin(theta), cos(theta)) or (dx, dy),
and horizontal flip augmentation with exact flow vector direction correction.
"""
from __future__ import annotations

import cv2
import numpy as np


def _to_grayscale(frame: np.ndarray) -> np.ndarray:
    """Return a single-channel 2D grayscale array from a 2D or 3-channel BGR frame."""
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def compute_farneback_flow(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
) -> np.ndarray:
    """Compute dense 2-channel optical flow (dx, dy) between two grayscale frames.

    Args:
        prev_gray: Previous grayscale frame of shape (H, W), uint8 or float32.
        next_gray: Next grayscale frame of shape (H, W), uint8 or float32.

    Returns:
        flow: Float32 array of shape (H, W, 2) containing (dx, dy) in pixels/frame.
    """
    prev_gray = _to_grayscale(prev_gray)
    next_gray = _to_grayscale(next_gray)

    prev_u8 = prev_gray.astype(np.uint8) if prev_gray.dtype != np.uint8 else prev_gray
    next_u8 = next_gray.astype(np.uint8) if next_gray.dtype != np.uint8 else next_gray

    flow = cv2.calcOpticalFlowFarneback(
        prev_u8,
        next_u8,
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


def flow_to_mag_sincos(flow: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert (dx, dy) flow of shape (..., 2) to (mag, sin_theta, cos_theta) of shape (..., 3)."""
    dx = flow[..., 0]
    dy = flow[..., 1]
    magnitude = np.sqrt(dx * dx + dy * dy)
    safe_denom = np.maximum(magnitude, eps)
    sin_theta = np.where(magnitude > eps, dy / safe_denom, 0.0)
    cos_theta = np.where(magnitude > eps, dx / safe_denom, 0.0)
    return np.stack([magnitude, sin_theta, cos_theta], axis=-1).astype(np.float32)


def compute_clip_flow_sequence(
    frames: np.ndarray,
    mode: str = "mag_sincos",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dense optical flow for a sequence of T frames.

    Args:
        frames: Array of shape (T, H, W) or (T, H, W, C).
        mode: 'mag_sincos' (returns 3 channels) or 'dxdy' (returns 2 channels).

    Returns:
        raw_flows: (T, H, W, 2) array of (dx, dy). Frame 0 duplicates Frame 1's flow
            or uses first transition so every frame index in the clip has valid motion.
        encoded_flows: (T, H, W, 3) if mode=='mag_sincos' else (T, H, W, 2).
    """
    num_frames = frames.shape[0]
    if num_frames < 2:
        raise ValueError(f"Need at least 2 frames to compute optical flow, got {num_frames}")

    height, width = frames.shape[1], frames.shape[2]
    raw_flows = np.zeros((num_frames, height, width, 2), dtype=np.float32)
    for frame_idx in range(1, num_frames):
        raw_flows[frame_idx] = compute_farneback_flow(frames[frame_idx - 1], frames[frame_idx])
    # Duplicate frame 1 flow onto frame 0 so downstream T-frame models have valid motion at t=0.
    raw_flows[0] = raw_flows[1].copy()

    if mode == "mag_sincos":
        encoded = flow_to_mag_sincos(raw_flows)
    elif mode == "dxdy":
        encoded = raw_flows.copy()
    else:
        raise ValueError(f"Unknown flow encoding mode: {mode}")
    return raw_flows, encoded


def flip_flow_horizontal(flow_dxdy: np.ndarray) -> np.ndarray:
    """Horizontally flip a (..., H, W, 2) flow array and negate horizontal velocity dx."""
    flipped = np.flip(flow_dxdy, axis=-2).copy()
    flipped[..., 0] = -flipped[..., 0]
    return flipped

