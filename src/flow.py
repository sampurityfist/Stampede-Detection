"""Optical flow extraction and flow-aware spatial augmentations.

Uses OpenCV Gunnar Farneback dense optical flow (no pretrained weights).
Provides flow representation in (magnitude, sin(theta), cos(theta)) or (dx, dy),
and horizontal flip augmentation with exact flow vector direction correction.
"""
from __future__ import annotations

import cv2
import numpy as np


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
    if prev_gray.ndim == 3:
        prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
    if next_gray.ndim == 3:
        next_gray = cv2.cvtColor(next_gray, cv2.COLOR_BGR2GRAY)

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
    mag = np.sqrt(dx * dx + dy * dy)
    denom = np.maximum(mag, eps)
    sin_t = np.where(mag > eps, dy / denom, 0.0)
    cos_t = np.where(mag > eps, dx / denom, 0.0)
    return np.stack([mag, sin_t, cos_t], axis=-1).astype(np.float32)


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
    t_len = frames.shape[0]
    if t_len < 2:
        raise ValueError(f"Need at least 2 frames to compute optical flow, got {t_len}")

    h, w = frames.shape[1], frames.shape[2]
    raw_flows = np.zeros((t_len, h, w, 2), dtype=np.float32)
    for t in range(1, t_len):
        raw_flows[t] = compute_farneback_flow(frames[t - 1], frames[t])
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


def compute_block_matching_flow_scratch(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    block_size: int = 8,
    search_radius: int = 4,
) -> np.ndarray:
    """Non-pretrained all-pairs local correlation block-matching optical flow for ablation comparison.

    Provides an alternative non-pretrained flow estimator (inspired by all-pairs correlation
    lookup in Teed & Deng, ECCV 2020, without any neural weights) to compare against Farneback.
    """
    if prev_gray.ndim == 3:
        prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
    if next_gray.ndim == 3:
        next_gray = cv2.cvtColor(next_gray, cv2.COLOR_BGR2GRAY)
    p = prev_gray.astype(np.float32)
    n = next_gray.astype(np.float32)
    h, w = p.shape
    flow = np.zeros((h, w, 2), dtype=np.float32)
    pad = search_radius
    n_pad = np.pad(n, ((pad, pad), (pad, pad)), mode="edge")

    for y in range(0, h - block_size + 1, block_size):
        for x in range(0, w - block_size + 1, block_size):
            ref = p[y : y + block_size, x : x + block_size]
            best_sad = float("inf")
            best_dx, best_dy = 0.0, 0.0
            for dy in range(-search_radius, search_radius + 1):
                for dx in range(-search_radius, search_radius + 1):
                    cand = n_pad[
                        y + pad + dy : y + pad + dy + block_size,
                        x + pad + dx : x + pad + dx + block_size,
                    ]
                    sad = float(np.sum(np.abs(ref - cand)))
                    if sad < best_sad:
                        best_sad = sad
                        best_dx, best_dy = float(dx), float(dy)
            flow[y : y + block_size, x : x + block_size, 0] = best_dx
            flow[y : y + block_size, x : x + block_size, 1] = best_dy
    return flow

