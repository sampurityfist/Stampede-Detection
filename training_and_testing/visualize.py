"""Video risk-heatmap overlay rendering and contact sheet export."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _compose_heatmap_overlay_frame(
    frame_bgr: np.ndarray,
    region_map: np.ndarray,
    frame_idx: int,
    gt_label: int,
    clip_prob: float,
    onset_frame: int | None,
    display_width: int,
    display_height: int,
    needs_resize: bool,
) -> np.ndarray:
    """Render a GxG risk map and status banner onto a single BGR frame."""
    display_frame = (
        cv2.resize(frame_bgr, (display_width, display_height), interpolation=cv2.INTER_CUBIC)
        if needs_resize
        else frame_bgr.copy()
    )
    normalized_map = np.clip(region_map, 0.0, 1.0).astype(np.float32)
    heat_u8 = np.uint8(255 * cv2.resize(normalized_map, (display_width, display_height), interpolation=cv2.INTER_CUBIC))
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(display_frame, 0.62, heat_bgr, 0.38, 0)

    status_text = f"Frame {frame_idx} | GT: {'RISK' if gt_label == 1 else 'NORM'} | Score: {clip_prob:.2f}"
    if onset_frame is not None:
        status_text += f" | Onset: {onset_frame}"
    cv2.rectangle(blended, (0, display_height - 26), (display_width, display_height), (15, 15, 15), -1)
    text_color = (80, 90, 255) if clip_prob >= 0.5 else (120, 240, 120)
    cv2.putText(blended, status_text, (8, display_height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1, cv2.LINE_AA)
    return blended


def render_risk_heatmap_overlays(
    frames_bgr: list[np.ndarray],
    region_maps: list[np.ndarray],
    frame_indices: list[int],
    gt_labels: list[int],
    clip_probs: list[float],
    onset_frame: int | None,
    out_avi_path: Path,
    out_contact_png_path: Path,
    fps: float = 10.0,
) -> None:
    """Render per-region GxG risk heatmap overlays onto video frames and export a 6-panel contact sheet."""
    out_avi_path.parent.mkdir(parents=True, exist_ok=True)
    out_contact_png_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_bgr:
        return

    src_height, src_width = frames_bgr[0].shape[:2]
    upscale_factor = max(1, int(np.ceil(320 / max(src_width, 1))))
    display_width, display_height = src_width * upscale_factor, src_height * upscale_factor
    writer = cv2.VideoWriter(str(out_avi_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (display_width, display_height))

    overlaid_rgb_frames: list[np.ndarray] = []
    for frame_bgr, region_map, frame_idx, gt_label, clip_prob in zip(
        frames_bgr, region_maps, frame_indices, gt_labels, clip_probs
    ):
        blended_bgr = _compose_heatmap_overlay_frame(
            frame_bgr=frame_bgr,
            region_map=region_map,
            frame_idx=frame_idx,
            gt_label=gt_label,
            clip_prob=clip_prob,
            onset_frame=onset_frame,
            display_width=display_width,
            display_height=display_height,
            needs_resize=upscale_factor > 1,
        )
        writer.write(blended_bgr)
        overlaid_rgb_frames.append(cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB))
    writer.release()

    sample_positions = np.linspace(0, len(overlaid_rgb_frames) - 1, min(6, len(overlaid_rgb_frames)), dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), dpi=150)
    for ax_idx, ax in enumerate(axes.flatten()):
        if ax_idx < len(sample_positions):
            pos = int(sample_positions[ax_idx])
            ax.imshow(overlaid_rgb_frames[pos])
            ax.set_title(
                f"Frame {frame_indices[pos]} | GT={gt_labels[pos]} | Risk={clip_probs[pos]:.2f}",
                fontsize=9,
                fontweight="bold",
            )
        ax.axis("off")
    fig.suptitle("Qualitative GxG Per-Region Risk Heatmap Overlays", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_contact_png_path, bbox_inches="tight")
    plt.close(fig)
