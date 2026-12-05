"""Visualization suite for confusion matrices, training/validation curves,
warning lead-time histograms, ablation charts, and risk-heatmap video/GIF overlays.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_confusion_matrices(
    cms: dict[str, list[list[int]]],
    out_path: Path,
    class_names: tuple[str, str] = ("Normal (0)", "Abnormal/Risky (1)"),
) -> None:
    """Plot side-by-side confusion matrices for Baseline, Main, and Reference models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_plots = len(cms)
    fig, axes = plt.subplots(1, num_plots, figsize=(4.5 * num_plots, 4.0), dpi=150)
    if num_plots == 1:
        axes = [axes]

    for ax, (title, matrix_values) in zip(axes, cms.items()):
        matrix = np.asarray(matrix_values, dtype=int)
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("Ground Truth Label", fontsize=10)
        contrast_threshold = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
        for row_idx in range(matrix.shape[0]):
            for col_idx in range(matrix.shape[1]):
                ax.text(
                    col_idx,
                    row_idx,
                    f"{matrix[row_idx, col_idx]}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row_idx, col_idx] > contrast_threshold else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    histories: dict[str, list[dict[str, float]]],
    out_path: Path,
) -> None:
    """Plot training loss and validation F1 curves for Baseline vs Main models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    for label, history in histories.items():
        epochs = [entry["epoch"] for entry in history]
        train_losses = [entry["train_loss"] for entry in history]
        val_f1_scores = [entry["val_f1"] for entry in history]
        ax_loss.plot(epochs, train_losses, marker="o", markersize=4, linewidth=2, label=label)
        ax_f1.plot(epochs, val_f1_scores, marker="s", markersize=4, linewidth=2, label=label)

    ax_loss.set_title("Training Loss vs. Epoch", fontsize=11, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy + Region Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend()

    ax_f1.set_title("Validation F1 Score vs. Epoch", fontsize=11, fontweight="bold")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Validation Binary F1")
    ax_f1.set_ylim(0.0, 1.05)
    ax_f1.grid(True, linestyle="--", alpha=0.4)
    ax_f1.legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_lead_time_comparison(
    baseline_per_video: list[dict[str, Any]],
    main_per_video: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot per-event warning lead time comparison (in frames and seconds) between Baseline and Main."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_ids = [record["video_id"] for record in main_per_video if record.get("has_clear_onset")]
    baseline_by_video = {record["video_id"]: (record.get("lead_time_frames") or 0) for record in baseline_per_video}
    main_by_video = {record["video_id"]: (record.get("lead_time_frames") or 0) for record in main_per_video}

    baseline_leads = [baseline_by_video.get(vid, 0) for vid in video_ids]
    main_leads = [main_by_video.get(vid, 0) for vid in video_ids]

    fig, (ax_bar, ax_hist) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    x_positions = np.arange(len(video_ids))
    bar_width = 0.36
    ax_bar.bar(x_positions - bar_width / 2, baseline_leads, bar_width, label="Baseline (Global Features)", color="#6c757d")
    ax_bar.bar(x_positions + bar_width / 2, main_leads, bar_width, label="Main (Per-Region Spatio-Temporal)", color="#d9534f")
    ax_bar.axhline(0, color="black", linewidth=1, linestyle="--")
    ax_bar.set_title("Warning Lead Time by Event Clip (Frames)", fontsize=11, fontweight="bold")
    ax_bar.set_xticks(x_positions)
    ax_bar.set_xticklabels(video_ids, rotation=35, ha="right", fontsize=8)
    ax_bar.set_ylabel("Lead Time (Frames before Onset; + = Early)")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_bar.legend(fontsize=8)

    bins = np.linspace(min(baseline_leads + main_leads + [-10]) - 5, max(baseline_leads + main_leads + [30]) + 5, 10)
    ax_hist.hist(baseline_leads, bins=bins, alpha=0.65, label="Baseline (Global)", color="#6c757d", edgecolor="black")
    ax_hist.hist(main_leads, bins=bins, alpha=0.65, label="Main (Per-Region)", color="#d9534f", edgecolor="black")
    ax_hist.axvline(0, color="black", linewidth=1, linestyle="--")
    ax_hist.set_title("Warning Lead Time Distribution", fontsize=11, fontweight="bold")
    ax_hist.set_xlabel("Warning Lead Time (Frames)")
    ax_hist.set_ylabel("Number of Event Clips")
    ax_hist.grid(True, linestyle="--", alpha=0.4)
    ax_hist.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_summary(
    ablation_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot horizontal bar chart of F1 scores across all architectural and feature ablations."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [record["name"] for record in ablation_records]
    mean_f1s = [record["f1_mean"] for record in ablation_records]
    std_f1s = [record.get("f1_std", 0.0) for record in ablation_records]

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.35 * len(names))), dpi=150)
    y_positions = np.arange(len(names))
    colors = ["#2b5c8f" if "main" not in name.lower() else "#d9534f" for name in names]
    ax.barh(y_positions, mean_f1s, xerr=std_f1s, color=colors, alpha=0.88, edgecolor="black", capsize=3)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Binary F1 Score (Mean ± Std across Seeds)", fontsize=10)
    ax.set_title("Ablation Study on Main Hybrid Spatio-Temporal Model", fontsize=11, fontweight="bold")
    ax.set_xlim(0.0, 1.05)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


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
    """Render qualitative per-region GxG risk heatmap overlays onto real test video frames.

    Produces:
      1. An AVI video file at out_avi_path showing the live heatmap overlay and risk score trace.
      2. A 6-panel contact sheet PNG at out_contact_png_path showing normal -> pre-onset warning
         -> panic onset progression for direct visual inspection and report inclusion.
    """
    out_avi_path.parent.mkdir(parents=True, exist_ok=True)
    out_contact_png_path.parent.mkdir(parents=True, exist_ok=True)

    if not frames_bgr:
        return

    src_height, src_width = frames_bgr[0].shape[:2]
    # Upscale compact 84x84 inputs so overlay text and heatmap contours remain legible.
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

    num_frames = len(overlaid_rgb_frames)
    sample_positions = np.linspace(0, num_frames - 1, min(6, num_frames), dtype=int)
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
    fig.suptitle(
        "Qualitative GxG Per-Region Risk Heatmap Overlays (Not Quantitatively Validated — No Region GT)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_contact_png_path, bbox_inches="tight")
    plt.close(fig)

