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
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.0), dpi=150)
    if n == 1:
        axes = [axes]

    for ax, (title, cm_list) in zip(axes, cms.items()):
        cm = np.asarray(cm_list, dtype=int)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names, fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("Ground Truth Label", fontsize=10)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    histories: dict[str, list[dict[str, float]]],
    out_path: Path,
) -> None:
    """Plot training loss and validation F1 curves for Baseline vs Main models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    for label, hist in histories.items():
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        val_f1 = [h["val_f1"] for h in hist]
        ax1.plot(epochs, tr_loss, marker="o", markersize=4, linewidth=2, label=label)
        ax2.plot(epochs, val_f1, marker="s", markersize=4, linewidth=2, label=label)

    ax1.set_title("Training Loss vs. Epoch", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy + Region Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.set_title("Validation F1 Score vs. Epoch", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Binary F1")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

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
    vid_ids = [r["video_id"] for r in main_per_video if r.get("has_clear_onset")]
    b_map = {r["video_id"]: (r.get("lead_time_frames") or 0) for r in baseline_per_video}
    m_map = {r["video_id"]: (r.get("lead_time_frames") or 0) for r in main_per_video}

    b_vals = [b_map.get(v, 0) for v in vid_ids]
    m_vals = [m_map.get(v, 0) for v in vid_ids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    x = np.arange(len(vid_ids))
    width = 0.36
    ax1.bar(x - width / 2, b_vals, width, label="Baseline (Global Features)", color="#6c757d")
    ax1.bar(x + width / 2, m_vals, width, label="Main (Per-Region Spatio-Temporal)", color="#d9534f")
    ax1.axhline(0, color="black", linewidth=1, linestyle="--")
    ax1.set_title("Warning Lead Time by Event Clip (Frames)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(vid_ids, rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Lead Time (Frames before Onset; + = Early)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    bins = np.linspace(min(b_vals + m_vals + [-10]) - 5, max(b_vals + m_vals + [30]) + 5, 10)
    ax2.hist(b_vals, bins=bins, alpha=0.65, label="Baseline (Global)", color="#6c757d", edgecolor="black")
    ax2.hist(m_vals, bins=bins, alpha=0.65, label="Main (Per-Region)", color="#d9534f", edgecolor="black")
    ax2.axvline(0, color="black", linewidth=1, linestyle="--")
    ax2.set_title("Warning Lead Time Distribution", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Warning Lead Time (Frames)")
    ax2.set_ylabel("Number of Event Clips")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_summary(
    ablation_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot horizontal bar chart of F1 scores across all architectural and feature ablations."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [r["name"] for r in ablation_records]
    f1s = [r["f1_mean"] for r in ablation_records]
    stds = [r.get("f1_std", 0.0) for r in ablation_records]

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.35 * len(names))), dpi=150)
    y = np.arange(len(names))
    colors = ["#2b5c8f" if "main" not in n.lower() else "#d9534f" for n in names]
    ax.barh(y, f1s, xerr=stds, color=colors, alpha=0.88, edgecolor="black", capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Binary F1 Score (Mean ± Std across Seeds)", fontsize=10)
    ax.set_title("Ablation Study on Main Hybrid Spatio-Temporal Model", fontsize=11, fontweight="bold")
    ax.set_xlim(0.0, 1.05)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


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

    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(out_avi_path), fourcc, fps, (w, h))

    overlaid_frames: list[np.ndarray] = []
    for frame, rmap, f_idx, gt, prob in zip(frames_bgr, region_maps, frame_indices, gt_labels, clip_probs):
        # Upsample GxG risk map to frame size (w, h)
        rmap_norm = np.clip(rmap, 0.0, 1.0).astype(np.float32)
        heat_u8 = np.uint8(255 * cv2.resize(rmap_norm, (w, h), interpolation=cv2.INTER_CUBIC))
        heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(frame, 0.62, heat_color, 0.38, 0)

        # Draw status bar at bottom
        status_str = f"Frame {f_idx} | GT: {'RISK' if gt == 1 else 'NORM'} | Score: {prob:.2f}"
        if onset_frame is not None:
            status_str += f" | Onset: {onset_frame}"
        cv2.rectangle(blended, (0, h - 26), (w, h), (15, 15, 15), -1)
        color = (80, 90, 255) if prob >= 0.5 else (120, 240, 120)
        cv2.putText(blended, status_str, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
        writer.write(blended)
        overlaid_frames.append(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))

    writer.release()

    # Build 6-frame contact sheet across the clip sequence
    n_total = len(overlaid_frames)
    sample_positions = np.linspace(0, n_total - 1, min(6, n_total), dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), dpi=150)
    axes_flat = axes.flatten()
    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx < len(sample_positions):
            pos = int(sample_positions[ax_idx])
            ax.imshow(overlaid_frames[pos])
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

