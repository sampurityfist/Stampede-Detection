"""Unified visualization and plotting module for Hybrid Stampede Detection.

Provides:
  - Live-CCTV thermal density×risk heatmap blending & video overlay export (for src/infer.py)
  - Evaluation graphs, confusion matrix, density maps, spatial risk heatmaps, and severity plots
    (for training_and_testing/metrics.py)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

LIVE_THERMAL_CMAP = LinearSegmentedColormap.from_list(
    "live_density_map",
    [
        (0.00, "#09184d"),
        (0.20, "#0e4da4"),
        (0.38, "#00c8d7"),
        (0.55, "#2ecc71"),
        (0.72, "#ffe600"),
        (0.86, "#ff7b00"),
        (1.00, "#ff1e00"),
    ],
)


def blend_live_thermal_overlay(
    frame_bgr: np.ndarray,
    region_map: np.ndarray,
    density_map: np.ndarray | None = None,
    peak_ref: float | None = None,
) -> np.ndarray:
    """Blend a live-CCTV thermal density×risk heatmap onto a BGR frame and return uint8 BGR."""
    height, width = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb[..., 0] *= 0.82
    rgb[..., 1] *= 0.88
    rgb[..., 2] = np.clip(rgb[..., 2] * 1.08, 0.0, 1.0)

    risk_up = cv2.resize(np.clip(region_map, 0.0, 1.0).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    if density_map is not None:
        density_up = cv2.resize(np.maximum(density_map, 0.0).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
        ref = peak_ref if peak_ref is not None else max(float(np.percentile(density_up, 99.5)) * 1.15, 0.025)
        severity = np.clip((density_up / ref) * (0.55 + 2.6 * risk_up), 0.0, 1.0)
    else:
        severity = np.clip(risk_up, 0.0, 1.0)

    severity = cv2.GaussianBlur(np.power(severity, 0.55).astype(np.float32), (31, 31), sigmaX=11)
    overlay_rgba = LIVE_THERMAL_CMAP(severity).astype(np.float32)
    alpha = np.clip(0.34 + 0.44 * severity, 0.34, 0.78)[..., None]
    blended_rgb = np.clip(rgb * (1.0 - alpha) + overlay_rgba[..., :3] * alpha, 0.0, 1.0)
    return cv2.cvtColor((blended_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)


def _compose_heatmap_overlay_frame(
    frame_bgr: np.ndarray,
    region_map: np.ndarray,
    frame_idx: int,
    gt_label: int | None,
    pred_label: str | None,
    clip_prob: float,
    onset_frame: int | None,
    display_width: int,
    display_height: int,
    needs_resize: bool,
    density_map: np.ndarray | None = None,
) -> np.ndarray:
    """Render a live-CCTV thermal risk map and status banner onto a single BGR frame."""
    display_frame = (
        cv2.resize(frame_bgr, (display_width, display_height), interpolation=cv2.INTER_CUBIC)
        if needs_resize
        else frame_bgr.copy()
    )
    blended = blend_live_thermal_overlay(display_frame, region_map, density_map=density_map)

    parts = [f"Frame {frame_idx}"]
    if pred_label is not None:
        parts.append(f"Pred: {pred_label.upper()}")
    if gt_label is not None:
        parts.append(f"GT: {'RISK' if gt_label == 1 else 'NORM'}")
    parts.append(f"Risk: {clip_prob:.2f}")
    if onset_frame is not None:
        parts.append(f"Onset: {onset_frame}")
    status_text = " | ".join(parts)

    cv2.rectangle(blended, (0, display_height - 26), (display_width, display_height), (15, 15, 15), -1)
    text_color = (80, 90, 255) if clip_prob >= 0.5 else (120, 240, 120)
    cv2.putText(blended, status_text, (8, display_height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA)
    return blended


def render_risk_heatmap_overlays(
    frames_bgr: list[np.ndarray],
    region_maps: list[np.ndarray],
    frame_indices: list[int],
    gt_labels: list[int] | None,
    clip_probs: list[float],
    onset_frame: int | None,
    out_avi_path: Path,
    out_contact_png_path: Path,
    fps: float = 10.0,
    pred_labels: list[str] | None = None,
    density_maps: list[np.ndarray] | None = None,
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
    for idx, (frame_bgr, region_map, frame_idx, clip_prob) in enumerate(
        zip(frames_bgr, region_maps, frame_indices, clip_probs)
    ):
        gt_val = gt_labels[idx] if gt_labels is not None else None
        pred_val = pred_labels[idx] if pred_labels is not None else None
        dmap_val = density_maps[idx] if density_maps is not None else None
        blended_bgr = _compose_heatmap_overlay_frame(
            frame_bgr=frame_bgr,
            region_map=region_map,
            frame_idx=frame_idx,
            gt_label=gt_val,
            pred_label=pred_val,
            clip_prob=clip_prob,
            onset_frame=onset_frame,
            display_width=display_width,
            display_height=display_height,
            needs_resize=upscale_factor > 1,
            density_map=dmap_val,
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
            title_parts = [f"Frame {frame_indices[pos]}"]
            if pred_labels is not None:
                title_parts.append(f"Pred={pred_labels[pos].upper()}")
            if gt_labels is not None:
                title_parts.append(f"GT={gt_labels[pos]}")
            title_parts.append(f"Risk={clip_probs[pos]:.2f}")
            ax.set_title(" | ".join(title_parts), fontsize=9, fontweight="bold")
        ax.axis("off")
    fig.suptitle("Qualitative GxG Per-Region Risk Heatmap Overlays", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_contact_png_path, bbox_inches="tight")
    plt.close(fig)


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_graphs(
    history: list[dict[str, float]],
    train_acc: float,
    val_acc: float,
    test_acc: float,
    val_loss_final: float,
    graphs_dir: Path,
) -> None:
    """Save training/validation/testing accuracy and loss charts into graphs_dir."""
    epochs = [entry["epoch"] for entry in history]
    train_losses = [entry["train_loss"] for entry in history]

    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=150)
    accuracies = [train_acc, val_acc, test_acc]
    bars = ax.bar(
        ["Training", "Validation", "Testing"],
        accuracies,
        color=["#2980b9", "#f39c12", "#27ae60"],
        edgecolor="black",
        width=0.5,
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title("Training vs. Validation vs. Testing Accuracy (3-Class Hybrid)", fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.4)
    for bar, value in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value * 100:.2f}%", ha="center", fontweight="bold")
    save_figure(fig, graphs_dir / "training_vs_validation_accuracy.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    if epochs:
        ax.plot(epochs, train_losses, marker="o", color="#e74c3c", lw=2, label="Train Loss (per epoch)")
    ax.axhline(val_loss_final, color="#8e44ad", ls="--", lw=2, label=f"Final Validation Loss ({val_loss_final:.4f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss Curve vs. Final Validation Loss", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()
    save_figure(fig, graphs_dir / "training_vs_validation_loss.png")


def generate_confusion_matrix(conf_matrix: np.ndarray, visualizations_dir: Path) -> None:
    """Save 3x3 test confusion matrix heatmap into visualizations_dir."""
    labels = ["Normal", "Moderate", "Extreme"]
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=150)
    image = ax.imshow(conf_matrix, cmap="Blues")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("3-Class Test Confusion Matrix", fontweight="bold")
    midpoint = conf_matrix.max() / 2.0 if conf_matrix.max() > 0 else 0.5
    for row in range(3):
        for col in range(3):
            color = "white" if conf_matrix[row, col] > midpoint else "black"
            ax.text(col, row, f"{int(conf_matrix[row, col])}", ha="center", va="center", color=color, fontweight="bold", fontsize=11)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, visualizations_dir / "confusion_matrix.png")


def generate_visualizations(
    photo_results: list[dict[str, Any]],
    cluster_model: dict[str, Any],
    visualizations_dir: Path,
    severity_classes: tuple[str, ...],
    severity_colors: dict[str, str],
) -> None:
    """Save raw crowd density maps, live-CCTV thermal risk heatmaps, and severity separation scatter plot."""
    # 1. Raw crowd density maps
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    for ax, photo in zip(axes, photo_results):
        im = ax.imshow(photo["density_map"], cmap="inferno")
        ax.set_title(f"{photo['cluster_label'].upper()} | Pred Count={photo['head_count']:.1f}", fontweight="bold")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, visualizations_dir / "crowd_density_map.png")

    # 2. Live CCTV-style thermal spatial risk heatmaps
    peak_ref = max(float(cluster_model["centroids_raw"][2, 2]) * 1.15, 0.025)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=150, facecolor="#0b1120")

    for idx, (ax, photo) in enumerate(zip(axes, photo_results)):
        label = photo["cluster_label"]
        color = severity_colors[label]
        ax.set_facecolor("#0b1120")
        frame_bgr = cv2.cvtColor(photo["display_rgb"], cv2.COLOR_RGB2BGR)
        blended_bgr = blend_live_thermal_overlay(frame_bgr, photo["region_probs"], photo["density_map"], peak_ref=peak_ref)
        ax.imshow(cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB))

        ax.text(
            0.03,
            0.94,
            f"● LIVE — {label.upper()} DENSITY MAP",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.35", fc="#0f172a", ec=color, lw=1.6, alpha=0.88),
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Photo {idx + 1}: {label.upper()}", fontsize=11.5, fontweight="bold", color=color, pad=8)

    output_path = visualizations_dir / "spatial_risk_heatmap.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Severity separation scatter plot
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=150)
    for class_id, label in enumerate(severity_classes):
        mask = cluster_model["assignments"] == class_id
        color = severity_colors[label]
        ax.scatter(
            cluster_model["raw_vectors"][mask, 0],
            cluster_model["raw_vectors"][mask, 3],
            c=color,
            label=f"{label.upper()} (n={int(mask.sum())})",
            alpha=0.65,
            s=65,
            edgecolors="black",
            lw=0.6,
        )
        cx, cy = cluster_model["centroids_raw"][class_id, 0], cluster_model["centroids_raw"][class_id, 3]
        ax.scatter([cx], [cy], c=color, marker="X", s=220, edgecolors="black", lw=1.5)

    for idx, photo in enumerate(photo_results):
        label = photo["cluster_label"]
        color = severity_colors[label]
        ax.scatter([photo["head_count"]], [photo["mean_risk"]], c=color, marker="*", s=380, edgecolors="black", lw=1.5, zorder=5)
        ax.annotate(
            f"Photo {idx + 1} ({label.upper()})",
            (photo["head_count"], photo["mean_risk"]),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=1.5),
        )

    ax.set_xscale("symlog", linthresh=10)
    ax.set_title("3-Class Severity Separation (Normal vs. Moderate vs. Extreme)", fontweight="bold")
    ax.set_xlabel("Predicted Crowd Head Count (log scale)")
    ax.set_ylabel("Mean Per-Region Risk Probability")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(ncol=3, fontsize=8.5, loc="upper left")
    save_figure(fig, visualizations_dir / "class_prediction_comparison.png")
