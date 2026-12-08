"""Inference pipeline for Hybrid Stampede Detection.

Runs the trained from-scratch ScratchDensityRegressor + Farneback Optical Flow +
12 per-region crowd dynamics parameters + trained HybridStampedeModel on:
  - A surveillance video file (`python -B -m src.infer --video path/to/video.avi`)
  - A static crowd image (`python -B -m src.infer --image path/to/image.jpg`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.datasets import FeatureNormalizer
from src.density import ScratchDensityRegressor, infer_video_density_maps
from src.features import FEATURE_NAMES, extract_clip_region_features
from src.flow import compute_clip_flow_sequence, flow_to_mag_sincos
from src.models import HybridStampedeModel
from src.visualize import blend_live_thermal_overlay, render_risk_heatmap_overlays

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CKPT_DIR = REPO_ROOT / "checkpoints"
FIG_DIR = RESULTS_DIR / "figures"
SEVERITY_CLASSES = ("normal", "moderate", "extreme")


def _load_hybrid_checkpoint(
    model_cfg: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> HybridStampedeModel:
    model = HybridStampedeModel(
        in_channels=int(model_cfg["in_channels"]),
        grid_size=int(model_cfg["grid_size"]),
        token_dim=int(model_cfg["token_dim"]),
        vit_depth=int(model_cfg["vit_depth"]),
        vit_heads=int(model_cfg["vit_heads"]),
        temporal_mode=str(model_cfg["temporal_mode"]),
        fusion_mode=str(model_cfg["fusion_mode"]),
        num_classes=int(model_cfg["num_classes"]),
        dropout=float(model_cfg["dropout"]),
        drop_path_rate=float(model_cfg["drop_path_rate"]),
        use_cnn_stem=bool(model_cfg["use_cnn_stem"]),
        use_vit=bool(model_cfg["use_vit"]),
        use_temporal=bool(model_cfg["use_temporal"]),
        use_feature_branch=bool(model_cfg["use_feature_branch"]),
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    return model


def load_config_and_models(
    device: torch.device | None = None,
) -> tuple[dict[str, Any], ScratchDensityRegressor, HybridStampedeModel, HybridStampedeModel | None]:
    """Load configs/default.yaml and trained checkpoints from checkpoints/."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    model_cfg = cfg["model"]

    density_ckpt = CKPT_DIR / "density_regressor_all.pt"
    main_ckpt = CKPT_DIR / "severity_3class_hybrid.pt"

    if not density_ckpt.exists() or not main_ckpt.exists():
        raise FileNotFoundError(
            f"Missing trained 3-class checkpoints in {CKPT_DIR}. Expected density_regressor_all.pt and severity_3class_hybrid.pt."
        )

    density_model = ScratchDensityRegressor(base_channels=32).to(device)
    density_model.load_state_dict(torch.load(density_ckpt, map_location=device, weights_only=True))
    density_model.eval()

    main_model = _load_hybrid_checkpoint(model_cfg, main_ckpt, device)
    return cfg, density_model, main_model, None


def _sample_video_frames(
    frames_bgr: list[np.ndarray],
    img_size: int,
    stride: int,
    clip_len: int,
    crop_top: int,
    is_umn3: bool,
    is_mall: bool,
    frame_labels: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Subsample, crop dataset borders, resize, and pad frames to at least clip_len."""
    sampled_bgr: list[np.ndarray] = []
    sampled_gray: list[np.ndarray] = []
    sampled_indices: list[int] = []
    sampled_labels: list[int] = []

    for idx, frame in enumerate(frames_bgr):
        if idx % stride != 0:
            continue
        processed = frame
        if is_umn3 and processed.shape[0] >= 200 and crop_top > 0:
            processed = processed[crop_top:, :]
        if is_mall and processed.shape[1] >= 900:
            processed = processed[:, :320]
        resized = cv2.resize(processed, (img_size, img_size), interpolation=cv2.INTER_AREA)
        sampled_bgr.append(resized)
        sampled_gray.append(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
        sampled_indices.append(idx)
        sampled_labels.append(int(frame_labels[idx]) if frame_labels is not None else 0)

    while len(sampled_bgr) < clip_len:
        sampled_bgr.append(sampled_bgr[-1].copy())
        sampled_gray.append(sampled_gray[-1].copy())
        sampled_indices.append(sampled_indices[-1] + stride)
        sampled_labels.append(sampled_labels[-1])

    return np.stack(sampled_bgr, axis=0), np.stack(sampled_gray, axis=0), sampled_indices, sampled_labels


def run_video_inference(
    frames_bgr: list[np.ndarray],
    cfg: dict[str, Any],
    density_model: ScratchDensityRegressor,
    hybrid_model: HybridStampedeModel,
    frame_labels: np.ndarray | None = None,
    fps: float = 30.0,
    is_umn3: bool = False,
    is_mall: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run full trained pipeline (Flow + Density + 12 Features + Hybrid Model) over a video sequence."""
    if device is None:
        device = next(hybrid_model.parameters()).device

    data_cfg = cfg["data"]
    img_size = int(data_cfg.get("img_size", 84))
    stride = int(data_cfg.get("stride", 2))
    clip_len = int(data_cfg.get("clip_len", 16))
    clip_step = int(data_cfg.get("eval_clip_step", 4))
    crop_top = int(data_cfg.get("crop_top_banner_px", 42))
    grid_size = int(cfg["model"].get("grid_size", 7))
    flow_mode = str(data_cfg.get("flow_mode", "mag_sincos"))

    bgr_arr, gray_arr, sampled_indices, sampled_labels = _sample_video_frames(
        frames_bgr, img_size, stride, clip_len, crop_top, is_umn3, is_mall, frame_labels
    )
    num_sampled = len(gray_arr)

    flows, _ = compute_clip_flow_sequence(gray_arr, mode="dxdy")
    dmaps = infer_video_density_maps(density_model, bgr_arr, out_size=(img_size, img_size), device=device)
    reg_feats_full = extract_clip_region_features(flows, dmaps, grid_size=grid_size, region_mode="grid")

    # Fit z-score normalizer on the earliest baseline window (or full stream if short).
    norm_end = max(clip_len, min(num_sampled, num_sampled // 3))
    normalizer = FeatureNormalizer().fit([{"region_features": reg_feats_full[:norm_end]}])

    enc_flow = flow_to_mag_sincos(flows) if flow_mode == "mag_sincos" else flows.copy()
    visual_all = np.concatenate([enc_flow, dmaps[..., None]], axis=-1).transpose(0, 3, 1, 2)

    clip_probs: list[float] = []
    class_probs_list: list[list[float]] = []
    pred_classes: list[str] = []
    region_maps: list[np.ndarray] = []
    end_frames: list[int] = []
    end_labels: list[int] = []
    end_bgr: list[np.ndarray] = []
    end_dmaps: list[np.ndarray] = []
    attn_peaks: list[float] = []
    mean_speeds: list[float] = []
    mean_entropies: list[float] = []
    mean_pressures: list[float] = []
    mean_counts: list[float] = []

    for start in range(0, max(1, num_sampled - clip_len + 1), clip_step):
        end = start + clip_len
        if end > num_sampled:
            break
        vis_clip = torch.from_numpy(visual_all[start:end]).unsqueeze(0).float().to(device)
        feat_clip = (
            torch.from_numpy(normalizer.transform_array(reg_feats_full[start:end])).unsqueeze(0).float().to(device)
        )
        with torch.no_grad():
            out = hybrid_model(vis_clip, feat_clip, return_clustering_maps=True)
            probs = torch.softmax(out["clip_logits"], dim=-1)[0].cpu().numpy()
            region_map = out["region_probs"][0].cpu().numpy()
            attn = out["cluster_attn_map"][0, -1].cpu().numpy()

        end_idx = end - 1
        abnormal_risk = float(1.0 - probs[0]) if len(probs) >= 3 else float(probs[1])
        clip_probs.append(abnormal_risk)
        class_probs_list.append([round(float(p), 4) for p in probs])
        pred_classes.append(SEVERITY_CLASSES[int(np.argmax(probs))] if len(probs) == 3 else ("risk" if probs[1] >= 0.5 else "normal"))
        region_maps.append(region_map)
        end_frames.append(sampled_indices[end_idx])
        end_labels.append(sampled_labels[end_idx])
        end_bgr.append(bgr_arr[end_idx])
        end_dmaps.append(dmaps[end_idx])
        attn_peaks.append(float(np.mean(np.max(attn, axis=-1))))
        mean_speeds.append(float(np.mean(reg_feats_full[end_idx, :, :, 0])))
        mean_entropies.append(float(np.mean(reg_feats_full[end_idx, :, :, 5])))
        mean_pressures.append(float(np.mean(reg_feats_full[end_idx, :, :, 9])))
        mean_counts.append(float(np.sum(dmaps[end_idx])))

    lead_info = {"has_clear_onset": False}

    mean_class_probs = np.mean(np.array(class_probs_list, dtype=np.float64), axis=0) if class_probs_list else np.zeros(3)
    overall_class = SEVERITY_CLASSES[int(np.argmax(mean_class_probs))] if len(mean_class_probs) == 3 else "unknown"

    return {
        "num_clips": len(clip_probs),
        "end_frames": end_frames,
        "end_labels": end_labels,
        "clip_probs": clip_probs,
        "class_probs": class_probs_list,
        "pred_classes": pred_classes,
        "overall_pred_class": overall_class,
        "mean_class_probs": {
            SEVERITY_CLASSES[i]: round(float(mean_class_probs[i]), 4)
            for i in range(min(len(mean_class_probs), len(SEVERITY_CLASSES)))
        },
        "region_maps": region_maps,
        "end_bgr": end_bgr,
        "end_density_maps": end_dmaps,
        "attn_peaks": attn_peaks,
        "mean_speeds": mean_speeds,
        "mean_entropies": mean_entropies,
        "mean_pressures": mean_pressures,
        "mean_counts": mean_counts,
        "lead_time": lead_info,
        "final_features_mean": {
            name: round(float(np.mean(reg_feats_full[-1, :, :, idx])), 5) for idx, name in enumerate(FEATURE_NAMES)
        },
    }


def _run_video_file_inference(
    video_path: Path,
    cfg: dict[str, Any],
    density_model: ScratchDensityRegressor,
    main_model: HybridStampedeModel,
    device: torch.device,
) -> None:
    """Run inference on an input video file and render overlay artifacts."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    result = run_video_inference(frames, cfg, density_model, main_model, fps=fps, device=device)
    stem = video_path.stem
    render_risk_heatmap_overlays(
        frames_bgr=result["end_bgr"],
        region_maps=result["region_maps"],
        frame_indices=result["end_frames"],
        gt_labels=None,
        pred_labels=result["pred_classes"],
        density_maps=result["end_density_maps"],
        clip_probs=result["clip_probs"],
        onset_frame=None,
        out_avi_path=FIG_DIR / f"infer_{stem}_overlay.avi",
        out_contact_png_path=FIG_DIR / f"infer_{stem}_contact_sheet.png",
        fps=min(fps, 15.0),
    )
    probs_str = ", ".join(f"{k}={v:.3f}" for k, v in result["mean_class_probs"].items())
    print(
        f"[infer] Video '{video_path.name}': {result['num_clips']} clips | "
        f"Predicted: {result['overall_pred_class'].upper()} ({probs_str}) | "
        f"max_risk={max(result['clip_probs']):.4f} | mean_count={np.mean(result['mean_counts']):.1f}"
    )


def _run_single_image_inference(
    image_path: Path,
    cfg: dict[str, Any],
    density_model: ScratchDensityRegressor,
    main_model: HybridStampedeModel,
    device: torch.device,
) -> None:
    """Run single-image inference by replicating the image across a clip window."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    clip_len = int(cfg["data"].get("clip_len", 16))
    frames = [bgr] * (clip_len * int(cfg["data"].get("stride", 2)))
    result = run_video_inference(frames, cfg, density_model, main_model, device=device)

    img_size = int(cfg["data"].get("img_size", 84))
    resized_bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    dmap = infer_video_density_maps(
        density_model, np.expand_dims(resized_bgr, axis=0), out_size=(img_size, img_size), device=device
    )[0]
    pred_count = float(dmap.sum())
    rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = rgb_orig.shape[:2]

    region_map = np.clip(result["region_maps"][-1], 0.0, 1.0).astype(np.float32)
    blended_rgb = cv2.cvtColor(blend_live_thermal_overlay(bgr, region_map, density_map=dmap), cv2.COLOR_BGR2RGB)

    out_fig = FIG_DIR / f"infer_{image_path.stem}_analysis.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), dpi=150)
    axes[0].imshow(rgb_orig)
    axes[0].set_title(f"Input Crowd Photo\n({image_path.name})", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    density_im = axes[1].imshow(cv2.resize(dmap, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC), cmap="inferno")
    axes[1].set_title(f"ScratchDensityRegressor Map\nPredicted Head Count = {pred_count:.1f}", fontsize=10, fontweight="bold")
    axes[1].axis("off")
    fig.colorbar(density_im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(blended_rgb)
    axes[2].set_title(
        f"7x7 Regional Risk Overlay\nPred: {result['overall_pred_class'].upper()} | Risk = {result['clip_probs'][-1]:.4f}",
        fontsize=10,
        fontweight="bold",
    )
    axes[2].axis("off")

    features_mean = result["final_features_mean"]
    fig.suptitle(
        f"Single-Image Crowd Analysis | Density={features_mean['density']:.5f}, Speed={features_mean['speed']:.4f}, "
        f"Entropy={features_mean['entropy']:.4f} bits, ViT Attn Peak={result['attn_peaks'][-1]:.4f}",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    img_summary = {
        "image": str(image_path),
        "resolution": [int(orig_w), int(orig_h)],
        "pred_class": result["overall_pred_class"],
        "class_probs": result["mean_class_probs"],
        "pred_head_count": round(pred_count, 2),
        "stampede_risk_prob": round(result["clip_probs"][-1], 4),
        "mean_region_risk": round(float(region_map.mean()), 4),
        "max_region_risk": round(float(region_map.max()), 4),
        "vit_attn_peak": round(result["attn_peaks"][-1], 4),
        "features_mean": features_mean,
        "output_figure": str(out_fig.relative_to(REPO_ROOT)),
    }
    print(f"[infer] Image analysis complete:\n{json.dumps(img_summary, indent=2)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Stampede Detection Inference")
    parser.add_argument("--video", type=Path, default=None, help="Path to input video file (.avi/.mp4)")
    parser.add_argument("--image", type=Path, default=None, help="Path to single crowd image (.jpg/.png)")
    args = parser.parse_args()

    if args.video is None and args.image is None:
        parser.error("Provide --video <path> or --image <path>.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, density_model, main_model, _ = load_config_and_models(device)

    if args.video is not None:
        _run_video_file_inference(args.video, cfg, density_model, main_model, device)
    elif args.image is not None:
        _run_single_image_inference(args.image, cfg, density_model, main_model, device)


if __name__ == "__main__":
    main()
