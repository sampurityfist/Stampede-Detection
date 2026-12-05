"""Inference and self-contained synthetic demo pipeline for Hybrid Stampede Detection.

Runs the trained from-scratch ScratchDensityRegressor + Farneback Optical Flow +
12 per-region crowd dynamics parameters + trained HybridStampedeModel on:
  - A real surveillance video file (`--video path/to/video.avi`)
  - A static crowd image (`--image path/to/image.jpg`)
  - A self-contained synthetic crowd transition demo (`--demo`) when the 5.6 GB
    external dataset archive has not been downloaded.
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
from src.evaluate import compute_video_lead_time
from src.features import FEATURE_NAMES, extract_clip_region_features
from src.flow import compute_clip_flow_sequence, flow_to_mag_sincos
from src.models import HybridStampedeModel
from src.visualize import render_risk_heatmap_overlays

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
FIG_DIR = RESULTS_DIR / "figures"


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
    """Load configs/default.yaml and trained checkpoints from results/checkpoints/."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    model_cfg = cfg["model"]

    density_ckpt = CKPT_DIR / "density_regressor.pt"
    main_ckpt = CKPT_DIR / "main_hybrid_seed42.pt"
    baseline_ckpt = CKPT_DIR / "baseline_hybrid_seed42.pt"

    if not density_ckpt.exists() or not main_ckpt.exists():
        raise FileNotFoundError(
            f"Missing trained checkpoints in {CKPT_DIR}. Expected density_regressor.pt and main_hybrid_seed42.pt."
        )

    density_model = ScratchDensityRegressor(base_channels=32).to(device)
    density_model.load_state_dict(torch.load(density_ckpt, map_location=device, weights_only=True))
    density_model.eval()

    main_model = _load_hybrid_checkpoint(model_cfg, main_ckpt, device)
    baseline_model = _load_hybrid_checkpoint(model_cfg, baseline_ckpt, device) if baseline_ckpt.exists() else None
    return cfg, density_model, main_model, baseline_model


def generate_synthetic_crowd_video(
    num_frames: int = 120,
    height: int = 198,
    width: int = 320,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray, int]:
    """Synthesize a 3-phase crowd surveillance video (Normal -> Moderate buildup -> Extreme surge).

    Used strictly for self-contained pipeline verification and demo visualization when
    the 5.6 GB Google Drive benchmark dataset is not locally present.
    """
    rng = np.random.default_rng(seed)
    onset_frame = int(num_frames * 0.60)
    buildup_start = int(num_frames * 0.35)

    n_people = 45
    pos = np.column_stack([
        rng.uniform(25, width - 25, size=n_people),
        rng.uniform(25, height - 25, size=n_people),
    ])
    # Calm uniform horizontal corridor walking initially
    vel = np.column_stack([
        rng.uniform(0.6, 1.3, size=n_people),
        rng.uniform(-0.25, 0.25, size=n_people),
    ])
    radii = rng.integers(3, 6, size=n_people)
    shades = rng.integers(150, 240, size=(n_people, 3))

    # Background floor grid texture
    bg = np.full((height, width, 3), 52, dtype=np.uint8)
    for y in range(0, height, 24):
        cv2.line(bg, (0, y), (width, y), (64, 64, 64), 1)
    for x in range(0, width, 24):
        cv2.line(bg, (x, 0), (x, height), (64, 64, 64), 1)

    target_corner = np.array([width * 0.65, height * 0.50])
    frames: list[np.ndarray] = []
    labels = np.zeros(num_frames, dtype=np.int64)

    for frame_idx in range(num_frames):
        if frame_idx >= onset_frame:
            labels[frame_idx] = 1
            to_target = target_corner - pos
            dist = np.linalg.norm(to_target, axis=1, keepdims=True) + 1e-4
            radial_dir = to_target / dist
            tangential = np.column_stack([-radial_dir[:, 1], radial_dir[:, 0]])
            burst = rng.normal(0.0, 3.0, size=(n_people, 2))
            vel = 0.5 * vel + 1.8 * tangential - 1.2 * radial_dir * (dist < 40) + burst
            speed_cap = 7.5
        elif frame_idx >= buildup_start:
            to_target = target_corner - pos
            dist = np.linalg.norm(to_target, axis=1, keepdims=True) + 1e-4
            vel = 0.85 * vel + 0.45 * (to_target / dist) + rng.normal(0.0, 0.55, size=(n_people, 2))
            speed_cap = 3.2
        else:
            vel += rng.normal(0.0, 0.08, size=(n_people, 2))
            speed_cap = 1.6

        speeds = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = np.where(speeds > speed_cap, vel * (speed_cap / np.maximum(speeds, 1e-6)), vel)
        pos += vel

        pos[:, 0] = np.clip(pos[:, 0], 10, width - 10)
        pos[:, 1] = np.clip(pos[:, 1], 10, height - 10)
        hit_x = (pos[:, 0] <= 11) | (pos[:, 0] >= width - 11)
        hit_y = (pos[:, 1] <= 11) | (pos[:, 1] >= height - 11)
        vel[hit_x, 0] *= -0.8
        vel[hit_y, 1] *= -0.8

        frame = bg.copy()
        for person_idx in range(n_people):
            center_x, center_y = int(round(pos[person_idx, 0])), int(round(pos[person_idx, 1]))
            radius = int(radii[person_idx])
            head_color = tuple(int(channel) for channel in shades[person_idx])
            cv2.circle(frame, (center_x, center_y + radius), radius + 1, (35, 35, 35), -1)  # torso shadow
            cv2.circle(frame, (center_x, center_y), radius, head_color, -1)  # head
        frames.append(frame)

    return frames, labels, onset_frame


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
    region_maps: list[np.ndarray] = []
    end_frames: list[int] = []
    end_labels: list[int] = []
    end_bgr: list[np.ndarray] = []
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
        clip_probs.append(float(probs[1]))
        region_maps.append(region_map)
        end_frames.append(sampled_indices[end_idx])
        end_labels.append(sampled_labels[end_idx])
        end_bgr.append(bgr_arr[end_idx])
        attn_peaks.append(float(np.mean(np.max(attn, axis=-1))))
        mean_speeds.append(float(np.mean(reg_feats_full[end_idx, :, :, 0])))
        mean_entropies.append(float(np.mean(reg_feats_full[end_idx, :, :, 5])))
        mean_pressures.append(float(np.mean(reg_feats_full[end_idx, :, :, 9])))
        mean_counts.append(float(np.sum(dmaps[end_idx])))

    lead_info = (
        compute_video_lead_time(
            np.array(end_frames), np.array(end_labels), np.array(clip_probs), threshold=0.5, fps=fps
        )
        if frame_labels is not None
        else {"has_clear_onset": False}
    )

    return {
        "num_clips": len(clip_probs),
        "end_frames": end_frames,
        "end_labels": end_labels,
        "clip_probs": clip_probs,
        "region_maps": region_maps,
        "end_bgr": end_bgr,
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


def plot_demo_risk_timeline(infer_res: dict[str, Any], onset_frame: int | None, out_path: Path) -> None:
    """Plot clip risk probability, mean speed, and motion entropy over time."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = infer_res["end_frames"]
    probs = infer_res["clip_probs"]
    speeds = infer_res["mean_speeds"]
    entropies = infer_res["mean_entropies"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), dpi=150, sharex=True)
    ax1.plot(frames, probs, marker="o", linewidth=2, color="#d9534f", label="Predicted Stampede Risk Prob")
    ax1.axhline(0.5, color="black", linestyle="--", linewidth=1, label="Decision Threshold (0.5)")
    if onset_frame is not None:
        ax1.axvline(onset_frame, color="#2980b9", linestyle="-.", linewidth=1.8, label=f"GT Onset Frame ({onset_frame})")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("Risk Probability")
    ax1.set_title("Hybrid Stampede Model: Temporal Risk & Crowd Motion Timeline (Synthetic Demo)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.plot(frames, speeds, marker="s", markersize=4, color="#27ae60", label="Mean Region Speed (px/frame)")
    ax2_r = ax2.twinx()
    ax2_r.plot(frames, entropies, marker="^", markersize=4, color="#8e44ad", linestyle="--", label="Motion Entropy H (bits)")
    if onset_frame is not None:
        ax2.axvline(onset_frame, color="#2980b9", linestyle="-.", linewidth=1.5)
    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("Mean Speed (px/frame)", color="#27ae60")
    ax2_r.set_ylabel("Direction Entropy (bits)", color="#8e44ad")
    ax2.grid(True, linestyle="--", alpha=0.4)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_demo() -> dict[str, Any]:
    """Run self-contained synthetic crowd transition demo using trained checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, density_model, main_model, _ = load_config_and_models(device)

    frames, labels, onset_frame = generate_synthetic_crowd_video(num_frames=140, seed=42)
    res = run_video_inference(frames, cfg, density_model, main_model, frame_labels=labels, fps=30.0, device=device)

    avi_path = FIG_DIR / "demo_risk_heatmap_overlay.avi"
    contact_path = FIG_DIR / "demo_heatmap_contact_sheet.png"
    timeline_path = FIG_DIR / "demo_risk_timeline.png"

    render_risk_heatmap_overlays(
        frames_bgr=res["end_bgr"],
        region_maps=res["region_maps"],
        frame_indices=res["end_frames"],
        gt_labels=res["end_labels"],
        clip_probs=res["clip_probs"],
        onset_frame=onset_frame,
        out_avi_path=avi_path,
        out_contact_png_path=contact_path,
        fps=8.0,
    )
    plot_demo_risk_timeline(res, onset_frame, timeline_path)

    summary = {
        "mode": "SYNTHETIC_CROWD_TRANSITION_DEMO",
        "num_raw_frames": len(frames),
        "onset_frame": onset_frame,
        "num_evaluated_clips": res["num_clips"],
        "min_risk_prob": round(float(min(res["clip_probs"])), 4),
        "max_risk_prob": round(float(max(res["clip_probs"])), 4),
        "mean_pred_head_count": round(float(np.mean(res["mean_counts"])), 2),
        "lead_time": res["lead_time"],
        "final_features_mean": res["final_features_mean"],
        "outputs": {
            "heatmap_contact_sheet": str(contact_path.relative_to(REPO_ROOT)),
            "risk_timeline": str(timeline_path.relative_to(REPO_ROOT)),
            "heatmap_video": str(avi_path.relative_to(REPO_ROOT)),
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "demo_inference.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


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
        gt_labels=result["end_labels"],
        clip_probs=result["clip_probs"],
        onset_frame=None,
        out_avi_path=FIG_DIR / f"infer_{stem}_overlay.avi",
        out_contact_png_path=FIG_DIR / f"infer_{stem}_contact_sheet.png",
        fps=min(fps, 15.0),
    )
    print(
        f"[infer] Video '{video_path.name}': {result['num_clips']} clips | "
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
    heat_u8 = np.uint8(255 * cv2.resize(region_map, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC))
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended_rgb = cv2.addWeighted(rgb_orig, 0.62, heat_rgb, 0.38, 0)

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
        f"7x7 Regional Risk Overlay\nStampede Prob = {result['clip_probs'][-1]:.4f} | Max Region = {float(region_map.max()):.3f}",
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
    parser = argparse.ArgumentParser(description="Hybrid Stampede Detection Inference & Demo")
    parser.add_argument("--video", type=Path, default=None, help="Path to input video file (.avi/.mp4)")
    parser.add_argument("--image", type=Path, default=None, help="Path to single crowd image (.jpg/.png)")
    parser.add_argument("--demo", action="store_true", help="Run self-contained synthetic crowd transition demo")
    args = parser.parse_args()

    if args.demo or (args.video is None and args.image is None):
        summary = run_demo()
        print("[demo] Completed synthetic crowd transition inference:")
        print(json.dumps(summary, indent=2))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, density_model, main_model, _ = load_config_and_models(device)

    if args.video is not None:
        _run_video_file_inference(args.video, cfg, density_model, main_model, device)
    elif args.image is not None:
        _run_single_image_inference(args.image, cfg, density_model, main_model, device)


if __name__ == "__main__":
    main()
