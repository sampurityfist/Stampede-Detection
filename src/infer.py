import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.datasets import FeatureNormalizer
from src.density import ScratchDensityRegressor, infer_video_density_maps
from src.features import FEATURE_NAMES, extract_clip_region_features
from src.flow import compute_clip_flow_sequence, flow_to_mag_sincos
from src.models import HybridStampedeModel

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CKPT_DIR = REPO_ROOT / "checkpoints"
FIG_DIR = RESULTS_DIR / "figures"
SEVERITY_CLASSES = ("normal", "moderate", "extreme")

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


def _risk_to_warning_label(risk_val):
    if risk_val < 0.35:
        return "normal"
    if risk_val < 0.65:
        return "moderate"
    return "extreme"


def blend_live_thermal_overlay(frame_bgr, region_map, density_map=None, peak_ref=None):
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
    frame_bgr,
    region_map,
    frame_idx,
    gt_label,
    pred_label,
    clip_prob,
    onset_frame,
    display_width,
    display_height,
    needs_resize,
    density_map=None,
):
    if needs_resize:
        display_frame = cv2.resize(frame_bgr, (display_width, display_height), interpolation=cv2.INTER_CUBIC)
    else:
        display_frame = frame_bgr.copy()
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
    if pred_label == "extreme" or (pred_label is None and clip_prob >= 0.65):
        text_color = (80, 90, 255)    # red
    elif pred_label == "moderate" or (pred_label is None and clip_prob >= 0.35):
        text_color = (0, 235, 255)    # yellow
    else:
        text_color = (120, 240, 120)  # green
    cv2.putText(blended, status_text, (8, display_height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA)
    return blended


def render_risk_heatmap_overlays(
    frames_bgr,
    region_maps,
    frame_indices,
    gt_labels,
    clip_probs,
    onset_frame,
    out_avi_path,
    out_contact_png_path,
    fps=10.0,
    pred_labels=None,
    density_maps=None,
):
    out_avi_path.parent.mkdir(parents=True, exist_ok=True)
    out_contact_png_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_bgr:
        return

    src_height, src_width = frames_bgr[0].shape[:2]
    upscale = max(1, int(np.ceil(320 / max(src_width, 1))))
    display_width, display_height = src_width * upscale, src_height * upscale
    writer = cv2.VideoWriter(str(out_avi_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (display_width, display_height))

    overlaid_rgb_frames = []
    for idx in range(len(frames_bgr)):
        gt_val = gt_labels[idx] if gt_labels is not None else None
        pred_val = pred_labels[idx] if pred_labels is not None else None
        dmap_val = density_maps[idx] if density_maps is not None else None
        blended_bgr = _compose_heatmap_overlay_frame(
            frame_bgr=frames_bgr[idx],
            region_map=region_maps[idx],
            frame_idx=frame_indices[idx],
            gt_label=gt_val,
            pred_label=pred_val,
            clip_prob=clip_probs[idx],
            onset_frame=onset_frame,
            display_width=display_width,
            display_height=display_height,
            needs_resize=upscale > 1,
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


def _load_hybrid_checkpoint(model_cfg, checkpoint_path, device):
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


def load_config_and_models(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    model_cfg = cfg["model"]

    density_ckpt = CKPT_DIR / "density_regressor_all.pt"
    main_ckpt = CKPT_DIR / "severity_3class_hybrid.pt"

    if not density_ckpt.exists() or not main_ckpt.exists():
        raise FileNotFoundError(
            f"Missing trained checkpoints in {CKPT_DIR}. Expected density_regressor_all.pt and severity_3class_hybrid.pt."
        )

    density_model = ScratchDensityRegressor(base_channels=32).to(device)
    density_model.load_state_dict(torch.load(density_ckpt, map_location=device, weights_only=True))
    density_model.eval()

    main_model = _load_hybrid_checkpoint(model_cfg, main_ckpt, device)
    return cfg, density_model, main_model, None


def _sample_video_frames(frames_bgr, img_size, stride, clip_len, crop_top, is_umn3, is_mall, frame_labels):
    sampled_bgr = []
    sampled_gray = []
    sampled_indices = []
    sampled_labels = []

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
    frames_bgr,
    cfg,
    density_model,
    hybrid_model,
    frame_labels=None,
    fps=30.0,
    is_umn3=False,
    is_mall=False,
    device=None,
):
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

    # fit normalizer on the first part of the video
    norm_end = max(clip_len, min(num_sampled, num_sampled // 3))
    normalizer = FeatureNormalizer().fit([{"region_features": reg_feats_full[:norm_end]}])

    enc_flow = flow_to_mag_sincos(flows) if flow_mode == "mag_sincos" else flows.copy()
    visual_all = np.concatenate([enc_flow, dmaps[..., None]], axis=-1).transpose(0, 3, 1, 2)

    clip_probs = []
    class_probs_list = []
    pred_classes = []
    region_maps = []
    end_frames = []
    end_labels = []
    end_bgr = []
    end_dmaps = []
    attn_peaks = []
    mean_speeds = []
    mean_entropies = []
    mean_pressures = []
    mean_counts = []

    for start in range(0, max(1, num_sampled - clip_len + 1), clip_step):
        end = start + clip_len
        if end > num_sampled:
            break
        vis_clip = torch.from_numpy(visual_all[start:end]).unsqueeze(0).float().to(device)
        feat_clip = torch.from_numpy(normalizer.transform_array(reg_feats_full[start:end])).unsqueeze(0).float().to(device)
        with torch.no_grad():
            out = hybrid_model(vis_clip, feat_clip, return_clustering_maps=True)
            probs = torch.softmax(out["clip_logits"], dim=-1)[0].cpu().numpy()
            region_map = out["region_probs"][0].cpu().numpy()
            attn = out["cluster_attn_map"][0, -1].cpu().numpy()

        end_idx = end - 1
        abnormal_risk = float(1.0 - probs[0]) if len(probs) >= 3 else float(probs[1])
        clip_probs.append(abnormal_risk)
        class_probs_list.append([round(float(p), 4) for p in probs])
        if len(probs) == 3:
            pred_classes.append(SEVERITY_CLASSES[int(np.argmax(probs))])
        else:
            pred_classes.append(_risk_to_warning_label(abnormal_risk))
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

    # smooth predictions over 3 neighboring clips to reduce flicker
    n_clips = len(class_probs_list)
    if n_clips >= 2:
        probs_arr = np.array(class_probs_list, dtype=np.float64)
        reg_arr = np.stack(region_maps, axis=0)
        smoothed_probs = []
        smoothed_risks = []
        smoothed_classes = []
        smoothed_regions = []
        for k in range(n_clips):
            lo, hi = max(0, k - 1), min(n_clips, k + 2)
            p_avg = np.mean(probs_arr[lo:hi], axis=0)
            smoothed_probs.append([round(float(p), 4) for p in p_avg])
            risk_val = float(1.0 - p_avg[0]) if len(p_avg) >= 3 else float(p_avg[1])
            smoothed_risks.append(risk_val)
            if len(p_avg) == 3:
                smoothed_classes.append(SEVERITY_CLASSES[int(np.argmax(p_avg))])
            else:
                smoothed_classes.append(_risk_to_warning_label(risk_val))
            smoothed_regions.append(np.mean(reg_arr[lo:hi], axis=0).astype(np.float32))
        class_probs_list = smoothed_probs
        clip_probs = smoothed_risks
        pred_classes = smoothed_classes
        region_maps = smoothed_regions

    if class_probs_list:
        mean_class_probs = np.mean(np.array(class_probs_list, dtype=np.float64), axis=0)
    else:
        mean_class_probs = np.zeros(3)

    if len(mean_class_probs) == 3:
        overall_class = SEVERITY_CLASSES[int(np.argmax(mean_class_probs))]
    else:
        max_r = float(max(clip_probs)) if clip_probs else 0.0
        overall_class = _risk_to_warning_label(max_r)

    mean_probs_dict = {}
    for i in range(len(mean_class_probs)):
        if i == 0:
            key = "normal"
        elif len(mean_class_probs) == 2:
            key = "abnormal"
        else:
            key = SEVERITY_CLASSES[i]
        mean_probs_dict[key] = round(float(mean_class_probs[i]), 4)

    final_feats = {}
    for idx, name in enumerate(FEATURE_NAMES):
        final_feats[name] = round(float(np.mean(reg_feats_full[-1, :, :, idx])), 5)

    return {
        "num_clips": len(clip_probs),
        "end_frames": end_frames,
        "end_labels": end_labels,
        "clip_probs": clip_probs,
        "class_probs": class_probs_list,
        "pred_classes": pred_classes,
        "overall_pred_class": overall_class,
        "mean_class_probs": mean_probs_dict,
        "region_maps": region_maps,
        "end_bgr": end_bgr,
        "end_density_maps": end_dmaps,
        "attn_peaks": attn_peaks,
        "mean_speeds": mean_speeds,
        "mean_entropies": mean_entropies,
        "mean_pressures": mean_pressures,
        "mean_counts": mean_counts,
        "lead_time": {"has_clear_onset": False},
        "final_features_mean": final_feats,
    }


def _run_video_file_inference(video_path, cfg, density_model, main_model, device):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frames = []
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


def _run_single_image_inference(image_path, cfg, density_model, main_model, device):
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


def main():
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
