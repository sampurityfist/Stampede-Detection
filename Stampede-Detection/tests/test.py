"""Full end-to-end evaluation and 3-photo cluster classification script.

Runs:
1. Trained HybridStampedeModel evaluation on the full UMN-3Scenes test split.
2. All binary & lead-time metrics + 3-seed benchmark summary from main_experiments.json.
3. Saves and displays:
   - results/figures/test_evaluation_metrics.png (model metrics + teacher/test comparison)
   - results/figures/photo_cluster_analysis.png (3-photo cluster analysis with distinct colors)
4. 3-photo classification (normal, moderate, extreme) through the exact trained pipeline
   with 3-cluster K-means analysis, ViT attention clustering stats, and full parameter dump.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import matplotlib

if os.environ.get("HEADLESS_TEST") == "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.datasets import (
    UMN_3SCENES_SUBCLIPS,
    CrowdClipDataset,
    FeatureNormalizer,
    build_clips_from_subclips,
    extract_and_cache_subclips,
)
from src.density import ScratchDensityRegressor, infer_video_density_maps
from src.evaluate import (
    compute_classification_metrics,
    summarize_lead_times,
)
from src.features import FEATURE_NAMES, extract_clip_region_features
from src.flow import compute_farneback_flow, flow_to_mag_sincos
from src.train import (
    CKPT_DIR,
    FIG_DIR,
    PROC_DIR,
    RAW_DIR,
    RESULTS_DIR,
    build_model,
    build_video_lead_records,
    load_or_train_density_model,
    predict_dataset,
    select_optimal_threshold_on_val,
)

# src.train imports src.visualize which sets Agg; restore interactive backend for display
if os.environ.get("HEADLESS_TEST") != "1":
    for _backend in ("QtAgg", "TkAgg"):
        try:
            plt.switch_backend(_backend)
            break
        except Exception:
            continue

# Cluster colors for 3-level severity classification
CLUSTER_LABELS = ("normal", "moderate", "extreme")
CLUSTER_COLORS = {
    "normal": "#2ecc71",    # Green
    "moderate": "#f39c12",  # Orange
    "extreme": "#e74c3c",   # Red
}

TEST_PHOTOS = [
    ("normal", RAW_DIR / "normal" / "images" / "cuhk_mall_test_0801_count_31.jpg"),
    ("moderate", RAW_DIR / "moderate" / "images" / "shanghaitech_part_a_test_0037_count_195.jpg"),
    ("extreme", RAW_DIR / "extreme" / "images" / "shanghaitech_part_a_test_0002_count_1111.jpg"),
]


def load_trained_models(device: torch.device) -> tuple[ScratchDensityRegressor, Any, dict[str, Any], dict[str, Any]]:
    """Load the existing trained density regressor and hybrid stampede model checkpoints."""
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    model_cfg = cfg["model"].copy()

    ckpt_path = CKPT_DIR / "main_hybrid_seed42.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Trained model checkpoint not found at {ckpt_path}. Run `python -m src.train --stage main` first."
        )

    density_model, _ = load_or_train_density_model(device)
    hybrid_model = build_model("hybrid", model_cfg, device)
    hybrid_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    hybrid_model.eval()
    return density_model, hybrid_model, cfg, model_cfg


def run_single_image_through_pipeline(
    bgr_img: np.ndarray,
    density_model: ScratchDensityRegressor,
    hybrid_model: Any,
    normalizer: FeatureNormalizer,
    device: torch.device,
    clip_len: int = 16,
    img_size: int = 84,
    grid_size: int = 7,
) -> dict[str, Any]:
    """Process a single BGR photo through the exact trained density + flow + feature + ViT-Hybrid pipeline."""
    resized_bgr = cv2.resize(bgr_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)

    # 1. ScratchDensityRegressor inference (same as video preprocessing)
    dmap = infer_video_density_maps(
        density_model, np.expand_dims(resized_bgr, axis=0), out_size=(img_size, img_size), device=device
    )[0]
    pred_head_count = float(dmap.sum())

    # 2. Optical flow on static frame (zero displacement baseline) + mag/sin/cos encoding
    flow_2ch = compute_farneback_flow(gray, gray)
    flow_3ch = flow_to_mag_sincos(flow_2ch)
    vis_frame = np.concatenate([flow_3ch, dmap[..., None]], axis=-1).transpose(2, 0, 1)  # (4, H, W)

    # Replicate frame across T=16 temporal window so it matches the trained clip tensor shape
    flows_seq = np.repeat(flow_2ch[None, ...], clip_len, axis=0)
    dmaps_seq = np.repeat(dmap[None, ...], clip_len, axis=0)
    vis_seq = np.repeat(vis_frame[None, ...], clip_len, axis=0)

    # 3. Extract the 12 per-region spatio-temporal crowd dynamics parameters
    raw_reg_feats = extract_clip_region_features(flows_seq, dmaps_seq, grid_size=grid_size)  # (T, G, G, 12)
    norm_reg_feats = normalizer.transform_array(raw_reg_feats)

    vis_t = torch.from_numpy(vis_seq).unsqueeze(0).float().to(device)
    feats_t = torch.from_numpy(norm_reg_feats).unsqueeze(0).float().to(device)

    # 4. Forward pass through HybridStampedeModel with ViT attention clustering map
    with torch.no_grad():
        out = hybrid_model(vis_t, feats_t, return_clustering_maps=True)
        clip_probs = torch.softmax(out["clip_logits"], dim=-1)[0].cpu().numpy()
        region_probs = out["region_probs"][0].cpu().numpy()  # (G, G)
        cluster_attn = out["cluster_attn_map"][0, -1].cpu().numpy()  # (49, 49) last frame

    # Attention concentration: mean max attention weight received per token
    vit_attn_peak = float(np.mean(np.max(cluster_attn, axis=-1)))
    mean_feats_per_dim = np.mean(raw_reg_feats[-1], axis=(0, 1))  # (12,)
    max_region_density = float(np.max(raw_reg_feats[-1, :, :, 3]))

    # High-res copy for crisp visualization (model still receives exact 84x84 pipeline input)
    display_rgb = cv2.cvtColor(cv2.resize(bgr_img, (400, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    return {
        "resized_rgb": cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB),
        "display_rgb": display_rgb,
        "density_map": dmap,
        "pred_head_count": pred_head_count,
        "mean_region_density": float(mean_feats_per_dim[3]),
        "max_region_density": max_region_density,
        "mean_region_risk": float(np.mean(region_probs)),
        "max_region_risk": float(np.max(region_probs)),
        "stampede_prob": float(clip_probs[1]),
        "vit_attn_peak": vit_attn_peak,
        "region_probs": region_probs,
        "raw_features_mean": {name: float(mean_feats_per_dim[i]) for i, name in enumerate(FEATURE_NAMES)},
        "cluster_vector": np.array(
            [pred_head_count, float(mean_feats_per_dim[3]), max_region_density, float(np.mean(region_probs))],
            dtype=np.float64,
        ),
    }


def fit_3class_clusters(
    density_model: ScratchDensityRegressor,
    hybrid_model: Any,
    normalizer: FeatureNormalizer,
    device: torch.device,
    samples_per_class: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a deterministic 3-cluster K-means model on processed normal/moderate/extreme samples."""
    rng = np.random.default_rng(seed)
    ref_vectors: list[np.ndarray] = []
    ref_gt_labels: list[str] = []

    for cls_name in CLUSTER_LABELS:
        npz_path = PROC_DIR / cls_name / "images_counting.npz"
        with np.load(npz_path) as z:
            imgs = z["imgs"]  # (N, 3, 112, 112) RGB float/uint8
            idx = rng.choice(len(imgs), size=min(samples_per_class, len(imgs)), replace=False)
            for i in idx:
                rgb = imgs[i].transpose(1, 2, 0)
                if rgb.max() <= 1.0:
                    rgb = (rgb * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    rgb = rgb.clip(0, 255).astype(np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                res = run_single_image_through_pipeline(bgr, density_model, hybrid_model, normalizer, device)
                ref_vectors.append(res["cluster_vector"])
                ref_gt_labels.append(cls_name)

    x_raw = np.stack(ref_vectors, axis=0)
    # Log-scale head count & densities so K-means separates 30 vs 200 vs 1100 cleanly
    x_log = x_raw.copy()
    x_log[:, :3] = np.log1p(np.maximum(x_log[:, :3], 0.0))

    mu = np.mean(x_log, axis=0)
    sigma = np.maximum(np.std(x_log, axis=0), 1e-6)
    x_norm = (x_log - mu) / sigma

    # Deterministic 3-cluster K-means initialized at 15th, 50th, 85th density percentiles
    q_idx = [int(np.argsort(x_norm[:, 0])[int(q * (len(x_norm) - 1))]) for q in (0.15, 0.50, 0.85)]
    centroids = x_norm[q_idx].copy()

    for _ in range(50):
        dists = np.linalg.norm(x_norm[:, None, :] - centroids[None, :, :], axis=-1)
        assigns = np.argmin(dists, axis=1)
        new_centroids = centroids.copy()
        for k in range(3):
            mask = assigns == k
            if np.any(mask):
                new_centroids[k] = np.mean(x_norm[mask], axis=0)
        if np.allclose(new_centroids, centroids, atol=1e-5):
            centroids = new_centroids
            break
        centroids = new_centroids

    # Order clusters by ascending predicted head count centroid -> 0: normal, 1: moderate, 2: extreme
    raw_centroids = np.array([np.mean(x_raw[assigns == k], axis=0) for k in range(3)])
    order = np.argsort(raw_centroids[:, 0])
    remap = {int(old_k): int(new_k) for new_k, old_k in enumerate(order)}

    centroids = centroids[order]
    raw_centroids = raw_centroids[order]
    assigns = np.array([remap[int(a)] for a in assigns])

    return {
        "n_clusters": 3,
        "cluster_features": ["log1p(pred_head_count)", "log1p(mean_region_density)", "log1p(max_region_density)", "mean_region_risk"],
        "max_iter": 50,
        "seed": seed,
        "samples_per_class": samples_per_class,
        "mu": mu,
        "sigma": sigma,
        "centroids_norm": centroids,
        "centroids_raw": raw_centroids,
        "ref_x_raw": x_raw,
        "ref_assigns": assigns,
        "ref_gt_labels": ref_gt_labels,
        "cluster_to_label": {i: lbl for i, lbl in enumerate(CLUSTER_LABELS)},
    }


def classify_photo_cluster(cluster_model: dict[str, Any], vec_raw: np.ndarray) -> dict[str, Any]:
    """Assign a single photo to one of the 3 fitted clusters and map to normal/moderate/extreme."""
    x_log = vec_raw.copy()
    x_log[:3] = np.log1p(np.maximum(x_log[:3], 0.0))
    x_norm = (x_log - cluster_model["mu"]) / cluster_model["sigma"]
    dists = np.linalg.norm(cluster_model["centroids_norm"] - x_norm[None, :], axis=1)
    cid = int(np.argmin(dists))
    label = cluster_model["cluster_to_label"][cid]
    return {
        "cluster_id": cid,
        "label": label,
        "color": CLUSTER_COLORS[label],
        "distances": [round(float(d), 4) for d in dists],
    }


def plot_evaluation_dashboard(
    test_metrics: dict[str, Any],
    main_summary: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """Generate and save a 3-panel graph of model metrics and teacher/test benchmark comparison."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)

    # Panel 1: Trained Checkpoint Test Metrics
    ax1 = axes[0]
    m_names = ["Accuracy", "Precision", "Recall", "F1-Score", "1 - FAR"]
    m_vals = [
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1"],
        1.0 - test_metrics["false_alarm_rate"],
    ]
    colors1 = ["#2980b9", "#3498db", "#1abc9c", "#27ae60", "#8e44ad"]
    bars1 = ax1.bar(m_names, m_vals, color=colors1, edgecolor="black", alpha=0.9)
    ax1.set_ylim(0, 1.12)
    ax1.set_title("Trained Hybrid Model: Full Test Metrics", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Score (0.0 - 1.0)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.tick_params(axis="x", rotation=20)
    for b, v in zip(bars1, m_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

    # Panel 2: Confusion Matrix on Full Test Set
    ax2 = axes[1]
    cm = np.asarray(test_metrics["confusion_matrix"], dtype=int)
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_title(f"Test Confusion Matrix ({int(cm.sum())} Clips)", fontsize=11, fontweight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Normal (0)", "Stampede (1)"], fontsize=9)
    ax2.set_yticklabels(["Normal (0)", "Stampede (1)"], fontsize=9)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Ground Truth")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # Panel 3: Teacher Presentation & Test Results Comparison (Needs / Target vs Baseline vs Hybrid)
    ax3 = axes[2]
    categories = ["Accuracy", "F1-Score", "Low FAR\n(1 - FAR)"]
    x = np.arange(len(categories))
    w = 0.25

    teacher_target = [0.85, 0.80, 0.90]  # Expected classroom/surveillance requirement
    if main_summary and "umn_3scenes_subclip_split" in main_summary:
        b = main_summary["umn_3scenes_subclip_split"]["baseline_global"]
        base_vals = [b["accuracy_mean"], b["f1_mean"], 1.0 - b["false_alarm_rate_mean"]]
    else:
        base_vals = [0.6588, 0.3324, 1.0 - 0.3310]
    hybrid_vals = [test_metrics["accuracy"], test_metrics["f1"], 1.0 - test_metrics["false_alarm_rate"]]

    r1 = ax3.bar(x - w, teacher_target, w, label="Teacher Target (Goal)", color="#95a5a6", edgecolor="black")
    r2 = ax3.bar(x, base_vals, w, label="Global Baseline (3-Seed)", color="#e67e22", edgecolor="black")
    r3 = ax3.bar(x + w, hybrid_vals, w, label="Trained Hybrid (Test)", color="#27ae60", edgecolor="black")

    ax3.set_ylim(0, 1.15)
    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, fontsize=9)
    ax3.set_title("Teacher Goal vs. Baseline vs. Test Results", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Score")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    ax3.legend(fontsize=8, loc="lower right")
    for bars in (r1, r2, r3):
        for b in bars:
            v = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")


def plot_photo_clusters(
    photo_results: list[dict[str, Any]],
    cluster_model: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot the 3 classified photos with smooth Green/Orange/Red density-risk heatmaps,
    physics features below each photo, and the 3-color cluster scatter space.
    """
    from matplotlib.colors import LinearSegmentedColormap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Thermal Blue -> Cyan -> Green -> Yellow -> Orange -> Red colormap matching live density overlay style
    severity_cmap = LinearSegmentedColormap.from_list(
        "crowd_thermal",
        [(0.0, "#0a2472"), (0.22, "#00b4d8"), (0.45, "#2ecc71"), (0.65, "#f1c40f"), (0.82, "#f39c12"), (1.0, "#e74c3c")],
    )
    peak_ref = max(float(cluster_model["centroids_raw"][2, 2]) * 1.25, 0.028)

    fig = plt.figure(figsize=(15.5, 9.8), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.45, wspace=0.22)

    # Top Row: 3 High-Res Photos with smooth thermal heatmap overlay & physics features below
    for idx, pr in enumerate(photo_results):
        ax = fig.add_subplot(gs[0, idx])
        img_rgb = pr["display_rgb"]
        h, w = img_rgb.shape[:2]
        ax.imshow(img_rgb)

        # Combine per-pixel density map and 7x7 model region risk, then smooth for glowing thermal overlay
        dmap_up = cv2.resize(pr["density_map"], (w, h), interpolation=cv2.INTER_CUBIC)
        risk_up = cv2.resize(pr["region_probs"], (w, h), interpolation=cv2.INTER_CUBIC)
        severity_field = np.clip((dmap_up / peak_ref) * (0.55 + 2.4 * risk_up), 0.0, 1.0)
        severity_field = cv2.GaussianBlur(severity_field.astype(np.float32), (29, 29), sigmaX=9)

        # Subtle blue tint on empty areas, strong glowing green/yellow/red on crowd clusters
        alpha_map = np.clip(0.22 + 0.50 * severity_field, 0.22, 0.72)
        rgba_overlay = severity_cmap(severity_field)
        rgba_overlay[..., 3] = alpha_map
        ax.imshow(rgba_overlay)

        lbl = pr["cluster_assignment"]["label"]
        cid = pr["cluster_assignment"]["cluster_id"]
        color = pr["cluster_assignment"]["color"]
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(4.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"Photo {idx + 1}: {lbl.upper()} (Cluster {cid})\n"
            f"Count={pr['pred_head_count']:.1f} | Risk={pr['mean_region_risk']:.3f}",
            fontsize=10.5,
            fontweight="bold",
            color=color,
        )

        # Print physics features directly below each photo
        f = pr["raw_features_mean"]
        physics_text = (
            f"Density (rho): {f['density']:.5f} | Peak rho: {pr['max_region_density']:.5f}\n"
            f"Speed (s): {f['speed']:.5f} | Dir (theta): {f['direction']:.3f} rad\n"
            f"Div (div): {f['divergence']:.5f} | Entropy (H): {f['entropy']:.4f} bits\n"
            f"V_rel: {f['V_rel']:.5f} | ViT Attn Peak: {pr['vit_attn_peak']:.4f}\n"
            f"Temporal (da, drho, dH, dP, R_app): 0.000 (static photo)"
        )
        ax.text(
            0.5,
            -0.06,
            physics_text,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.8,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec=color, lw=1.5),
        )

    # Bottom Row: Cluster Scatter Plot (Predicted Head Count vs Mean Region Risk)
    ax_sc = fig.add_subplot(gs[1, :])
    x_raw = cluster_model["ref_x_raw"]
    assigns = cluster_model["ref_assigns"]

    for cid, lbl in enumerate(CLUSTER_LABELS):
        mask = assigns == cid
        ax_sc.scatter(
            x_raw[mask, 0],
            x_raw[mask, 3],
            c=CLUSTER_COLORS[lbl],
            label=f"Cluster {cid}: {lbl.upper()} (n={int(np.sum(mask))})",
            alpha=0.65,
            s=65,
            edgecolors="black",
            linewidth=0.6,
        )
        cx, cy = cluster_model["centroids_raw"][cid, 0], cluster_model["centroids_raw"][cid, 3]
        ax_sc.scatter(
            [cx], [cy], c=CLUSTER_COLORS[lbl], marker="X", s=220, edgecolors="black", linewidth=1.5,
            label=f"Centroid {cid} ({lbl})"
        )

    # Plot the 3 test photos as large Stars
    for idx, pr in enumerate(photo_results):
        lbl = pr["cluster_assignment"]["label"]
        color = pr["cluster_assignment"]["color"]
        px, py = pr["pred_head_count"], pr["mean_region_risk"]
        ax_sc.scatter([px], [py], c=color, marker="*", s=380, edgecolors="black", linewidth=1.5, zorder=5)
        ax_sc.annotate(
            f"Photo {idx + 1} ({lbl.upper()})",
            (px, py),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=1.5),
        )

    ax_sc.set_xscale("symlog", linthresh=10)
    ax_sc.set_title("3-Cluster Stampede Severity Analysis (Green=Normal, Orange=Moderate, Red=Extreme)", fontsize=11, fontweight="bold")
    ax_sc.set_xlabel("Predicted Crowd Head Count (Density Regressor Output, log scale)")
    ax_sc.set_ylabel("Mean Per-Region Risk Probability (Hybrid Model)")
    ax_sc.grid(True, linestyle="--", alpha=0.4)
    ax_sc.legend(ncol=3, fontsize=8.5, loc="upper left")

    fig.savefig(out_path, bbox_inches="tight")


def _has_real_dataset() -> bool:
    """Return True if raw or processed dataset files are present locally."""
    has_proc = all((PROC_DIR / c / "videos_features.npz").exists() for c in ("normal", "moderate", "extreme"))
    has_raw_imgs = all(p.exists() for _, p in TEST_PHOTOS)
    has_raw_vids = any(
        (RAW_DIR / c / "videos").exists() and any((RAW_DIR / c / "videos").glob("*"))
        for c in ("normal", "moderate", "extreme")
    )
    return (has_proc or has_raw_vids) and has_raw_imgs


def _run_demo_fallback(
    density_model: ScratchDensityRegressor,
    hybrid_model: Any,
    model_cfg: dict[str, Any],
) -> None:
    """Run checkpoint verification and synthetic demo when external benchmark files are absent."""
    from src.infer import run_demo

    print("=" * 78)
    print("  NOTE: EXTERNAL DATASET NOT PRESENT — RUNNING CHECKPOINT & DEMO VERIFICATION")
    print("=" * 78)
    print("  Raw/processed benchmark files (5.6 GB) are hosted externally (see data/README.md).")
    print("  Running trained checkpoint verification and self-contained synthetic demo...")
    demo_summary = run_demo()
    print("\n[1] TRAINED CHECKPOINTS VERIFIED")
    print("-" * 78)
    print(f"  HybridStampedeModel params:    {sum(p.numel() for p in hybrid_model.parameters()):,}")
    print(f"  ScratchDensityRegressor params:{sum(p.numel() for p in density_model.parameters()):,}")
    print(f"  Config (configs/default.yaml): {json.dumps(model_cfg)}")
    print("\n[2] SYNTHETIC CROWD-TRANSITION DEMO OUTPUT")
    print("-" * 78)
    print(json.dumps(demo_summary, indent=2))
    print("=" * 78)
    print("[SUCCESS] Checkpoint verification and synthetic demo inference complete.")


def _print_dataset_assumptions(model_cfg: dict[str, Any]) -> None:
    print("=" * 78)
    print("  NOTE: INPUT PHOTOS & CONTEXT ASSUMPTIONS")
    print("=" * 78)
    print("  - Input Photos Used (1 per severity class from data/raw/):")
    for gt_label, photo_path in TEST_PHOTOS:
        print(f"      * {gt_label:8s}: {photo_path.relative_to(REPO_ROOT)}")
    print("  - Assumptions:")
    print("      1. Trained artifact loaded: results/checkpoints/main_hybrid_seed42.pt")
    print(f"         (token_dim={model_cfg['token_dim']}, matching configs/default.yaml) +")
    print("         results/checkpoints/density_regressor.pt (no retraining performed).")
    print("      2. Static photos have no inter-frame motion; each photo is replicated")
    print("         across T=16 frames with Farneback zero-displacement flow and real")
    print("         ScratchDensityRegressor maps so it passes through the exact")
    print("         trained clip pipeline.")
    print("      3. Because the trained hybrid model is binary (Normal vs Abnormal),")
    print("         3-level classification (normal/moderate/extreme) is derived via a")
    print("         3-cluster K-means model fitted on pipeline outputs of 60 real")
    print("         images (20/class) from data/processed/*/images_counting.npz.")
    print("=" * 78)


def _evaluate_umn3_test_split(
    cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    density_model: ScratchDensityRegressor,
    hybrid_model: Any,
    main_summary: dict[str, Any] | None,
    device: torch.device,
) -> tuple[FeatureNormalizer, dict[str, Any], float]:
    """Rebuild UMN-3Scenes split, evaluate trained checkpoint on test set, and print metrics."""
    from sklearn.metrics import roc_auc_score

    data_cfg = cfg["data"]
    img_size = int(data_cfg.get("img_size", 84))
    stride = int(data_cfg.get("stride", 2))
    clip_len = int(data_cfg.get("clip_len", 16))
    train_step = int(data_cfg.get("train_clip_step", 8))
    eval_step = int(data_cfg.get("eval_clip_step", 4))
    crop_top = int(data_cfg.get("crop_top_banner_px", 42))
    grid_size = int(model_cfg.get("grid_size", 7))

    umn3_cache = extract_and_cache_subclips(
        UMN_3SCENES_SUBCLIPS,
        raw_dir=RAW_DIR,
        cache_path=PROC_DIR / "normal" / "videos_features.npz",
        density_model=density_model,
        img_size=img_size,
        frame_stride=stride,
        crop_top_banner_px=crop_top,
        device=device,
    )
    train_vids = ["umn_s1_c1", "umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c5", "umn_s3_c1", "umn_s3_c2"]
    val_vids = ["umn_s2_c4", "umn_s3_c3"]
    test_vids = ["umn_s1_c2", "umn_s2_c6"]

    train_records = build_clips_from_subclips(umn3_cache, train_vids, clip_len=clip_len, clip_step=train_step, grid_size=grid_size)
    val_records = build_clips_from_subclips(umn3_cache, val_vids, clip_len=clip_len, clip_step=train_step, grid_size=grid_size)
    test_records = build_clips_from_subclips(umn3_cache, test_vids, clip_len=clip_len, clip_step=eval_step, grid_size=grid_size)

    normalizer = FeatureNormalizer().fit(train_records)
    val_ds = CrowdClipDataset(val_records, normalizer, feature_mode="per_region_spatiotemporal", augment=False, seed=42)
    test_ds = CrowdClipDataset(test_records, normalizer, feature_mode="per_region_spatiotemporal", augment=False, seed=42)

    start_time = time.time()
    val_pred = predict_dataset(hybrid_model, val_ds, batch_size=32, device=device)
    opt_threshold = select_optimal_threshold_on_val(val_pred["labels"], val_pred["probs"][:, 1])
    test_pred = predict_dataset(hybrid_model, test_ds, batch_size=32, device=device)
    eval_seconds = time.time() - start_time

    y_true = test_pred["labels"]
    y_prob = test_pred["probs"][:, 1]
    y_pred = (y_prob >= opt_threshold).astype(np.int64)
    test_metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    lead_records = build_video_lead_records(test_pred, test_records)
    lead_summary = summarize_lead_times(lead_records, threshold=opt_threshold, fps=30.0)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None

    print("\n[1] FULL TEST DATA EVALUATION (UMN-3Scenes Test Split: 168 clips)")
    print("-" * 78)
    print(f"  Evaluation Time:         {eval_seconds:.2f}s ({eval_seconds / len(test_records) * 1000:.2f} ms/clip)")
    print(f"  Validation Threshold:    {opt_threshold:.4f}")
    print(f"  Accuracy:                {test_metrics['accuracy'] * 100:.2f}% ({test_metrics['accuracy']:.4f})")
    print(f"  Precision:               {test_metrics['precision']:.4f}")
    print(f"  Recall (Sensitivity):    {test_metrics['recall']:.4f}")
    print(f"  F1-Score:                {test_metrics['f1']:.4f}")
    print(f"  False-Alarm Rate (FAR):  {test_metrics['false_alarm_rate']:.4f}")
    if roc_auc is not None:
        print(f"  ROC-AUC:                 {roc_auc:.4f}")
    print(
        f"  Mean Region Risk Prob:   {float(np.mean(test_pred['region_probs'])):.4f} "
        f"(max={float(np.max(test_pred['region_probs'])):.4f})"
    )
    print(f"  Confusion Matrix (2x2):  {test_metrics['confusion_matrix']}  [[TN, FP], [FN, TP]]")
    print(f"  Mean Lead Time:          {lead_summary['mean_lead_frames']} frames ({lead_summary['mean_lead_seconds']}s)")
    if main_summary:
        u3_main = main_summary["umn_3scenes_subclip_split"]["main_per_region"]
        u3_base = main_summary["umn_3scenes_subclip_split"]["baseline_global"]
        print(
            f"  3-Seed Benchmark (Main): Acc={u3_main['accuracy_mean']:.4f}±{u3_main['accuracy_std']:.4f}, "
            f"F1={u3_main['f1_mean']:.4f}±{u3_main['f1_std']:.4f}, FAR={u3_main['false_alarm_rate_mean']:.4f}"
        )
        print(
            f"  3-Seed Benchmark (Base): Acc={u3_base['accuracy_mean']:.4f}±{u3_base['accuracy_std']:.4f}, "
            f"F1={u3_base['f1_mean']:.4f}±{u3_base['f1_std']:.4f}, FAR={u3_base['false_alarm_rate_mean']:.4f}"
        )
    return normalizer, test_metrics, opt_threshold


def _run_three_photo_cluster_analysis(
    density_model: ScratchDensityRegressor,
    hybrid_model: Any,
    normalizer: FeatureNormalizer,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit 3-class severity clusters and classify the three sample photos."""
    print("\n[2] THREE-PHOTO CLUSTER ANALYSIS (Normal=Green, Moderate=Orange, Extreme=Red)")
    print("-" * 78)
    cluster_model = fit_3class_clusters(density_model, hybrid_model, normalizer, device, samples_per_class=20, seed=42)
    print("  Cluster-to-Label Mapping (sorted by ascending density centroid):")
    for cid, label in cluster_model["cluster_to_label"].items():
        centroid_raw = cluster_model["centroids_raw"][cid]
        print(
            f"    Cluster {cid} -> {label.upper():8s} (Color={CLUSTER_COLORS[label]}) | "
            f"Centroid: head_count={centroid_raw[0]:.1f}, mean_dens={centroid_raw[1]:.5f}, "
            f"max_dens={centroid_raw[2]:.5f}, risk={centroid_raw[3]:.4f}"
        )

    photo_results: list[dict[str, Any]] = []
    for idx, (gt_label, photo_path) in enumerate(TEST_PHOTOS, start=1):
        bgr = cv2.imread(str(photo_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read test photo: {photo_path}")
        result = run_single_image_through_pipeline(bgr, density_model, hybrid_model, normalizer, device)
        assignment = classify_photo_cluster(cluster_model, result["cluster_vector"])
        result["cluster_assignment"] = assignment
        result["gt_label"] = gt_label
        result["path"] = str(photo_path.relative_to(REPO_ROOT))
        photo_results.append(result)

        pred_label = assignment["label"]
        cid = assignment["cluster_id"]
        print(f"\n  Photo {idx}: {result['path']} (Ground Truth: {gt_label.upper()})")
        print(f"    -> Assigned Cluster: Cluster {cid} -> Label: {pred_label.upper()} (Color: {assignment['color']})")
        print(f"    -> Centroid Distances [C0, C1, C2]: {assignment['distances']}")
        print(
            f"    -> Key Measurements: Predicted Head Count={result['pred_head_count']:.2f}, "
            f"Mean Region Density={result['mean_region_density']:.5f}, Peak Region Density={result['max_region_density']:.5f}, "
            f"Mean Region Risk={result['mean_region_risk']:.4f}, ViT Attention Peak={result['vit_attn_peak']:.4f}"
        )
        print(
            f"    -> Justification: Assigned to Cluster {cid} ({pred_label}) because its predicted crowd count "
            f"({result['pred_head_count']:.1f} heads) and peak regional density ({result['max_region_density']:.5f}) "
            f"are closest to Cluster {cid}'s centroid ({cluster_model['centroids_raw'][cid, 0]:.1f} heads) "
            f"with distance {assignment['distances'][cid]:.4f}."
        )
        print("    -> All 12 Extracted Region Features (frame-mean):")
        feat_str = ", ".join(f"{name}={val:.5f}" for name, val in result["raw_features_mean"].items())
        print(f"       {feat_str}")

    return cluster_model, photo_results


def run_full_evaluation() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    density_model, hybrid_model, cfg, model_cfg = load_trained_models(device)

    if not _has_real_dataset():
        _run_demo_fallback(density_model, hybrid_model, model_cfg)
        return

    _print_dataset_assumptions(model_cfg)
    main_summary_path = RESULTS_DIR / "main_experiments.json"
    main_summary = json.loads(main_summary_path.read_text(encoding="utf-8")) if main_summary_path.exists() else None

    normalizer, test_metrics, opt_threshold = _evaluate_umn3_test_split(
        cfg, model_cfg, density_model, hybrid_model, main_summary, device
    )
    cluster_model, photo_results = _run_three_photo_cluster_analysis(
        density_model, hybrid_model, normalizer, device
    )

    eval_fig_path = FIG_DIR / "test_evaluation_metrics.png"
    cluster_fig_path = FIG_DIR / "photo_cluster_analysis.png"
    plot_evaluation_dashboard(test_metrics, main_summary, eval_fig_path)
    plot_photo_clusters(photo_results, cluster_model, cluster_fig_path)
    print("\n[3] GRAPHS SAVED")
    print("-" * 78)
    print(f"  - Model Metrics & Teacher Comparison: {eval_fig_path}")
    print(f"  - 3-Photo Cluster Analysis Graph:     {cluster_fig_path}")

    total_params = sum(p.numel() for p in hybrid_model.parameters())
    print("\n[4] FULL PARAMETERS & CONFIGURATION LIST")
    print("-" * 78)
    print(f"  Model Hyperparameters:   {json.dumps(model_cfg)}")
    print(
        f"  Total Trainable Params:  {total_params:,} (HybridStampedeModel) + "
        f"{sum(p.numel() for p in density_model.parameters()):,} (DensityRegressor)"
    )
    print(f"  Feature Branch (12):     {list(FEATURE_NAMES)}")
    print(
        "  Preprocessing Settings:  img_size=84, frame_stride=2, clip_len=16, crop_top_banner_px=42, "
        "flow=Farneback(pyr=0.5, lvls=3, win=15, iter=3, poly_n=5, sigma=1.2), "
        "flow_encoding=mag_sincos, normalizer=TrainOnlyZScore"
    )
    print(
        f"  Clustering Parameters:   method=KMeans(3), features={cluster_model['cluster_features']}, "
        f"max_iter={cluster_model['max_iter']}, seed={cluster_model['seed']}, colors={CLUSTER_COLORS}"
    )
    print(
        f"  Classification Thresholds: binary_val_threshold={opt_threshold:.4f}, "
        f"cluster_mapping={cluster_model['cluster_to_label']}"
    )
    print("=" * 78)
    print("[SUCCESS] Full evaluation and 3-photo cluster analysis complete.")

    if os.environ.get("HEADLESS_TEST") != "1" and "agg" not in matplotlib.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    run_full_evaluation()
