import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn

from src.datasets import CrowdClipDataset, FeatureNormalizer, extract_and_cache_severity_folders
from src.density import evaluate_density_regressor, infer_video_density_maps
from src.features import FEATURE_NAMES, extract_clip_region_features
from src.flow import compute_farneback_flow, flow_to_mag_sincos
from src.infer import RESULTS_DIR, blend_live_thermal_overlay, load_config_and_models
from training_and_testing.train import PROC_DIR, RAW_DIR, predict_dataset

SEVERITY_CLASSES = ("normal", "moderate", "extreme")
SEVERITY_COLORS = {"normal": "#2ecc71", "moderate": "#f1c40f", "extreme": "#e74c3c"}
TEST_PHOTOS = [
    ("normal", RAW_DIR / "CrowdDensity" / "test" / "cuhk_mall" / "cuhk_mall_test_0801_count_31.jpg"),
    ("moderate", RAW_DIR / "CrowdDensity" / "test" / "shanghaitech" / "shanghaitech_part_b_test_0005_count_82.jpg"),
    ("extreme", RAW_DIR / "CrowdDensity" / "test" / "shanghaitech" / "shanghaitech_part_a_test_0002_count_1111.jpg"),
]

METRICS_DIR = RESULTS_DIR / "metrics"
GRAPHS_DIR = RESULTS_DIR / "graphs"
VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"


def save_figure(fig, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_graphs(history, train_acc, val_acc, test_acc, val_loss_final, graphs_dir):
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
    ax.set_title("Training vs. Validation vs. Testing Accuracy (HybridStampedeModel)", fontweight="bold")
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


def generate_confusion_matrix(conf_matrix, visualizations_dir, warning_matrix=None):
    n_cls = int(conf_matrix.shape[0])
    labels = ["Normal", "Abnormal"] if n_cls == 2 else ["Normal", "Moderate", "Extreme"]
    if warning_matrix is not None and n_cls == 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.35]})
    else:
        fig, ax1 = plt.subplots(figsize=(5.5, 4.8), dpi=150)
        ax2 = None

    im1 = ax1.imshow(conf_matrix, cmap="Blues")
    ax1.set_xticks(list(range(n_cls)))
    ax1.set_yticks(list(range(n_cls)))
    ax1.set_xticklabels(labels)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Ground Truth")
    ax1.set_title(f"{n_cls}-Class Test Confusion Matrix", fontweight="bold")
    mid1 = conf_matrix.max() / 2.0 if conf_matrix.max() > 0 else 0.5
    for row in range(n_cls):
        for col in range(n_cls):
            color = "white" if conf_matrix[row, col] > mid1 else "black"
            ax1.text(col, row, f"{int(conf_matrix[row, col])}", ha="center", va="center", color=color, fontweight="bold", fontsize=11)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    if ax2 is not None and warning_matrix is not None:
        tier_labels = ["Normal\n(<0.35)", "Moderate\n(0.35-0.65)", "Extreme\n(>=0.65)"]
        im2 = ax2.imshow(warning_matrix, cmap="YlOrRd", aspect="auto")
        ax2.set_xticks([0, 1, 2])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(tier_labels)
        ax2.set_yticklabels(["Normal", "Abnormal"])
        ax2.set_xlabel("Predicted Warning Level")
        ax2.set_ylabel("Ground Truth")
        ax2.set_title("3-Level Warning Breakdown", fontweight="bold")
        mid2 = warning_matrix.max() / 2.0 if warning_matrix.max() > 0 else 0.5
        for row in range(2):
            for col in range(3):
                color = "white" if warning_matrix[row, col] > mid2 else "black"
                ax2.text(col, row, f"{int(warning_matrix[row, col])}", ha="center", va="center", color=color, fontweight="bold", fontsize=11)
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    save_figure(fig, visualizations_dir / "confusion_matrix.png")


def generate_visualizations(photo_results, cluster_model, visualizations_dir, severity_classes, severity_colors):
    _ = severity_classes
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    for ax, photo in zip(axes, photo_results):
        im = ax.imshow(photo["density_map"], cmap="inferno")
        ax.set_title(f"{photo['cluster_label'].upper()} | Pred Count={photo['head_count']:.1f}", fontweight="bold")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, visualizations_dir / "crowd_density_map.png")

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


class PhotoSeverityAnalyzer:
    def __init__(self, density_model, hybrid_model, normalizer, device):
        self.density_model = density_model
        self.hybrid_model = hybrid_model
        self.normalizer = normalizer
        self.device = device

    def analyze_photo(self, image_bgr):
        resized = cv2.resize(image_bgr, (84, 84), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        density_map = infer_video_density_maps(
            self.density_model, resized[None, ...], out_size=(84, 84), device=self.device
        )[0]
        optical_flow = compute_farneback_flow(gray, gray)
        flow_channels = flow_to_mag_sincos(optical_flow)
        visual_frame = np.concatenate([flow_channels, density_map[..., None]], axis=-1).transpose(2, 0, 1)

        flow_sequence = np.repeat(optical_flow[None, ...], 16, axis=0)
        density_sequence = np.repeat(density_map[None, ...], 16, axis=0)
        visual_sequence = np.repeat(visual_frame[None, ...], 16, axis=0)

        raw_features = extract_clip_region_features(flow_sequence, density_sequence, grid_size=7)
        norm_features = self.normalizer.transform_array(raw_features)

        with torch.no_grad():
            outputs = self.hybrid_model(
                torch.from_numpy(visual_sequence).unsqueeze(0).float().to(self.device),
                torch.from_numpy(norm_features).unsqueeze(0).float().to(self.device),
                return_clustering_maps=True,
            )
            class_probs = torch.softmax(outputs["clip_logits"], dim=-1)[0].cpu().numpy()
            region_probs = outputs["region_probs"][0].cpu().numpy()
            attention_map = outputs["cluster_attn_map"][0, -1].cpu().numpy()

        mean_features = np.mean(raw_features[-1], axis=(0, 1))
        peak_density = float(np.max(raw_features[-1, :, :, 3]))
        head_count = float(density_map.sum())
        display_rgb = cv2.cvtColor(cv2.resize(image_bgr, (400, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

        raw_feat_dict = {}
        for i, name in enumerate(FEATURE_NAMES):
            raw_feat_dict[name] = float(mean_features[i])

        return {
            "display_rgb": display_rgb,
            "density_map": density_map,
            "region_probs": region_probs,
            "head_count": head_count,
            "mean_density": float(mean_features[3]),
            "peak_density": peak_density,
            "mean_risk": float(np.mean(region_probs)),
            "vit_attn_peak": float(np.mean(np.max(attention_map, axis=-1))),
            "class_probs": class_probs,
            "raw_features": raw_feat_dict,
            "cluster_vec": np.array(
                [head_count, float(mean_features[3]), peak_density, float(np.mean(region_probs))], dtype=np.float64
            ),
        }

    def fit_severity_clusters(self, samples_per_class=20):
        rng = np.random.default_rng(42)
        buckets = {0: [], 1: [], 2: []}
        for npz_path in sorted((PROC_DIR / "CrowdDensity" / "test").glob("*.npz")):
            with np.load(npz_path) as archive:
                imgs, cnts = archive["imgs"], archive["counts"]
                for idx in range(len(cnts)):
                    if cnts[idx] < 50:
                        b = 0
                    elif cnts[idx] < 300:
                        b = 1
                    else:
                        b = 2
                    buckets[b].append(imgs[idx])

        feature_vectors = []
        for b in (0, 1, 2):
            pool = buckets[b]
            indices = rng.choice(len(pool), size=min(samples_per_class, len(pool)), replace=False)
            for idx in indices:
                rgb = pool[idx].transpose(1, 2, 0)
                if rgb.max() <= 1.0:
                    rgb = rgb * 255.0
                rgb_u8 = rgb.clip(0, 255).astype(np.uint8)
                feature_vectors.append(self.analyze_photo(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))["cluster_vec"])

        raw_vectors = np.stack(feature_vectors, axis=0)
        log_vectors = raw_vectors.copy()
        log_vectors[:, :3] = np.log1p(np.maximum(log_vectors[:, :3], 0.0))
        mean = np.mean(log_vectors, axis=0)
        std = np.maximum(np.std(log_vectors, axis=0), 1e-6)
        norm_vectors = (log_vectors - mean) / std

        # run 3-cluster k-means to separate low, medium, and high density photos
        sorted_idx = np.argsort(norm_vectors[:, 0])
        seed_indices = [int(sorted_idx[int(q * (len(norm_vectors) - 1))]) for q in (0.15, 0.50, 0.85)]
        centroids = norm_vectors[seed_indices].copy()
        for _ in range(50):
            assignments = np.argmin(np.linalg.norm(norm_vectors[:, None, :] - centroids[None, :, :], axis=-1), axis=1)
            updated = []
            for k in range(3):
                if np.any(assignments == k):
                    updated.append(np.mean(norm_vectors[assignments == k], axis=0))
                else:
                    updated.append(centroids[k])
            updated = np.array(updated)
            if np.allclose(updated, centroids, atol=1e-5):
                centroids = updated
                break
            centroids = updated

        raw_centroids = np.array([np.mean(raw_vectors[assignments == k], axis=0) for k in range(3)])
        order = np.argsort(raw_centroids[:, 0])
        remap = {int(old_id): int(new_id) for new_id, old_id in enumerate(order)}
        return {
            "mean": mean,
            "std": std,
            "centroids_norm": centroids[order],
            "centroids_raw": raw_centroids[order],
            "raw_vectors": raw_vectors,
            "assignments": np.array([remap[int(a)] for a in assignments]),
            "mapping": {i: SEVERITY_CLASSES[i] for i in range(3)},
        }


def run_show_metrics():
    for directory in (METRICS_DIR, GRAPHS_DIR, VISUALIZATIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, density_model, hybrid_model, _ = load_config_and_models(device)
    num_classes = int(cfg["model"].get("num_classes", 2))

    train_clips, val_clips, test_clips = extract_and_cache_severity_folders(
        RAW_DIR, PROC_DIR / "train" / "normal" / "videos_features.npz", density_model, 84, 2, 16, 7, device
    )
    if num_classes == 2:
        train_clips = [{**r, "label": int(r["binary_label"])} for r in train_clips]
        val_clips = [{**r, "label": int(r["binary_label"])} for r in val_clips]
        test_clips = [{**r, "label": int(r["binary_label"])} for r in test_clips]
    cls_names = ("normal", "abnormal") if num_classes == 2 else SEVERITY_CLASSES
    cls_indices = list(range(num_classes))

    normalizer = FeatureNormalizer().fit(train_clips)
    train_dataset = CrowdClipDataset(train_clips, normalizer, "per_region_spatiotemporal", augment=False, seed=42)
    val_dataset = CrowdClipDataset(val_clips, normalizer, "per_region_spatiotemporal", augment=False, seed=42)
    test_dataset = CrowdClipDataset(test_clips, normalizer, "per_region_spatiotemporal", augment=False, seed=42)

    train_pred = predict_dataset(hybrid_model, train_dataset, batch_size=32, device=device)
    val_pred = predict_dataset(hybrid_model, val_dataset, batch_size=32, device=device)
    test_pred = predict_dataset(hybrid_model, test_dataset, batch_size=32, device=device)

    ce_loss = nn.CrossEntropyLoss()
    train_loss_final = float(ce_loss(torch.from_numpy(train_pred["logits"]), torch.from_numpy(train_pred["labels"])).item())
    val_loss_final = float(ce_loss(torch.from_numpy(val_pred["logits"]), torch.from_numpy(val_pred["labels"])).item())

    train_labels, train_preds = train_pred["labels"], np.argmax(train_pred["probs"], axis=1)
    val_labels, val_preds = val_pred["labels"], np.argmax(val_pred["probs"], axis=1)
    test_labels, test_preds = test_pred["labels"], np.argmax(test_pred["probs"], axis=1)

    train_acc = float(accuracy_score(train_labels, train_preds))
    val_acc = float(accuracy_score(val_labels, val_preds))
    test_acc = float(accuracy_score(test_labels, test_preds))
    class_precision = precision_score(test_labels, test_preds, average=None, labels=cls_indices, zero_division=0)
    class_recall = recall_score(test_labels, test_preds, average=None, labels=cls_indices, zero_division=0)
    class_f1 = f1_score(test_labels, test_preds, average=None, labels=cls_indices, zero_division=0)
    conf_matrix = confusion_matrix(test_labels, test_preds, labels=cls_indices)
    roc_auc = round(float(roc_auc_score(test_labels, test_pred["probs"][:, 1])), 4) if num_classes == 2 else None
    report_text = classification_report(test_labels, test_preds, target_names=list(cls_names), digits=4, zero_division=0)

    saved_train_path = METRICS_DIR / "training_metrics.json"
    saved_test_path = METRICS_DIR / "testing_metrics.json"
    saved_train = json.loads(saved_train_path.read_text(encoding="utf-8")) if saved_train_path.exists() else {}
    saved_test = json.loads(saved_test_path.read_text(encoding="utf-8")) if saved_test_path.exists() else {}

    density_test_metrics = saved_test.get("density_test_metrics") or saved_train.get("density_test_metrics")
    if not density_test_metrics:
        test_imgs, test_dmaps, test_counts = [], [], []
        for npz_path in sorted((PROC_DIR / "CrowdDensity" / "test").glob("*.npz")):
            with np.load(npz_path) as archive:
                test_imgs.append(archive["imgs"].astype(np.float32) / 255.0)
                test_dmaps.append(archive["dmaps"].astype(np.float32))
                test_counts.append(archive["counts"].astype(np.float32))
        density_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.from_numpy(np.concatenate(test_imgs, axis=0)),
                torch.from_numpy(np.concatenate(test_dmaps, axis=0)),
                torch.from_numpy(np.concatenate(test_counts, axis=0)),
            ),
            batch_size=64,
            shuffle=False,
        )
        density_test_metrics = evaluate_density_regressor(density_model, density_loader, device)

    train_metrics = {
        "train_clips": len(train_clips),
        "val_clips": len(val_clips),
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "train_loss_eval": round(train_loss_final, 4),
        "val_loss_eval": round(val_loss_final, 4),
        "best_val_macro_f1": saved_train.get("best_val_macro_f1"),
        "history": saved_train.get("history", []),
    }
    per_class = {}
    for i in range(num_classes):
        per_class[cls_names[i]] = {
            "precision": round(float(class_precision[i]), 4),
            "recall": round(float(class_recall[i]), 4),
            "f1": round(float(class_f1[i]), 4),
        }
    test_metrics = {
        "test_clips": len(test_clips),
        "test_accuracy": round(test_acc, 4),
        "macro_precision": round(float(np.mean(class_precision)), 4),
        "macro_recall": round(float(np.mean(class_recall)), 4),
        "macro_f1": round(float(np.mean(class_f1)), 4),
        "roc_auc": roc_auc,
        "per_class": per_class,
        "confusion_matrix": conf_matrix.tolist(),
        "density_test_metrics": density_test_metrics,
    }
    saved_train_path.write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
    saved_test_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    (METRICS_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")

    generate_graphs(saved_train.get("history", []), train_acc, val_acc, test_acc, val_loss_final, GRAPHS_DIR)
    warning_matrix = None
    if num_classes == 2:
        p_abn = test_pred["probs"][:, 1]
        tier_preds = np.where(p_abn < 0.35, 0, np.where(p_abn < 0.65, 1, 2))
        warning_matrix = np.zeros((2, 3), dtype=np.int64)
        for yt, tp in zip(test_labels, tier_preds):
            warning_matrix[int(yt), int(tp)] += 1
    generate_confusion_matrix(conf_matrix, VISUALIZATIONS_DIR, warning_matrix=warning_matrix)

    analyzer = PhotoSeverityAnalyzer(density_model, hybrid_model, normalizer, device)
    cluster_model = analyzer.fit_severity_clusters()
    photo_results = []
    for _, image_path in TEST_PHOTOS:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to load {image_path}")
        result = analyzer.analyze_photo(image_bgr)
        log_vec = result["cluster_vec"].copy()
        log_vec[:3] = np.log1p(np.maximum(log_vec[:3], 0.0))
        norm_vec = (log_vec - cluster_model["mean"]) / cluster_model["std"]
        cluster_id = int(np.argmin(np.linalg.norm(cluster_model["centroids_norm"] - norm_vec[None, :], axis=1)))
        result["cluster_id"] = cluster_id
        result["cluster_label"] = cluster_model["mapping"][cluster_id]
        photo_results.append(result)

    generate_visualizations(photo_results, cluster_model, VISUALIZATIONS_DIR, SEVERITY_CLASSES, SEVERITY_COLORS)

    print("=" * 78)
    print(f"  {num_classes}-CLASS HYBRID RESULTS GENERATED IN results/")
    print("=" * 78)
    auc_str = f" | ROC-AUC: {roc_auc:.4f}" if roc_auc is not None else ""
    print(f"  Train Acc: {train_acc * 100:.2f}% | Val Acc: {val_acc * 100:.2f}% | Test Acc: {test_acc * 100:.2f}% | Macro-F1: {float(np.mean(class_f1)):.4f}{auc_str}")
    print("\n" + report_text)
    print("[SUCCESS] Essential metrics, graphs, confusion matrix, and visualizations saved.")


if __name__ == "__main__":
    run_show_metrics()
