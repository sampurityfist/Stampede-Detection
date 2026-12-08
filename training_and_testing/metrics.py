"""Evaluation and results generator for the 3-class hybrid stampede detection model.

Writes essential outputs under results/:
  - metrics/        (training_metrics.json, testing_metrics.json, classification_report.txt)
  - graphs/         (training vs. validation accuracy and loss charts)
  - visualizations/ (confusion matrix, density maps, thermal risk heatmaps, severity separation plot)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn

from src.datasets import CrowdClipDataset, FeatureNormalizer, extract_and_cache_severity_folders
from src.density import evaluate_density_regressor, infer_video_density_maps
from src.features import FEATURE_NAMES, extract_clip_region_features
from src.flow import compute_farneback_flow, flow_to_mag_sincos
from src.infer import RESULTS_DIR, load_config_and_models
from src.visualize import generate_confusion_matrix, generate_graphs, generate_visualizations
from training_and_testing.train import PROC_DIR, RAW_DIR, predict_dataset

SEVERITY_CLASSES = ("normal", "moderate", "extreme")
SEVERITY_COLORS = {"normal": "#2ecc71", "moderate": "#f39c12", "extreme": "#e74c3c"}
TEST_PHOTOS = [
    ("normal", RAW_DIR / "test" / "normal" / "images" / "cuhk_mall_test_0801_count_31.jpg"),
    ("moderate", RAW_DIR / "test" / "moderate" / "images" / "shanghaitech_part_a_test_0037_count_195.jpg"),
    ("extreme", RAW_DIR / "test" / "extreme" / "images" / "shanghaitech_part_a_test_0002_count_1111.jpg"),
]

METRICS_DIR = RESULTS_DIR / "metrics"
GRAPHS_DIR = RESULTS_DIR / "graphs"
VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"


class PhotoSeverityAnalyzer:
    """Runs static photos through the trained clip pipeline and groups them into 3 severity tiers."""

    def __init__(
        self,
        density_model: torch.nn.Module,
        hybrid_model: torch.nn.Module,
        normalizer: FeatureNormalizer,
        device: torch.device,
    ) -> None:
        self.density_model = density_model
        self.hybrid_model = hybrid_model
        self.normalizer = normalizer
        self.device = device

    def analyze_photo(self, image_bgr: np.ndarray) -> dict[str, Any]:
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
            "raw_features": {name: float(mean_features[i]) for i, name in enumerate(FEATURE_NAMES)},
            "cluster_vec": np.array(
                [head_count, float(mean_features[3]), peak_density, float(np.mean(region_probs))], dtype=np.float64
            ),
        }

    def fit_severity_clusters(self, samples_per_class: int = 20) -> dict[str, Any]:
        rng = np.random.default_rng(42)
        feature_vectors: list[np.ndarray] = []
        for class_name in SEVERITY_CLASSES:
            with np.load(PROC_DIR / "test" / class_name / "images_counting.npz") as archive:
                images = archive["imgs"]
                indices = rng.choice(len(images), size=min(samples_per_class, len(images)), replace=False)
                for idx in indices:
                    rgb = images[idx].transpose(1, 2, 0)
                    rgb_u8 = (rgb * 255.0 if rgb.max() <= 1.0 else rgb).clip(0, 255).astype(np.uint8)
                    feature_vectors.append(self.analyze_photo(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))["cluster_vec"])

        raw_vectors = np.stack(feature_vectors, axis=0)
        log_vectors = raw_vectors.copy()
        log_vectors[:, :3] = np.log1p(np.maximum(log_vectors[:, :3], 0.0))
        mean, std = np.mean(log_vectors, axis=0), np.maximum(np.std(log_vectors, axis=0), 1e-6)
        norm_vectors = (log_vectors - mean) / std

        seed_indices = [int(np.argsort(norm_vectors[:, 0])[int(q * (len(norm_vectors) - 1))]) for q in (0.15, 0.50, 0.85)]
        centroids = norm_vectors[seed_indices].copy()
        for _ in range(50):
            assignments = np.argmin(np.linalg.norm(norm_vectors[:, None, :] - centroids[None, :, :], axis=-1), axis=1)
            updated = np.array(
                [np.mean(norm_vectors[assignments == k], axis=0) if np.any(assignments == k) else centroids[k] for k in range(3)]
            )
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


def run_show_metrics() -> None:
    for directory in (METRICS_DIR, GRAPHS_DIR, VISUALIZATIONS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, density_model, hybrid_model, _ = load_config_and_models(device)

    train_clips, val_clips, test_clips = extract_and_cache_severity_folders(
        RAW_DIR, PROC_DIR / "train" / "normal" / "videos_features.npz", density_model, 84, 2, 16, 7, device
    )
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
    class_precision = precision_score(test_labels, test_preds, average=None, labels=[0, 1, 2], zero_division=0)
    class_recall = recall_score(test_labels, test_preds, average=None, labels=[0, 1, 2], zero_division=0)
    class_f1 = f1_score(test_labels, test_preds, average=None, labels=[0, 1, 2], zero_division=0)
    conf_matrix = confusion_matrix(test_labels, test_preds, labels=[0, 1, 2])
    report_text = classification_report(test_labels, test_preds, target_names=list(SEVERITY_CLASSES), digits=4, zero_division=0)

    saved_train_path = METRICS_DIR / "training_metrics.json"
    saved_test_path = METRICS_DIR / "testing_metrics.json"
    saved_train = json.loads(saved_train_path.read_text(encoding="utf-8")) if saved_train_path.exists() else {}
    saved_test = json.loads(saved_test_path.read_text(encoding="utf-8")) if saved_test_path.exists() else {}

    density_test_metrics = saved_test.get("density_test_metrics") or saved_train.get("density_test_metrics")
    if not density_test_metrics:
        test_imgs, test_dmaps, test_counts = [], [], []
        for class_name in SEVERITY_CLASSES:
            with np.load(PROC_DIR / "test" / class_name / "images_counting.npz") as archive:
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
    test_metrics = {
        "test_clips": len(test_clips),
        "test_accuracy": round(test_acc, 4),
        "macro_precision": round(float(np.mean(class_precision)), 4),
        "macro_recall": round(float(np.mean(class_recall)), 4),
        "macro_f1": round(float(np.mean(class_f1)), 4),
        "per_class": {
            SEVERITY_CLASSES[i]: {
                "precision": round(float(class_precision[i]), 4),
                "recall": round(float(class_recall[i]), 4),
                "f1": round(float(class_f1[i]), 4),
            }
            for i in range(3)
        },
        "confusion_matrix": conf_matrix.tolist(),
        "density_test_metrics": density_test_metrics,
    }
    saved_train_path.write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
    saved_test_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    (METRICS_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")

    generate_graphs(saved_train.get("history", []), train_acc, val_acc, test_acc, val_loss_final, GRAPHS_DIR)
    generate_confusion_matrix(conf_matrix, VISUALIZATIONS_DIR)

    analyzer = PhotoSeverityAnalyzer(density_model, hybrid_model, normalizer, device)
    cluster_model = analyzer.fit_severity_clusters()
    photo_results: list[dict[str, Any]] = []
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
    print("  3-CLASS HYBRID RESULTS GENERATED IN results/")
    print("=" * 78)
    print(f"  Train Acc: {train_acc * 100:.2f}% | Val Acc: {val_acc * 100:.2f}% | Test Acc: {test_acc * 100:.2f}% | Macro-F1: {float(np.mean(class_f1)):.4f}")
    print("\n" + report_text)
    print("[SUCCESS] Essential metrics, graphs, confusion matrix, and visualizations saved.")


if __name__ == "__main__":
    run_show_metrics()
