"""Quick random photo checker on data/raw/test/{normal,moderate,extreme}/images/.

Samples random test photos, predicts each photo's crowd severity class, prints
Original vs. Predicted labels in the terminal, and displays a labeled photo grid.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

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

from src.datasets import FeatureNormalizer, extract_and_cache_severity_folders
from src.infer import load_config_and_models
from training_and_testing.metrics import PhotoSeverityAnalyzer, SEVERITY_CLASSES
from training_and_testing.train import PROC_DIR, RAW_DIR

if os.environ.get("HEADLESS_TEST") != "1":
    for backend_name in ("QtAgg", "TkAgg"):
        try:
            plt.switch_backend(backend_name)
            break
        except Exception:
            continue


def sample_test_photos(num_photos: int, rng: random.Random) -> list[tuple[str, Path]]:
    """Sample random photos balanced across normal, moderate, and extreme test folders."""
    by_class: dict[str, list[Path]] = {}
    for class_name in SEVERITY_CLASSES:
        image_dir = RAW_DIR / "test" / class_name / "images"
        paths = sorted(p for p in image_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not paths:
            raise FileNotFoundError(f"No test images found in {image_dir}")
        by_class[class_name] = paths

    per_class = max(1, num_photos // len(SEVERITY_CLASSES))
    remainder = max(0, num_photos - per_class * len(SEVERITY_CLASSES))
    chosen: list[tuple[str, Path]] = []
    for idx, class_name in enumerate(SEVERITY_CLASSES):
        take = min(per_class + (1 if idx < remainder else 0), len(by_class[class_name]))
        chosen.extend((class_name, path) for path in rng.sample(by_class[class_name], take))

    rng.shuffle(chosen)
    return chosen[:num_photos]


def predict_photo_class(
    analyzer: PhotoSeverityAnalyzer, cluster_model: dict, image_bgr: np.ndarray
) -> tuple[str, dict]:
    """Run one photo through the pipeline and map it to normal / moderate / extreme."""
    result = analyzer.analyze_photo(image_bgr)
    log_vec = result["cluster_vec"].copy()
    log_vec[:3] = np.log1p(np.maximum(log_vec[:3], 0.0))
    norm_vec = (log_vec - cluster_model["mean"]) / cluster_model["std"]
    cluster_id = int(np.argmin(np.linalg.norm(cluster_model["centroids_norm"] - norm_vec[None, :], axis=1)))
    return cluster_model["mapping"][cluster_id], result


def main() -> None:
    parser = argparse.ArgumentParser(description="Check random test photos: Original vs. Predicted class.")
    parser.add_argument("--num", type=int, default=6, help="Number of random test photos to check (default: 6).")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for repeatable selection.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, density_model, hybrid_model, _ = load_config_and_models(device)

    train_clips, _, _ = extract_and_cache_severity_folders(
        RAW_DIR, PROC_DIR / "train" / "normal" / "videos_features.npz", density_model, 84, 2, 16, 7, device
    )
    normalizer = FeatureNormalizer().fit(train_clips)
    analyzer = PhotoSeverityAnalyzer(density_model, hybrid_model, normalizer, device)
    cluster_model = analyzer.fit_severity_clusters()

    samples = sample_test_photos(args.num, rng)
    rows: list[tuple[str, str, str, float, np.ndarray]] = []
    correct = 0

    print("=" * 88)
    print(f"  RANDOM TEST PHOTO CHECK ({len(samples)} photos from data/raw/test/)")
    print("=" * 88)
    for idx, (orig_class, image_path) in enumerate(samples, start=1):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to load {image_path}")
        pred_class, result = predict_photo_class(analyzer, cluster_model, image_bgr)
        matched = pred_class == orig_class
        correct += int(matched)
        status = "MATCH" if matched else "MISS "
        print(
            f"  [{idx:2d}] {status} | Original: {orig_class.upper():8s} | Predicted: {pred_class.upper():8s} | "
            f"Count: {result['head_count']:6.1f} | {image_path.name}"
        )
        rows.append((image_path.name, orig_class, pred_class, result["head_count"], result["display_rgb"]))

    print("-" * 88)
    print(f"  Accuracy on {len(samples)} random test photos: {correct}/{len(samples)} ({100.0 * correct / len(samples):.1f}%)")
    print("=" * 88)

    cols = min(3, len(rows))
    grid_rows = math.ceil(len(rows) / cols)
    fig, axes = plt.subplots(grid_rows, cols, figsize=(5.2 * cols, 4.2 * grid_rows), dpi=130)
    axes_flat = [axes] if len(rows) == 1 else list(np.ravel(axes))

    for ax, (name, orig_class, pred_class, count, rgb) in zip(axes_flat, rows):
        border_color = "#2ecc71" if orig_class == pred_class else "#e74c3c"
        ax.imshow(rgb)
        ax.set_title(
            f"Original: {orig_class.upper()}  |  Predicted: {pred_class.upper()}\n"
            f"Est. Count: {count:.1f}  ({name})",
            fontsize=9.2,
            fontweight="bold",
            color=border_color,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3.0)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes_flat[len(rows):]:
        ax.axis("off")

    fig.suptitle(
        f"Random Test Photo Check ({correct}/{len(rows)} Correct)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()

    if os.environ.get("HEADLESS_TEST") != "1" and "agg" not in matplotlib.get_backend().lower():
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

