"""End-to-end stress test for the 3-class hybrid stampede detection architecture.

Runs untrained held-out test images, perturbation variants, batch throughput checks,
and multi-grid gradient checks through the full pipeline.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch

from src.density import infer_video_density_maps
from src.features import FEATURE_NAMES, NUM_REGION_FEATURES, extract_clip_region_features
from src.flow import compute_farneback_flow, flow_to_mag_sincos
from src.infer import load_config_and_models
from src.models import HybridStampedeModel

RAW_TEST_DIR = REPO_ROOT / "data" / "raw" / "test"
SEVERITY_CLASSES = ("normal", "moderate", "extreme")


def make_stress_variants(label: str, image_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Build original, low-light, noisy-blurred, and horizontally flipped variants."""
    rng = np.random.default_rng(42)
    low_light = np.clip(image_bgr.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    noise = rng.normal(0.0, 18.0, size=image_bgr.shape)
    noisy_blur = cv2.GaussianBlur(
        np.clip(image_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8), (5, 5), 1.2
    )
    flipped = cv2.flip(image_bgr, 1)
    return [
        (f"{label} [original]", image_bgr),
        (f"{label} [low_light_35%]", low_light),
        (f"{label} [noisy_blur]", noisy_blur),
        (f"{label} [h_flipped]", flipped),
    ]


class ArchitectureStressRunner:
    """Runs untrained images through the full density, flow, feature, and ViT-Hybrid pipeline."""

    def __init__(
        self,
        density_model: torch.nn.Module,
        hybrid_model: torch.nn.Module,
        device: torch.device,
        image_size: int = 84,
        clip_length: int = 16,
        grid_size: int = 7,
    ) -> None:
        self.density_model = density_model
        self.hybrid_model = hybrid_model
        self.device = device
        self.image_size = image_size
        self.clip_length = clip_length
        self.grid_size = grid_size

    def evaluate_image(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Run one image through every pipeline stage and assert output invariants."""
        start_time = time.perf_counter()
        resized = cv2.resize(image_bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        density_map = infer_video_density_maps(
            self.density_model, resized[None, ...], out_size=(self.image_size, self.image_size), device=self.device
        )[0]
        assert np.isfinite(density_map).all(), "Density map contains NaN/Inf"
        assert float(density_map.min()) >= 0.0, "Density map has negative values"

        optical_flow = compute_farneback_flow(gray, gray)
        flow_channels = flow_to_mag_sincos(optical_flow)
        assert np.isfinite(flow_channels).all(), "Flow encoding contains NaN/Inf"

        visual_frame = np.concatenate([flow_channels, density_map[..., None]], axis=-1).transpose(2, 0, 1)
        flow_sequence = np.repeat(optical_flow[None, ...], self.clip_length, axis=0)
        density_sequence = np.repeat(density_map[None, ...], self.clip_length, axis=0)
        visual_sequence = np.repeat(visual_frame[None, ...], self.clip_length, axis=0)

        region_features = extract_clip_region_features(flow_sequence, density_sequence, grid_size=self.grid_size)
        assert region_features.shape == (self.clip_length, self.grid_size, self.grid_size, NUM_REGION_FEATURES)
        assert np.isfinite(region_features).all(), "Region features contain NaN/Inf"

        visual_tensor = torch.from_numpy(visual_sequence).unsqueeze(0).float().to(self.device)
        feature_tensor = torch.from_numpy(region_features).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            outputs = self.hybrid_model(visual_tensor, feature_tensor, return_clustering_maps=True)

        logits = outputs["clip_logits"]
        region_probs = outputs["region_probs"]
        cluster_map = outputs["cluster_attn_map"]

        assert logits.shape == (1, 3) and torch.isfinite(logits).all()
        assert region_probs.shape == (1, self.grid_size, self.grid_size)
        assert torch.all((region_probs >= 0.0) & (region_probs <= 1.0))
        num_regions = self.grid_size * self.grid_size
        assert cluster_map.shape == (1, self.clip_length, num_regions, num_regions)
        row_sums = cluster_map.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4), "ViT attention rows do not sum to 1"

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        class_probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        mean_features = np.mean(region_features[-1], axis=(0, 1))

        return {
            "head_count": float(density_map.sum()),
            "class_probs": class_probs.tolist(),
            "pred_class": SEVERITY_CLASSES[int(np.argmax(class_probs))],
            "mean_region_risk": float(region_probs.mean().item()),
            "max_region_risk": float(region_probs.max().item()),
            "vit_attn_peak": float(cluster_map[0, -1].max(dim=-1).values.mean().item()),
            "mean_density": float(mean_features[3]),
            "entropy": float(mean_features[5]),
            "latency_ms": elapsed_ms,
        }


def run_stress_test() -> None:
    print("=" * 78)
    print("  FULL ARCHITECTURE STRESS TEST (UNTRAINED SAMPLE IMAGES)")
    print("=" * 78)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, density_model, hybrid_model, _ = load_config_and_models(device)
    runner = ArchitectureStressRunner(density_model, hybrid_model, device)

    hybrid_params = sum(p.numel() for p in hybrid_model.parameters())
    density_params = sum(p.numel() for p in density_model.parameters())
    print(f"  Device:            {device}")
    print(f"  Hybrid Parameters: {hybrid_params:,} (loaded from checkpoints/severity_3class_hybrid.pt)")
    print(f"  Density Params:    {density_params:,} (loaded from checkpoints/density_regressor_all.pt)")
    print(f"  Physics Features:  {len(FEATURE_NAMES)} ({', '.join(FEATURE_NAMES)})")

    print("\n[1] UNTRAINED 60-PHOTO STRESS TEST (data/raw/test/{normal,moderate,extreme}/images, 20/class)")
    print("-" * 78)
    total_tested = 0

    for class_name in SEVERITY_CLASSES:
        image_dir = RAW_TEST_DIR / class_name / "images"
        image_paths = sorted(
            p for p in image_dir.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.lower().startswith("cuhk_mall_")
        )[:20]
        if not image_paths:
            raise FileNotFoundError(f"No untrained test images found in {image_dir}")

        class_results: list[dict[str, Any]] = []
        for idx, image_path in enumerate(image_paths):
            image_bgr = cv2.imread(str(image_path))
            if image_bgr is None:
                raise FileNotFoundError(f"Failed to load {image_path}")
            result = runner.evaluate_image(image_bgr)
            class_results.append(result)
            total_tested += 1
            if idx == 0:
                for _, variant_image in make_stress_variants(f"{class_name}/{image_path.name}", image_bgr)[1:]:
                    variant_result = runner.evaluate_image(variant_image)
                    total_tested += 1
                    assert np.isfinite(variant_result["head_count"]) and 0.0 <= variant_result["mean_region_risk"] <= 1.0

        mean_count = float(np.mean([r["head_count"] for r in class_results]))
        max_count = float(np.max([r["head_count"] for r in class_results]))
        mean_density = float(np.mean([r["mean_density"] for r in class_results]))
        mean_risk = float(np.mean([r["mean_region_risk"] for r in class_results]))
        mean_latency_ms = float(np.mean([r["latency_ms"] for r in class_results]))
        print(
            f"  PASS | {class_name.upper():8s} ({len(image_paths):2d} imgs + 3 perturbations) | "
            f"count_mean={mean_count:5.1f} (max={max_count:5.1f}) | dens={mean_density:.5f} | "
            f"risk={mean_risk:.4f} | {mean_latency_ms:5.1f} ms/img"
        )
    print(f"  Total untrained image runs passed: {total_tested} (0 NaN/Inf, 0 crashes)")

    print("\n[2] BATCH THROUGHPUT & MEMORY STRESS (B = 1, 4, 8 clips)")
    print("-" * 78)
    for batch_size in (1, 4, 8):
        visual_batch = torch.randn(batch_size, 16, 4, 84, 84, device=device)
        feature_batch = torch.randn(batch_size, 16, 7, 7, NUM_REGION_FEATURES, device=device)
        start_time = time.perf_counter()
        with torch.no_grad():
            batch_out = hybrid_model(visual_batch, feature_batch, return_clustering_maps=True)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        assert batch_out["clip_logits"].shape == (batch_size, 3)
        assert batch_out["region_probs"].shape == (batch_size, 7, 7)
        assert batch_out["cluster_attn_map"].shape == (batch_size, 16, 49, 49)
        print(
            f"  PASS | Batch={batch_size} | total={elapsed_ms:7.1f} ms | per_clip={elapsed_ms / batch_size:6.2f} ms "
            f"({1000.0 * batch_size / elapsed_ms:5.1f} clips/sec)"
        )

    print("\n[3] MULTI-GRID FORWARD + BACKWARD GRADIENT STRESS (G = 5, 7, 9)")
    print("-" * 78)
    for grid_size in (5, 7, 9):
        model = HybridStampedeModel(
            in_channels=4, grid_size=grid_size, token_dim=64, vit_depth=2, vit_heads=4, num_classes=3
        ).to(device)
        visual_grid = torch.randn(2, 16, 4, 84, 84, device=device)
        feature_grid = torch.randn(2, 16, grid_size, grid_size, NUM_REGION_FEATURES, device=device)
        grid_out = model(visual_grid, feature_grid, return_clustering_maps=True)
        (grid_out["clip_logits"].sum() + grid_out["region_logits"].sum()).backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        assert grad_norms and all(np.isfinite(val) for val in grad_norms)
        print(
            f"  PASS | Grid={grid_size}x{grid_size} ({grid_size * grid_size:2d} regions) | "
            f"cluster_map={list(grid_out['cluster_attn_map'].shape)} | "
            f"finite_grads={len(grad_norms)}/{sum(1 for _ in model.parameters())}"
        )

    print("=" * 78)
    print("[SUCCESS] All architecture stress tests passed with zero errors.")


if __name__ == "__main__":
    run_stress_test()
