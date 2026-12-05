"""Comprehensive architecture, physics-feature, pipeline, and checkpoint verification tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.datasets import (
    CrowdClipDataset,
    FeatureNormalizer,
    verify_no_split_leakage,
)
from src.density import ScratchDensityRegressor, points_to_density_map
from src.evaluate import (
    compute_classification_metrics,
    compute_video_lead_time,
    derive_weak_4class_labels,
    fit_weak_4class_thresholds,
    run_paired_wilcoxon_test,
    summarize_lead_times,
)
from src.features import (
    FEATURE_NAMES,
    NUM_REGION_FEATURES,
    extract_clip_region_features,
    mask_ablation_features,
    to_global_baseline_features,
)
from src.flow import (
    compute_block_matching_flow_scratch,
    compute_clip_flow_sequence,
    flip_flow_horizontal,
)
from src.models import HybridStampedeModel, ScratchCNNLSTM
from src.regions import (
    cluster_position_velocity_regions,
    get_grid_centroids,
    get_grid_neighbors,
    get_grid_slices,
)
from src.train import train_and_evaluate_single_run

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))


def test_default_config_matches_saved_checkpoints() -> None:
    """Verify configs/default.yaml matches the exact architecture of saved checkpoints."""
    cfg = _load_cfg()
    model_cfg = cfg["model"]

    main_ckpt = REPO_ROOT / "results" / "checkpoints" / "main_hybrid_seed42.pt"
    base_ckpt = REPO_ROOT / "results" / "checkpoints" / "baseline_hybrid_seed42.pt"
    dens_ckpt = REPO_ROOT / "results" / "checkpoints" / "density_regressor.pt"

    assert main_ckpt.exists()
    assert base_ckpt.exists()
    assert dens_ckpt.exists()

    hybrid = HybridStampedeModel(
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
    )
    hybrid.load_state_dict(torch.load(main_ckpt, map_location="cpu", weights_only=True))
    hybrid.load_state_dict(torch.load(base_ckpt, map_location="cpu", weights_only=True))
    assert sum(p.numel() for p in hybrid.parameters()) == 324771

    density = ScratchDensityRegressor(base_channels=32)
    density.load_state_dict(torch.load(dens_ckpt, map_location="cpu", weights_only=True))
    assert sum(p.numel() for p in density.parameters()) == 75009


@pytest.mark.parametrize("grid_size", [5, 7, 9])
@pytest.mark.parametrize("clip_len", [8, 16, 24])
def test_hybrid_model_geometry_variants(grid_size: int, clip_len: int) -> None:
    """Verify forward & backward pass across ablation grid sizes and clip lengths."""
    model = HybridStampedeModel(
        in_channels=4,
        grid_size=grid_size,
        token_dim=64,
        vit_depth=2,
        vit_heads=4,
        num_classes=2,
    )
    vis = torch.randn(2, clip_len, 4, 84, 84)
    feats = torch.randn(2, clip_len, grid_size, grid_size, NUM_REGION_FEATURES)
    out = model(vis, feats, return_clustering_maps=True)

    assert out["clip_logits"].shape == (2, 2)
    assert out["region_logits"].shape == (2, grid_size, grid_size)
    assert out["region_probs"].shape == (2, grid_size, grid_size)
    assert out["cluster_attn_map"].shape == (2, clip_len, grid_size * grid_size, grid_size * grid_size)
    assert torch.all((out["region_probs"] >= 0.0) & (out["region_probs"] <= 1.0))

    loss = out["clip_logits"].sum() + out["region_logits"].sum()
    loss.backward()


def test_hybrid_model_ablation_and_fusion_modes() -> None:
    """Verify all ablation toggles, cross-attention fusion, temporal attention, and T > max_frames."""
    configs = [
        {"use_cnn_stem": False},
        {"use_vit": False},
        {"use_temporal": False},
        {"use_feature_branch": False},
        {"fusion_mode": "cross_attn"},
        {"temporal_mode": "attention"},
        {"num_classes": 4},
    ]
    for extra in configs:
        model = HybridStampedeModel(in_channels=4, grid_size=7, token_dim=64, vit_depth=2, vit_heads=4, **extra)
        vis = torch.randn(2, 16, 4, 84, 84)
        feats = torch.randn(2, 16, 7, 7, NUM_REGION_FEATURES)
        out = model(vis, feats, return_clustering_maps=True)
        expected_classes = extra.get("num_classes", 2)
        assert out["clip_logits"].shape == (2, expected_classes)
        assert out["region_probs"].shape == (2, 7, 7)

    # Verify temporal positional interpolation for T > default max_frames (32)
    model_long = HybridStampedeModel(in_channels=4, grid_size=7, token_dim=64, vit_depth=2, vit_heads=4)
    out_long = model_long(
        torch.randn(1, 36, 4, 84, 84),
        torch.randn(1, 36, 7, 7, NUM_REGION_FEATURES),
    )
    assert out_long["clip_logits"].shape == (1, 2)


def test_cnn_lstm_and_density_regressor_shapes() -> None:
    """Verify reference ScratchCNNLSTM and ScratchDensityRegressor input/output contracts."""
    cnn_lstm = ScratchCNNLSTM(in_channels=4, grid_size=7, hidden_dim=64, num_classes=2)
    out = cnn_lstm(torch.randn(2, 16, 4, 84, 84), torch.randn(2, 16, 7, 7, NUM_REGION_FEATURES))
    assert out["clip_logits"].shape == (2, 2)
    assert out["region_probs"].shape == (2, 7, 7)

    dens = ScratchDensityRegressor(base_channels=32)
    pred_map = dens(torch.rand(2, 3, 112, 112))
    assert pred_map.shape == (2, 1, 28, 28)
    assert torch.all(pred_map >= 0.0)

    pts = np.array([[20.0, 30.0], [80.0, 90.0], [50.0, 50.0]], dtype=np.float32)
    gt_dmap = points_to_density_map(112, 112, pts, out_h=28, out_w=28, sigma=1.2)
    assert gt_dmap.shape == (28, 28)
    assert np.isclose(gt_dmap.sum(), 3.0, atol=1e-4)


def test_flow_regions_and_12_features_physics() -> None:
    """Verify optical flow encoding, horizontal flip, clustering, and all 12 crowd features."""
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 255, size=(6, 42, 42), dtype=np.uint8)
    raw_flows, enc_flows = compute_clip_flow_sequence(frames, mode="mag_sincos")
    assert raw_flows.shape == (6, 42, 42, 2)
    assert enc_flows.shape == (6, 42, 42, 3)

    # Check sin^2 + cos^2 == 1 where mag > 1e-6
    mag = enc_flows[..., 0]
    active = mag > 1e-5
    if np.any(active):
        unit_norm = enc_flows[..., 1][active] ** 2 + enc_flows[..., 2][active] ** 2
        assert np.allclose(unit_norm, 1.0, atol=1e-4)

    flipped = flip_flow_horizontal(raw_flows)
    assert np.allclose(flipped[..., 0], -np.flip(raw_flows[..., 0], axis=-1))

    # Block matching scratch flow sanity check
    bm_flow = compute_block_matching_flow_scratch(frames[0], frames[1], block_size=8, search_radius=2)
    assert bm_flow.shape == (42, 42, 2)

    # Grid & K-means region partitioning
    slices = get_grid_slices(42, 42, 7)
    assert len(slices) == 7 and len(slices[0]) == 7
    assert get_grid_centroids(42, 42, 7).shape == (7, 7, 2)
    assert len(get_grid_neighbors(7)[(0, 0)]) == 2
    assert len(get_grid_neighbors(7)[(3, 3)]) == 4
    labels = cluster_position_velocity_regions(raw_flows[1], grid_size=7)
    assert labels.shape == (42, 42)
    assert labels.min() >= 0 and labels.max() < 49

    # 12 physical crowd dynamics parameters
    dmaps = rng.uniform(0.0, 0.05, size=(6, 42, 42)).astype(np.float32)
    feats = extract_clip_region_features(raw_flows, dmaps, grid_size=7, region_mode="grid")
    assert feats.shape == (6, 7, 7, 12)
    assert len(FEATURE_NAMES) == 12
    assert np.all(np.isfinite(feats))

    # Global baseline zeros temporal derivatives & neighbor interactions (indices 6..11)
    g_feats = to_global_baseline_features(feats)
    assert np.allclose(g_feats[..., 6:], 0.0)
    assert np.allclose(g_feats[:, 0, 0, :6], g_feats[:, 6, 6, :6])

    # Feature ablation masking
    masked = mask_ablation_features(feats, ["delta_rho", "R_app"])
    assert np.allclose(masked[..., FEATURE_NAMES.index("delta_rho")], 0.0)
    assert np.allclose(masked[..., FEATURE_NAMES.index("R_app")], 0.0)


def test_dataset_leak_guard_normalizer_and_augmentations() -> None:
    """Verify split leakage guard, train-only normalizer, and augmentation unit-vector preservation."""
    rec_a = {
        "video_id": "v1",
        "end_frame_idx": 16,
        "onset_frame": 100,
        "fps": 30.0,
        "label": 0,
        "visual": np.ones((8, 4, 28, 28), dtype=np.float32) * 0.5,
        "region_features": np.random.default_rng(0).normal(size=(8, 7, 7, 12)).astype(np.float32),
        "region_target": np.zeros((7, 7), dtype=np.float32),
    }
    rec_b = {**rec_a, "video_id": "v2", "label": 1}
    rec_c = {**rec_a, "video_id": "v3", "label": 0}

    verify_no_split_leakage([rec_a], [rec_b], [rec_c])
    with pytest.raises(AssertionError):
        verify_no_split_leakage([rec_a], [rec_a], [rec_c])

    norm = FeatureNormalizer().fit([rec_a])
    ds = CrowdClipDataset([rec_a], norm, augment=True, seed=123)
    # Set valid unit circle sin/cos channels in visual to verify jitter preserves unit vectors
    rec_a["visual"][:, 1, :, :] = 0.6
    rec_a["visual"][:, 2, :, :] = 0.8
    sample = ds[0]
    vis = sample["visual"]
    assert torch.allclose(vis[:, 1] ** 2 + vis[:, 2] ** 2, torch.ones_like(vis[:, 1]), atol=1e-5)


def test_evaluation_metrics_lead_time_wilcoxon_and_weak4() -> None:
    """Verify binary classification metrics, lead time, Wilcoxon test, and weak 4-class thresholds."""
    m = compute_classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert m["accuracy"] == 0.75
    assert m["false_alarm_rate"] == 0.5
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]

    lt = compute_video_lead_time(
        np.array([10, 20, 30, 40, 50]),
        np.array([0, 0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.6, 0.8, 0.9]),
        threshold=0.5,
        fps=10.0,
    )
    assert lt["has_clear_onset"] and lt["detected"]
    assert lt["lead_time_frames"] == 10
    assert lt["lead_time_seconds"] == 1.0

    summary = summarize_lead_times(
        [{"video_id": "v1", "frame_indices": [10, 20, 30], "frame_labels": [0, 0, 1], "risk_scores": [0.1, 0.7, 0.9]}],
        threshold=0.5,
        fps=30.0,
    )
    assert summary["num_onset_videos"] == 1 and summary["num_detected_videos"] == 1

    w = run_paired_wilcoxon_test([0.3, 0.4, 0.35, 0.32, 0.31, 0.36], [0.7, 0.8, 0.75, 0.72, 0.74, 0.79])
    assert w["significant"] is True and w["p_value"] < 0.05

    feats = np.random.default_rng(42).uniform(0, 1, size=(10, 4, 7, 7, 12)).astype(np.float32)
    th = fit_weak_4class_thresholds(feats)
    y4 = derive_weak_4class_labels(feats, th)
    assert set(np.unique(y4)).issubset({0, 1, 2, 3})


def test_end_to_end_synthetic_training_step() -> None:
    """Run a 2-epoch end-to-end training & evaluation loop on synthetic clips with early stopping."""
    rng = np.random.default_rng(42)

    def _make_recs(prefix: str, n: int) -> list[dict]:
        recs = []
        for i in range(n):
            lbl = i % 2
            scale = 2.5 if lbl == 1 else 0.3
            vis = rng.normal(scale * 0.2, 0.1, size=(8, 4, 84, 84)).astype(np.float32)
            feats = rng.normal(scale, 0.2, size=(8, 7, 7, 12)).astype(np.float32)
            recs.append(
                {
                    "video_id": f"{prefix}_{i}",
                    "end_frame_idx": 16 + i * 4,
                    "onset_frame": 16 if lbl == 1 else 999,
                    "fps": 30.0,
                    "label": lbl,
                    "visual": vis,
                    "region_features": feats,
                    "region_target": np.full((7, 7), float(lbl), dtype=np.float32),
                }
            )
        return recs

    tr = _make_recs("tr", 6)
    va = _make_recs("va", 4)
    te = _make_recs("te", 4)
    res = train_and_evaluate_single_run(
        tr,
        va,
        te,
        model_type="hybrid",
        feature_mode="per_region_spatiotemporal",
        model_cfg={"in_channels": 4, "grid_size": 7, "token_dim": 32, "vit_depth": 1, "vit_heads": 4},
        train_cfg={"epochs": 2, "warmup_epochs": 1, "batch_size": 2, "early_stopping_patience": 2},
        seed=42,
    )
    assert len(res["history"]) == 2
    assert "f1" in res["test_metrics"]
