"""Staged training, evaluation, cross-validation, ablation, and figure generation pipeline.

Stages (--stage):
  prepare   - Train/evaluate from-scratch crowd density regressor on CUHK Mall and cache
              Farneback optical flow + density maps for UMN-3Scenes and UMN-Courtyard-Mall.
  smoke     - Fast smoke run on real video clips to verify end-to-end training & shapes.
  main      - Full multi-seed experiments:
                1. UMN-3Scenes sub-clip split (Baseline vs Main vs CNN-LSTM, 3 seeds)
                2. UMN-3Scenes Leave-One-Scene-Out 3-fold cross-validation (3 seeds)
                3. UMN-Courtyard-Mall within-dataset split (Baseline vs Main, 3 seeds)
                4. Cross-dataset test (Train UMN-3Scenes -> Test UMN-Courtyard-Mall & vice versa)
                5. Paired Wilcoxon signed-rank test
                6. Separate WEAK self-derived 4-class evaluation (with circularity warning)
  ablations - Run architectural, feature, grid size G, ViT depth, clip length T, and clustering
              ablations on Main across 3 seeds.
  figures   - Generate CSV + Markdown comparison tables, confusion matrices, training curves,
              lead-time histograms, and risk-heatmap video/contact-sheet overlays.
  all       - Run prepare -> smoke -> main -> ablations -> figures in sequence.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.datasets import (
    UMN_3SCENES_SUBCLIPS,
    UMN_COURTYARD_MALL_SUBCLIPS,
    CrowdClipDataset,
    FeatureNormalizer,
    build_clips_from_subclips,
    extract_and_cache_subclips,
    verify_no_split_leakage,
)
from src.density import (
    ScratchDensityRegressor,
    build_or_load_severity_counting_caches,
    train_density_on_mall,
)
from src.evaluate import (
    compute_classification_metrics,
    derive_weak_4class_labels,
    fit_weak_4class_thresholds,
    run_paired_wilcoxon_test,
    summarize_lead_times,
)
from src.models import HybridStampedeModel
from src.visualize import (
    plot_ablation_summary,
    plot_confusion_matrices,
    plot_lead_time_comparison,
    plot_training_curves,
    render_risk_heatmap_overlays,
)

RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "training_and_testing" / "results"
CKPT_DIR = REPO_ROOT / "checkpoints"
TABLES_DIR = RESULTS_DIR / "tables"
FIG_DIR = RESULTS_DIR / "figures"


def set_deterministic_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_or_train_density_model(device: torch.device) -> tuple[ScratchDensityRegressor, dict[str, Any]]:
    """Load trained from-scratch density regressor or train it on CUHK Mall."""
    ckpt_path = CKPT_DIR / "density_regressor.pt"
    metrics_path = RESULTS_DIR / "density_metrics.json"
    mall_dir = RAW_DIR / "cuhk_mall"

    if not ckpt_path.exists() or not metrics_path.exists():
        print("[density] Training from-scratch ScratchDensityRegressor on CUHK Mall dataset...")
        metrics = train_density_on_mall(
            mall_dir=mall_dir,
            checkpoint_path=ckpt_path,
            epochs=18,
            batch_size=32,
            lr=2e-3,
            seed=42,
        )
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    model = ScratchDensityRegressor(base_channels=32).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    return model, metrics


def load_default_config() -> dict[str, Any]:
    """Load repository default configuration from configs/default.yaml."""
    return yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))


def prepare_all_caches(
    img_size: int | None = None,
    frame_stride: int | None = None,
    crop_top_banner_px: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run Stage 1/2 preparation: populate data/processed/{normal,moderate,extreme}/{images_counting.npz, videos_features.npz}."""
    cfg = load_default_config()
    data_cfg = cfg["data"]
    img_size = int(img_size if img_size is not None else data_cfg.get("img_size", 84))
    frame_stride = int(frame_stride if frame_stride is not None else data_cfg.get("stride", 2))
    crop_top_banner_px = int(crop_top_banner_px if crop_top_banner_px is not None else data_cfg.get("crop_top_banner_px", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_or_load_severity_counting_caches(
        raw_dir=RAW_DIR,
        proc_dir=PROC_DIR,
        img_size=int(data_cfg.get("density_img_size", 112)),
        map_size=int(data_cfg.get("density_map_size", 28)),
    )
    density_model, density_metrics = load_or_train_density_model(device)

    umn3_cache = extract_and_cache_subclips(
        UMN_3SCENES_SUBCLIPS,
        raw_dir=RAW_DIR,
        cache_path=PROC_DIR / "normal" / "videos_features.npz",
        density_model=density_model,
        img_size=img_size,
        frame_stride=frame_stride,
        crop_top_banner_px=crop_top_banner_px,
        device=device,
    )
    mall_cache = extract_and_cache_subclips(
        UMN_COURTYARD_MALL_SUBCLIPS,
        raw_dir=RAW_DIR,
        cache_path=PROC_DIR / "normal" / "videos_features.npz",
        density_model=density_model,
        img_size=img_size,
        frame_stride=frame_stride,
        crop_top_banner_px=crop_top_banner_px,
        device=device,
    )
    return density_metrics, umn3_cache, mall_cache


def build_model(
    model_type: str,
    model_cfg: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    """Instantiate a randomly-initialized HybridStampedeModel."""
    if model_type == "hybrid":
        model = HybridStampedeModel(
            in_channels=int(model_cfg.get("in_channels", 4)),
            grid_size=int(model_cfg.get("grid_size", 7)),
            token_dim=int(model_cfg.get("token_dim", 64)),
            vit_depth=int(model_cfg.get("vit_depth", 4)),
            vit_heads=int(model_cfg.get("vit_heads", 4)),
            temporal_mode=str(model_cfg.get("temporal_mode", "lstm")),
            fusion_mode=str(model_cfg.get("fusion_mode", "concat")),
            num_classes=int(model_cfg.get("num_classes", 2)),
            dropout=float(model_cfg.get("dropout", 0.15)),
            drop_path_rate=float(model_cfg.get("drop_path_rate", 0.1)),
            use_cnn_stem=bool(model_cfg.get("use_cnn_stem", True)),
            use_vit=bool(model_cfg.get("use_vit", True)),
            use_temporal=bool(model_cfg.get("use_temporal", True)),
            use_feature_branch=bool(model_cfg.get("use_feature_branch", True)),
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return model.to(device)


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset: CrowdClipDataset,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run inference over a CrowdClipDataset and collect clip probabilities, labels, and region maps."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_logits: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_reg_probs: list[np.ndarray] = []
    all_vids: list[str] = []
    all_end_frames: list[int] = []
    all_onsets: list[int] = []
    all_fps: list[float] = []

    for batch in loader:
        vis = batch["visual"].to(device)
        feats = batch["region_features"].to(device)
        out = model(vis, feats)
        logits = out["clip_logits"].cpu().numpy()
        probs = torch.softmax(out["clip_logits"], dim=-1).cpu().numpy()
        reg_p = out["region_probs"].cpu().numpy()

        all_logits.append(logits)
        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())
        all_reg_probs.append(reg_p)
        all_vids.extend(batch["video_id"])
        all_end_frames.extend([int(x) for x in batch["end_frame_idx"]])
        all_onsets.extend([int(x) for x in batch["onset_frame"]])
        all_fps.extend([float(x) for x in batch["fps"]])

    logits_arr = np.concatenate(all_logits, axis=0)
    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    reg_probs_arr = np.concatenate(all_reg_probs, axis=0)

    return {
        "logits": logits_arr,
        "probs": probs_arr,
        "labels": labels_arr,
        "region_probs": reg_probs_arr,
        "video_ids": all_vids,
        "end_frames": all_end_frames,
        "onsets": all_onsets,
        "fps": all_fps,
    }


def select_optimal_threshold_on_val(y_true: np.ndarray, pos_probs: np.ndarray) -> float:
    """Select binary classification threshold on validation split only to maximize F1 while controlling FAR."""
    best_th = 0.5
    best_score = -1e9
    for th in np.linspace(0.35, 0.80, 19):
        preds = (pos_probs >= th).astype(np.int64)
        m = compute_classification_metrics(y_true, preds)
        # Penalize excessive false-alarm rate on normal validation clips
        score = m["f1"] - 0.25 * m["false_alarm_rate"]
        if score > best_score:
            best_score = score
            best_th = float(th)
    return round(best_th, 4)


def build_video_lead_records(pred_dict: dict[str, Any], raw_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group clip predictions by video_id for warning lead-time analysis."""
    _ = raw_records  # Retained in signature for callers that pass raw clip records alongside predictions.
    records_by_video: dict[str, dict[str, Any]] = {}
    pos_probs = pred_dict["probs"][:, 1]
    for idx, video_id in enumerate(pred_dict["video_ids"]):
        if video_id not in records_by_video:
            records_by_video[video_id] = {
                "video_id": video_id,
                "fps": pred_dict["fps"][idx],
                "frame_indices": [],
                "frame_labels": [],
                "risk_scores": [],
            }
        end_frame = pred_dict["end_frames"][idx]
        onset_frame = pred_dict["onsets"][idx]
        frame_label = 1 if end_frame >= onset_frame else 0
        records_by_video[video_id]["frame_indices"].append(end_frame)
        records_by_video[video_id]["frame_labels"].append(frame_label)
        records_by_video[video_id]["risk_scores"].append(float(pos_probs[idx]))
    return list(records_by_video.values())


def _compute_sqrt_class_weights(
    train_labels: np.ndarray,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute square-root dampened inverse-frequency class weights from training labels only."""
    class_counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    raw_weights = np.sum(class_counts) / (num_classes * np.maximum(class_counts, 1.0))
    return torch.from_numpy(np.sqrt(raw_weights)).float().to(device)


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a linear warmup followed by cosine decay LR schedule with a 0.05 floor."""

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch_idx - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _run_training_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ce_loss_fn: nn.Module,
    bce_region_fn: nn.Module,
    region_loss_weight: float,
    grad_clip: float,
    device: torch.device,
) -> float:
    """Run one training epoch and return sample-weighted average loss."""
    model.train()
    total_loss = 0.0
    num_samples = 0
    for batch in train_loader:
        visual = batch["visual"].to(device)
        region_features = batch["region_features"].to(device)
        region_target = batch["region_target"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(visual, region_features)
        clip_loss = ce_loss_fn(outputs["clip_logits"], labels)
        region_loss = bce_region_fn(outputs["region_logits"], region_target)
        loss = clip_loss + region_loss_weight * region_loss
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        batch_size = len(labels)
        total_loss += float(loss.item()) * batch_size
        num_samples += batch_size
    return total_loss / max(num_samples, 1)


def _compute_validation_f1(val_predictions: dict[str, Any], num_classes: int) -> float:
    """Compute binary F1 (at threshold 0.5) or multi-class macro F1 on validation predictions."""
    if num_classes == 2:
        val_yhat = (val_predictions["probs"][:, 1] >= 0.5).astype(np.int64)
        return float(compute_classification_metrics(val_predictions["labels"], val_yhat)["f1"])
    val_yhat = np.argmax(val_predictions["probs"], axis=1)
    return float(f1_score(val_predictions["labels"], val_yhat, average="macro", zero_division=0))


def _evaluate_final_test_metrics(
    val_predictions: dict[str, Any],
    test_predictions: dict[str, Any],
    test_records: list[dict[str, Any]],
    num_classes: int,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """Select threshold on validation predictions (for binary) and compute final test metrics."""
    if num_classes == 2:
        opt_threshold = select_optimal_threshold_on_val(val_predictions["labels"], val_predictions["probs"][:, 1])
        test_yhat = (test_predictions["probs"][:, 1] >= opt_threshold).astype(np.int64)
        test_metrics = compute_classification_metrics(test_predictions["labels"], test_yhat)
        lead_records = build_video_lead_records(test_predictions, test_records)
        lead_summary = summarize_lead_times(lead_records, threshold=opt_threshold, fps=30.0)
        return opt_threshold, test_metrics, lead_summary

    test_yhat = np.argmax(test_predictions["probs"], axis=1)
    from sklearn.metrics import precision_score, recall_score
    test_metrics = {
        "accuracy": round(float(accuracy_score(test_predictions["labels"], test_yhat)), 4),
        "precision_macro": round(float(precision_score(test_predictions["labels"], test_yhat, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(test_predictions["labels"], test_yhat, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(test_predictions["labels"], test_yhat, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(
            test_predictions["labels"], test_yhat, labels=list(range(num_classes))
        ).tolist(),
    }
    return 0.5, test_metrics, {}


def train_and_evaluate_single_run(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    model_type: str,
    feature_mode: str,
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seed: int,
    drop_features: list[str] | None = None,
    train_label_override: np.ndarray | None = None,
    val_label_override: np.ndarray | None = None,
    test_label_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train a model from scratch with fixed seed and evaluate on validation and test splits."""
    verify_no_split_leakage(train_records, val_records, test_records)
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    normalizer = FeatureNormalizer().fit(train_records)
    train_ds = CrowdClipDataset(
        train_records,
        normalizer,
        feature_mode=feature_mode,
        drop_features=drop_features,
        label_override=train_label_override,
        augment=True,
        seed=seed,
    )
    val_ds = CrowdClipDataset(
        val_records,
        normalizer,
        feature_mode=feature_mode,
        drop_features=drop_features,
        label_override=val_label_override,
        augment=False,
        seed=seed,
    )
    test_ds = CrowdClipDataset(
        test_records,
        normalizer,
        feature_mode=feature_mode,
        drop_features=drop_features,
        label_override=test_label_override,
        augment=False,
        seed=seed,
    )

    batch_size = int(train_cfg.get("batch_size", 16))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = build_model(model_type, model_cfg, device)
    num_classes = int(model_cfg.get("num_classes", 2))

    train_labels = (
        train_label_override
        if train_label_override is not None
        else np.array([record["label"] for record in train_records], dtype=np.int64)
    )
    class_weights = _compute_sqrt_class_weights(train_labels, num_classes, device)
    ce_loss_fn = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.05)),
    )
    bce_region_fn = nn.BCEWithLogitsLoss()
    region_loss_weight = float(train_cfg.get("region_loss_weight", 0.3))

    epochs = int(train_cfg.get("epochs", 12))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 2))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
    )
    scheduler = _build_warmup_cosine_scheduler(optimizer, warmup_epochs, epochs)

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    patience = int(train_cfg.get("early_stopping_patience", 0))
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        train_loss = _run_training_epoch(
            model, train_loader, optimizer, ce_loss_fn, bce_region_fn, region_loss_weight, grad_clip, device
        )
        scheduler.step()

        val_pred = predict_dataset(model, val_ds, batch_size=batch_size, device=device)
        val_f1 = _compute_validation_f1(val_pred, num_classes)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_f1": round(val_f1, 4)})

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if patience > 0 and no_improve_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_pred_final = predict_dataset(model, val_ds, batch_size=batch_size, device=device)
    test_pred_final = predict_dataset(model, test_ds, batch_size=batch_size, device=device)
    opt_threshold, test_metrics, lead_summary = _evaluate_final_test_metrics(
        val_pred_final, test_pred_final, test_records, num_classes
    )

    return {
        "seed": seed,
        "threshold": opt_threshold,
        "best_val_f1": round(best_val_f1, 4),
        "test_metrics": test_metrics,
        "lead_time": lead_summary,
        "history": history,
        "test_predictions": test_pred_final,
        "model": model,
    }


def aggregate_seed_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean and std across multiple random seeds for all binary metrics and lead times."""
    keys = ["accuracy", "precision", "recall", "f1", "false_alarm_rate"]
    agg: dict[str, Any] = {"num_seeds": len(runs)}
    for k in keys:
        vals = [r["test_metrics"][k] for r in runs]
        agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)
        agg[f"{k}_per_seed"] = [round(float(v), 4) for v in vals]

    lead_f = [r["lead_time"]["mean_lead_frames"] for r in runs if r["lead_time"].get("mean_lead_frames") is not None]
    lead_med_f = [r["lead_time"]["median_lead_frames"] for r in runs if r["lead_time"].get("median_lead_frames") is not None]
    lead_s = [r["lead_time"]["mean_lead_seconds"] for r in runs if r["lead_time"].get("mean_lead_seconds") is not None]
    lead_med_s = [r["lead_time"]["median_lead_seconds"] for r in runs if r["lead_time"].get("median_lead_seconds") is not None]

    agg["lead_frames_mean"] = round(float(np.mean(lead_f)), 2) if lead_f else None
    agg["lead_frames_std"] = round(float(np.std(lead_f)), 2) if lead_f else None
    agg["lead_frames_median"] = round(float(np.mean(lead_med_f)), 2) if lead_med_f else None
    agg["lead_seconds_mean"] = round(float(np.mean(lead_s)), 3) if lead_s else None
    agg["lead_seconds_std"] = round(float(np.std(lead_s)), 3) if lead_s else None
    agg["lead_seconds_median"] = round(float(np.mean(lead_med_s)), 3) if lead_med_s else None
    agg["representative_cm"] = runs[0]["test_metrics"]["confusion_matrix"]
    agg["representative_history"] = runs[0]["history"]
    agg["representative_per_video_lead"] = runs[0]["lead_time"].get("per_video", [])
    return agg


def run_smoke_stage(umn3_cache: dict[str, Any]) -> dict[str, Any]:
    """Run a fast 2-epoch smoke check on a few real UMN clips and verify outputs."""
    print("[smoke] Building clips from UMN_3Scenes for smoke test...")
    cfg = load_default_config()
    data_cfg = cfg["data"]
    c_len = int(data_cfg.get("clip_len", 16))
    tr_step = int(data_cfg.get("train_clip_step", 8))
    g_sz = int(cfg["model"].get("grid_size", 7))
    f_mode = str(data_cfg.get("flow_mode", "mag_sincos"))

    tr_recs = build_clips_from_subclips(umn3_cache, ["umn_s1_c1", "umn_s2_c1"], clip_len=c_len, clip_step=tr_step, grid_size=g_sz, flow_mode=f_mode)
    va_recs = build_clips_from_subclips(umn3_cache, ["umn_s3_c1"], clip_len=c_len, clip_step=tr_step, grid_size=g_sz, flow_mode=f_mode)
    te_recs = build_clips_from_subclips(umn3_cache, ["umn_s1_c2"], clip_len=c_len, clip_step=tr_step, grid_size=g_sz, flow_mode=f_mode)

    model_cfg = cfg["model"].copy()
    model_cfg["vit_depth"] = 2
    train_cfg = cfg["training"].copy()
    train_cfg.update({"epochs": 2, "warmup_epochs": 1, "batch_size": 16})

    res = train_and_evaluate_single_run(
        tr_recs,
        va_recs,
        te_recs,
        model_type="hybrid",
        feature_mode="per_region_spatiotemporal",
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        seed=42,
    )
    smoke_summary = {
        "status": "PASSED",
        "train_clips": len(tr_recs),
        "val_clips": len(va_recs),
        "test_clips": len(te_recs),
        "history": res["history"],
        "test_metrics": res["test_metrics"],
        "lead_time": res["lead_time"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "smoke_run.json").write_text(json.dumps(smoke_summary, indent=2), encoding="utf-8")
    print("[smoke] Smoke test passed:", json.dumps(smoke_summary["test_metrics"]))
    return smoke_summary


def _run_paired_baseline_and_main(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run paired Global-Baseline and Per-Region-Main Hybrid runs across all seeds."""
    baseline_runs: list[dict[str, Any]] = []
    main_runs: list[dict[str, Any]] = []
    for seed in seeds:
        baseline_runs.append(
            train_and_evaluate_single_run(
                train_records, val_records, test_records, "hybrid", "global_baseline", model_cfg, train_cfg, seed=seed
            )
        )
        main_runs.append(
            train_and_evaluate_single_run(
                train_records,
                val_records,
                test_records,
                "hybrid",
                "per_region_spatiotemporal",
                model_cfg,
                train_cfg,
                seed=seed,
            )
        )
    return baseline_runs, main_runs


def _save_progress(progress_path: Path, progress: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def _run_umn3_subclip_experiment(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seeds: list[int],
    progress: dict[str, Any],
    progress_path: Path,
) -> dict[str, Any]:
    """Run Experiment 1: UMN-3Scenes sub-clip split across Baseline and Main."""
    if "umn_3scenes_subclip_split" in progress and (CKPT_DIR / "main_hybrid_seed42.pt").exists():
        print("  -> Reusing cached UMN_3Scenes sub-clip split results from main_progress.json")
        return progress["umn_3scenes_subclip_split"]

    baseline_runs: list[dict[str, Any]] = []
    main_runs: list[dict[str, Any]] = []

    for seed in seeds:
        start_time = time.time()
        print(f"  -> Running UMN_3Scenes seed={seed} (Baseline, Main)...")
        baseline_run = train_and_evaluate_single_run(
            train_records, val_records, test_records, "hybrid", "global_baseline", model_cfg, train_cfg, seed=seed
        )
        main_run = train_and_evaluate_single_run(
            train_records,
            val_records,
            test_records,
            "hybrid",
            "per_region_spatiotemporal",
            model_cfg,
            train_cfg,
            seed=seed,
        )
        baseline_runs.append(baseline_run)
        main_runs.append(main_run)
        elapsed = time.time() - start_time
        print(
            f"     done in {elapsed:.1f}s "
            f"(Main F1={main_run['test_metrics']['f1']}, Base F1={baseline_run['test_metrics']['f1']})"
        )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(main_runs[0]["model"].state_dict(), CKPT_DIR / "main_hybrid_seed42.pt")
    torch.save(baseline_runs[0]["model"].state_dict(), CKPT_DIR / "baseline_hybrid_seed42.pt")

    test_pred0 = main_runs[0]["test_predictions"]
    s1_c2_frames = [record["end_bgr_frame"] for record in test_records if record["video_id"] == "umn_s1_c2"]
    s1_c2_indices = [idx for idx, vid in enumerate(test_pred0["video_ids"]) if vid == "umn_s1_c2"]
    s1_c2_onset = int(test_pred0["onsets"][s1_c2_indices[0]]) if s1_c2_indices else 1330
    render_risk_heatmap_overlays(
        frames_bgr=s1_c2_frames,
        region_maps=[test_pred0["region_probs"][idx] for idx in s1_c2_indices],
        frame_indices=[test_pred0["end_frames"][idx] for idx in s1_c2_indices],
        gt_labels=[int(test_pred0["labels"][idx]) for idx in s1_c2_indices],
        clip_probs=[float(test_pred0["probs"][idx, 1]) for idx in s1_c2_indices],
        onset_frame=s1_c2_onset,
        out_avi_path=FIG_DIR / "risk_heatmap_overlay_umn_s1_c2.avi",
        out_contact_png_path=FIG_DIR / "heatmap_contact_sheet.png",
    )

    split_summary = {
        "baseline_global": aggregate_seed_runs(baseline_runs),
        "main_per_region": aggregate_seed_runs(main_runs),
    }
    progress["umn_3scenes_subclip_split"] = split_summary
    _save_progress(progress_path, progress)
    return split_summary


def _run_umn3_loso_experiment(
    umn3_cache: dict[str, Any],
    clip_len: int,
    train_clip_step: int,
    eval_clip_step: int,
    grid_size: int,
    flow_mode: str,
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seeds: list[int],
    progress: dict[str, Any],
    progress_path: Path,
    paired_baseline_f1s: list[float],
    paired_main_f1s: list[float],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Experiment 2: 3-Fold Leave-One-Scene-Out cross-validation on UMN-3Scenes."""
    scene_folds = [
        {
            "fold_name": "Fold_1_Test_Scene1_Lawn",
            "train": ["umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c5", "umn_s2_c6", "umn_s3_c1", "umn_s3_c2"],
            "val": ["umn_s2_c4", "umn_s3_c3"],
            "test": ["umn_s1_c1", "umn_s1_c2"],
        },
        {
            "fold_name": "Fold_2_Test_Scene2_Indoor",
            "train": ["umn_s1_c1", "umn_s3_c1", "umn_s3_c2"],
            "val": ["umn_s1_c2", "umn_s3_c3"],
            "test": ["umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c4", "umn_s2_c5", "umn_s2_c6"],
        },
        {
            "fold_name": "Fold_3_Test_Scene3_Plaza",
            "train": ["umn_s1_c1", "umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c5", "umn_s2_c6"],
            "val": ["umn_s1_c2", "umn_s2_c4"],
            "test": ["umn_s3_c1", "umn_s3_c2", "umn_s3_c3"],
        },
    ]

    loso_results: dict[str, Any] = progress.get("umn_3scenes_loso_cv", {})
    all_baseline_leads: list[dict[str, Any]] = []
    all_main_leads: list[dict[str, Any]] = []

    for fold in scene_folds:
        fold_name = fold["fold_name"]
        if fold_name in loso_results:
            print(f"  -> Reusing cached LOSO {fold_name}")
            paired_baseline_f1s.extend(loso_results[fold_name]["baseline"]["f1_per_seed"])
            paired_main_f1s.extend(loso_results[fold_name]["main"]["f1_per_seed"])
            all_baseline_leads.extend(loso_results[fold_name]["baseline"]["representative_per_video_lead"])
            all_main_leads.extend(loso_results[fold_name]["main"]["representative_per_video_lead"])
            continue

        start_time = time.time()
        print(f"  -> Running LOSO {fold_name} (3 seeds, Baseline & Main)...")
        fold_train = build_clips_from_subclips(
            umn3_cache, fold["train"], clip_len=clip_len, clip_step=train_clip_step, grid_size=grid_size, flow_mode=flow_mode
        )
        fold_val = build_clips_from_subclips(
            umn3_cache, fold["val"], clip_len=clip_len, clip_step=train_clip_step, grid_size=grid_size, flow_mode=flow_mode
        )
        fold_test = build_clips_from_subclips(
            umn3_cache, fold["test"], clip_len=clip_len, clip_step=eval_clip_step, grid_size=grid_size, flow_mode=flow_mode
        )

        fold_base_runs, fold_main_runs = _run_paired_baseline_and_main(
            fold_train, fold_val, fold_test, model_cfg, train_cfg, seeds
        )
        paired_baseline_f1s.extend(run["test_metrics"]["f1"] for run in fold_base_runs)
        paired_main_f1s.extend(run["test_metrics"]["f1"] for run in fold_main_runs)
        all_baseline_leads.extend(fold_base_runs[0]["lead_time"].get("per_video", []))
        all_main_leads.extend(fold_main_runs[0]["lead_time"].get("per_video", []))

        loso_results[fold_name] = {
            "baseline": aggregate_seed_runs(fold_base_runs),
            "main": aggregate_seed_runs(fold_main_runs),
        }
        progress["umn_3scenes_loso_cv"] = loso_results
        _save_progress(progress_path, progress)
        print(f"     done {fold_name} in {time.time() - start_time:.1f}s")

    return loso_results, all_baseline_leads, all_main_leads


def _run_courtyard_mall_experiment(
    mall_train: list[dict[str, Any]],
    mall_val: list[dict[str, Any]],
    mall_test: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seeds: list[int],
    progress: dict[str, Any],
    progress_path: Path,
    paired_baseline_f1s: list[float],
    paired_main_f1s: list[float],
) -> dict[str, Any]:
    """Run Experiment 3: UMN-Courtyard-Mall within-dataset segment split."""
    if "umn_courtyard_mall_split" in progress:
        print("  -> Reusing cached UMN_Courtyard_Mall split results")
        mall_split = progress["umn_courtyard_mall_split"]
        paired_baseline_f1s.extend(mall_split["baseline_global"]["f1_per_seed"])
        paired_main_f1s.extend(mall_split["main_per_region"]["f1_per_seed"])
        return mall_split

    start_time = time.time()
    print(f"  -> Running UMN_Courtyard_Mall split (train={len(mall_train)}, val={len(mall_val)}, test={len(mall_test)})...")
    mall_base_runs, mall_main_runs = _run_paired_baseline_and_main(
        mall_train, mall_val, mall_test, model_cfg, train_cfg, seeds
    )
    paired_baseline_f1s.extend(run["test_metrics"]["f1"] for run in mall_base_runs)
    paired_main_f1s.extend(run["test_metrics"]["f1"] for run in mall_main_runs)

    mall_split = {
        "baseline_global": aggregate_seed_runs(mall_base_runs),
        "main_per_region": aggregate_seed_runs(mall_main_runs),
    }
    progress["umn_courtyard_mall_split"] = mall_split
    _save_progress(progress_path, progress)
    print(f"     done Mall split in {time.time() - start_time:.1f}s")
    return mall_split


def _run_cross_dataset_experiment(
    umn3_train: list[dict[str, Any]],
    umn3_val: list[dict[str, Any]],
    umn3_all: list[dict[str, Any]],
    mall_train: list[dict[str, Any]],
    mall_val: list[dict[str, Any]],
    mall_all: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seeds: list[int],
    progress: dict[str, Any],
    progress_path: Path,
) -> dict[str, Any]:
    """Run Experiment 4: bidirectional cross-dataset generalization between UMN-3Scenes and Courtyard-Mall."""
    if "cross_dataset" in progress:
        print("  -> Reusing cached cross-dataset results")
        return progress["cross_dataset"]

    start_time = time.time()
    print("  -> Running Cross-Dataset Generalization (UMN_3Scenes <-> UMN_Courtyard_Mall)...")
    u2m_base_runs, u2m_main_runs = _run_paired_baseline_and_main(
        umn3_train, umn3_val, mall_all, model_cfg, train_cfg, seeds
    )
    m2u_base_runs, m2u_main_runs = _run_paired_baseline_and_main(
        mall_train, mall_val, umn3_all, model_cfg, train_cfg, seeds
    )

    cross_data = {
        "train_umn3_test_courtyard_mall": {
            "baseline_global": aggregate_seed_runs(u2m_base_runs),
            "main_per_region": aggregate_seed_runs(u2m_main_runs),
        },
        "train_courtyard_mall_test_umn3": {
            "baseline_global": aggregate_seed_runs(m2u_base_runs),
            "main_per_region": aggregate_seed_runs(m2u_main_runs),
        },
    }
    progress["cross_dataset"] = cross_data
    _save_progress(progress_path, progress)
    print(f"     done cross-dataset in {time.time() - start_time:.1f}s")
    return cross_data


def _run_weak_4class_experiment(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run Experiment 6: secondary self-derived 4-class evaluation (kept separate from binary ground truth)."""
    train_feat_arr = np.stack([record["region_features"] for record in train_records], axis=0)
    val_feat_arr = np.stack([record["region_features"] for record in val_records], axis=0)
    test_feat_arr = np.stack([record["region_features"] for record in test_records], axis=0)

    weak_thresholds = fit_weak_4class_thresholds(train_feat_arr)
    y4_train = derive_weak_4class_labels(train_feat_arr, weak_thresholds)
    y4_val = derive_weak_4class_labels(val_feat_arr, weak_thresholds)
    y4_test = derive_weak_4class_labels(test_feat_arr, weak_thresholds)

    cfg_4class = model_cfg.copy()
    cfg_4class["num_classes"] = 4
    weak_run = train_and_evaluate_single_run(
        train_records,
        val_records,
        test_records,
        model_type="hybrid",
        feature_mode="per_region_spatiotemporal",
        model_cfg=cfg_4class,
        train_cfg=train_cfg,
        seed=42,
        train_label_override=y4_train,
        val_label_override=y4_val,
        test_label_override=y4_test,
    )
    weak_summary = {
        "label_type": "WEAK_SELF_DERIVED_4CLASS (0=normal, 1=moderate, 2=dense, 3=risky)",
        "circularity_warning": (
            "WARNING: These 4-class labels are self-derived from training-split density and motion speed "
            "percentiles (features that the model also observes). High accuracy/F1 reflects feature-threshold "
            "consistency (circular supervision) and is never mixed into primary binary ground-truth results."
        ),
        "thresholds_fit_on_train": weak_thresholds,
        "test_metrics": weak_run["test_metrics"],
    }
    (RESULTS_DIR / "weak_4class_results.json").write_text(json.dumps(weak_summary, indent=2), encoding="utf-8")
    return weak_summary


def run_main_experiments(umn3_cache: dict[str, Any], mall_cache: dict[str, Any]) -> dict[str, Any]:
    """Run all primary multi-seed comparisons, LOSO scene CV, cross-dataset tests, and Wilcoxon test."""
    cfg = load_default_config()
    data_cfg = cfg["data"]
    model_cfg = cfg["model"].copy()
    train_cfg = cfg["training"].copy()
    seeds: list[int] = train_cfg["seeds"]
    clip_len = int(data_cfg.get("clip_len", 16))
    train_clip_step = int(data_cfg.get("train_clip_step", 8))
    eval_clip_step = int(data_cfg.get("eval_clip_step", 4))
    grid_size = int(model_cfg.get("grid_size", 7))
    flow_mode = str(data_cfg.get("flow_mode", "mag_sincos"))

    # 1. UMN_3Scenes Standard Sub-Clip Split (disjoint sub-clips across all 3 scenes)
    train_vids = ["umn_s1_c1", "umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c5", "umn_s3_c1", "umn_s3_c2"]
    val_vids = ["umn_s2_c4", "umn_s3_c3"]
    test_vids = ["umn_s1_c2", "umn_s2_c6"]

    umn3_train = build_clips_from_subclips(
        umn3_cache, train_vids, clip_len=clip_len, clip_step=train_clip_step, grid_size=grid_size, flow_mode=flow_mode
    )
    umn3_val = build_clips_from_subclips(
        umn3_cache, val_vids, clip_len=clip_len, clip_step=train_clip_step, grid_size=grid_size, flow_mode=flow_mode
    )
    umn3_test = build_clips_from_subclips(
        umn3_cache, test_vids, clip_len=clip_len, clip_step=eval_clip_step, grid_size=grid_size, flow_mode=flow_mode
    )
    print(f"[main] UMN_3Scenes clips: train={len(umn3_train)}, val={len(umn3_val)}, test={len(umn3_test)}")

    progress_path = RESULTS_DIR / "main_progress.json"
    progress: dict[str, Any] = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}

    u3_split = _run_umn3_subclip_experiment(
        umn3_train, umn3_val, umn3_test, model_cfg, train_cfg, seeds, progress, progress_path
    )
    paired_baseline_f1s: list[float] = list(u3_split["baseline_global"]["f1_per_seed"])
    paired_main_f1s: list[float] = list(u3_split["main_per_region"]["f1_per_seed"])

    # 2. Leave-One-Scene-Out 3-Fold Scene Cross-Validation
    loso_results, all_loso_b_leads, all_loso_m_leads = _run_umn3_loso_experiment(
        umn3_cache,
        clip_len,
        train_clip_step,
        eval_clip_step,
        grid_size,
        flow_mode,
        model_cfg,
        train_cfg,
        seeds,
        progress,
        progress_path,
        paired_baseline_f1s,
        paired_main_f1s,
    )

    # 3. UMN_Courtyard_Mall within-dataset split
    mall_train = build_clips_from_subclips(
        mall_cache,
        ["mall_seg_1", "mall_seg_2", "mall_seg_3", "mall_seg_4"],
        clip_len=clip_len,
        clip_step=train_clip_step,
        grid_size=grid_size,
        flow_mode=flow_mode,
    )
    mall_val = build_clips_from_subclips(
        mall_cache, ["mall_seg_5"], clip_len=clip_len, clip_step=train_clip_step, grid_size=grid_size, flow_mode=flow_mode
    )
    mall_test = build_clips_from_subclips(
        mall_cache, ["mall_seg_6"], clip_len=clip_len, clip_step=eval_clip_step, grid_size=grid_size, flow_mode=flow_mode
    )
    mall_split = _run_courtyard_mall_experiment(
        mall_train,
        mall_val,
        mall_test,
        model_cfg,
        train_cfg,
        seeds,
        progress,
        progress_path,
        paired_baseline_f1s,
        paired_main_f1s,
    )

    # 4. Cross-Dataset Generalization Test
    cross_data = _run_cross_dataset_experiment(
        umn3_train,
        umn3_val,
        umn3_train + umn3_val + umn3_test,
        mall_train,
        mall_val,
        mall_train + mall_val + mall_test,
        model_cfg,
        train_cfg,
        seeds,
        progress,
        progress_path,
    )

    # 5. Paired Wilcoxon Signed-Rank Test
    wilcoxon_f1 = run_paired_wilcoxon_test(paired_baseline_f1s, paired_main_f1s)
    base_lead_vals = [float(r.get("lead_time_frames") or 0) for r in all_loso_b_leads if r.get("has_clear_onset")]
    main_lead_vals = [float(r.get("lead_time_frames") or 0) for r in all_loso_m_leads if r.get("has_clear_onset")]
    wilcoxon_lead = run_paired_wilcoxon_test(base_lead_vals, main_lead_vals)

    # 6. Optional Secondary Task: WEAK Self-Derived 4-Class Evaluation
    weak_4class_summary = _run_weak_4class_experiment(umn3_train, umn3_val, umn3_test, model_cfg, train_cfg)

    summary = {
        "umn_3scenes_subclip_split": u3_split,
        "umn_3scenes_loso_cv": loso_results,
        "umn_3scenes_all11_out_of_fold_lead_times": {
            "baseline_per_video": all_loso_b_leads,
            "main_per_video": all_loso_m_leads,
        },
        "umn_courtyard_mall_split": mall_split,
        "cross_dataset": cross_data,
        "wilcoxon_tests": {
            "paired_f1_across_15_runs": wilcoxon_f1,
            "paired_lead_time_across_11_videos": wilcoxon_lead,
        },
        "weak_4class_secondary": weak_4class_summary,
    }
    (RESULTS_DIR / "main_experiments.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if progress_path.exists():
        progress_path.unlink()
    print("[main] Main experiments saved to results/main_experiments.json")
    return summary


def run_ablations_stage(umn3_cache: dict[str, Any]) -> list[dict[str, Any]]:
    """Run all 16 ablations on Main across 3 seeds on UMN_3Scenes."""
    base_cfg = load_default_config()
    ablation_specs = yaml.safe_load((REPO_ROOT / "configs" / "ablations.yaml").read_text(encoding="utf-8"))["ablations"]

    train_vids = ["umn_s1_c1", "umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c5", "umn_s3_c1", "umn_s3_c2"]
    val_vids = ["umn_s2_c4", "umn_s3_c3"]
    test_vids = ["umn_s1_c2", "umn_s2_c6"]

    data_cfg = base_cfg["data"]
    train_clip_step = int(data_cfg.get("train_clip_step", 8))
    eval_clip_step = int(data_cfg.get("eval_clip_step", 4))
    flow_mode = str(data_cfg.get("flow_mode", "mag_sincos"))

    base_model_cfg = base_cfg["model"].copy()
    train_cfg = base_cfg["training"].copy()
    seeds: list[int] = list(train_cfg.get("seeds", [42, 123, 2024]))

    clip_sets_cache: dict[tuple[int, int, str], tuple[list[Any], list[Any], list[Any]]] = {}

    def get_clips(clip_len: int, grid_size: int, region_mode: str) -> tuple[list[Any], list[Any], list[Any]]:
        cache_key = (clip_len, grid_size, region_mode)
        if cache_key not in clip_sets_cache:
            clip_sets_cache[cache_key] = (
                build_clips_from_subclips(
                    umn3_cache,
                    train_vids,
                    clip_len=clip_len,
                    clip_step=train_clip_step,
                    grid_size=grid_size,
                    region_mode=region_mode,
                    flow_mode=flow_mode,
                ),
                build_clips_from_subclips(
                    umn3_cache,
                    val_vids,
                    clip_len=clip_len,
                    clip_step=train_clip_step,
                    grid_size=grid_size,
                    region_mode=region_mode,
                    flow_mode=flow_mode,
                ),
                build_clips_from_subclips(
                    umn3_cache,
                    test_vids,
                    clip_len=clip_len,
                    clip_step=eval_clip_step,
                    grid_size=grid_size,
                    region_mode=region_mode,
                    flow_mode=flow_mode,
                ),
            )
        return clip_sets_cache[cache_key]

    abl_progress_path = RESULTS_DIR / "ablations_progress.json"
    ablation_rows: list[dict[str, Any]] = (
        json.loads(abl_progress_path.read_text(encoding="utf-8")) if abl_progress_path.exists() else []
    )
    completed_names = {row["name"] for row in ablation_rows}

    main_ref_name = "Main (Full Hybrid, G=7, L=4, T=16)"
    if main_ref_name not in completed_names:
        ref_train, ref_val, ref_test = get_clips(16, 7, "grid")
        main_ref_runs = [
            train_and_evaluate_single_run(
                ref_train, ref_val, ref_test, "hybrid", "per_region_spatiotemporal", base_model_cfg, train_cfg, seed=seed
            )
            for seed in seeds
        ]
        ablation_rows.append(
            {
                "name": main_ref_name,
                "description": "Full per-region spatio-temporal hybrid model",
                **aggregate_seed_runs(main_ref_runs),
            }
        )
        abl_progress_path.write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")

    for abl_key, spec in ablation_specs.items():
        if abl_key in completed_names:
            print(f"[ablation] Reusing cached {abl_key}")
            continue
        start_time = time.time()
        print(f"[ablation] Running {abl_key}: {spec['description']}...")
        variant_model_cfg = base_model_cfg.copy()
        if "model" in spec:
            variant_model_cfg.update(spec["model"])
        clip_len = int(spec.get("data", {}).get("clip_len", 16))
        grid_size = int(variant_model_cfg.get("grid_size", 7))
        region_mode = str(spec.get("region_mode", "grid"))
        drop_features = spec.get("drop_features", None)

        variant_train, variant_val, variant_test = get_clips(clip_len, grid_size, region_mode)
        runs = [
            train_and_evaluate_single_run(
                variant_train,
                variant_val,
                variant_test,
                "hybrid",
                "per_region_spatiotemporal",
                variant_model_cfg,
                train_cfg,
                seed=seed,
                drop_features=drop_features,
            )
            for seed in seeds
        ]
        agg = aggregate_seed_runs(runs)
        ablation_rows.append({"name": abl_key, "description": spec["description"], **agg})
        abl_progress_path.write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")
        print(f"           done {abl_key} in {time.time() - start_time:.1f}s (F1={agg['f1_mean']})")

    (RESULTS_DIR / "ablations.json").write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")
    if abl_progress_path.exists():
        abl_progress_path.unlink()
    print("[ablation] Saved 16 ablations + Main reference to results/ablations.json")
    return ablation_rows


def write_csv_and_markdown_table(
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    csv_path: Path,
    md_path: Path,
    title: str,
) -> None:
    """Write a results table in both CSV and GitHub-Flavored Markdown formats."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    headers = [col_title for _, col_title in columns]
    keys = [col_key for col_key, _ in columns]

    with csv_path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.writer(file_handle)
        writer.writerow(headers)
        for row in rows:
            writer.writerow([row.get(key, "") for key in keys])

    lines = [f"# {title}\n", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(key, "")) for key in keys) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_comparison_row(dataset_label: str, model_label: str, metrics: dict[str, Any]) -> dict[str, str]:
    lead_frames = (
        f"{metrics['lead_frames_mean']} ± {metrics['lead_frames_std']} (med {metrics['lead_frames_median']})"
        if metrics.get("lead_frames_mean") is not None
        else "N/A"
    )
    lead_seconds = (
        f"{metrics['lead_seconds_mean']} ± {metrics['lead_seconds_std']}s"
        if metrics.get("lead_seconds_mean") is not None
        else "N/A"
    )
    return {
        "dataset": dataset_label,
        "model": model_label,
        "accuracy": f"{metrics['accuracy_mean']:.4f} ± {metrics['accuracy_std']:.4f}",
        "precision": f"{metrics['precision_mean']:.4f} ± {metrics['precision_std']:.4f}",
        "recall": f"{metrics['recall_mean']:.4f} ± {metrics['recall_std']:.4f}",
        "f1": f"{metrics['f1_mean']:.4f} ± {metrics['f1_std']:.4f}",
        "far": f"{metrics['false_alarm_rate_mean']:.4f} ± {metrics['false_alarm_rate_std']:.4f}",
        "lead_frames": lead_frames,
        "lead_sec": lead_seconds,
    }


def _write_benchmark_comparison_tables(main_data: dict[str, Any], abl_data: list[dict[str, Any]] | None) -> None:
    """Write primary, LOSO CV, cross-dataset, ablation, and per-video lead-time tables."""
    u3_split = main_data["umn_3scenes_subclip_split"]
    mall_split = main_data["umn_courtyard_mall_split"]
    cols_main = [
        ("dataset", "Dataset"),
        ("model", "Model Variant"),
        ("accuracy", "Accuracy (Mean ± Std)"),
        ("precision", "Precision (Mean ± Std)"),
        ("recall", "Recall (Mean ± Std)"),
        ("f1", "F1 Score (Mean ± Std)"),
        ("far", "False-Alarm Rate"),
        ("lead_frames", "Lead Time (Frames)"),
        ("lead_sec", "Lead Time (Seconds)"),
    ]

    main_rows = [
        _format_comparison_row("UMN-3Scenes (Sub-clip Split)", "Baseline (Hybrid Global Features)", u3_split["baseline_global"]),
        _format_comparison_row("UMN-3Scenes (Sub-clip Split)", "Main (Hybrid Per-Region Spatio-Temporal)", u3_split["main_per_region"]),
        _format_comparison_row("UMN-Courtyard-Mall (Segment Split)", "Baseline (Hybrid Global Features)", mall_split["baseline_global"]),
        _format_comparison_row("UMN-Courtyard-Mall (Segment Split)", "Main (Hybrid Per-Region Spatio-Temporal)", mall_split["main_per_region"]),
    ]
    write_csv_and_markdown_table(
        main_rows,
        cols_main,
        TABLES_DIR / "main_comparison.csv",
        TABLES_DIR / "main_comparison.md",
        "Primary Comparison Table (3 Seeds, Real Data, Per Dataset)",
    )

    loso_rows = []
    for fold_name, fold_metrics in main_data["umn_3scenes_loso_cv"].items():
        loso_rows.append(_format_comparison_row(fold_name, "Baseline (Global Features)", fold_metrics["baseline"]))
        loso_rows.append(_format_comparison_row(fold_name, "Main (Per-Region Spatio-Temporal)", fold_metrics["main"]))
    write_csv_and_markdown_table(
        loso_rows,
        cols_main,
        TABLES_DIR / "loso_cv_comparison.csv",
        TABLES_DIR / "loso_cv_comparison.md",
        "UMN-3Scenes Leave-One-Scene-Out (3-Fold Scene Cross-Validation, 3 Seeds)",
    )

    cross_data = main_data["cross_dataset"]
    cross_rows = [
        _format_comparison_row(
            "Train UMN-3Scenes -> Test UMN-Courtyard-Mall",
            "Baseline (Global)",
            cross_data["train_umn3_test_courtyard_mall"]["baseline_global"],
        ),
        _format_comparison_row(
            "Train UMN-3Scenes -> Test UMN-Courtyard-Mall",
            "Main (Per-Region)",
            cross_data["train_umn3_test_courtyard_mall"]["main_per_region"],
        ),
        _format_comparison_row(
            "Train UMN-Courtyard-Mall -> Test UMN-3Scenes",
            "Baseline (Global)",
            cross_data["train_courtyard_mall_test_umn3"]["baseline_global"],
        ),
        _format_comparison_row(
            "Train UMN-Courtyard-Mall -> Test UMN-3Scenes",
            "Main (Per-Region)",
            cross_data["train_courtyard_mall_test_umn3"]["main_per_region"],
        ),
    ]
    write_csv_and_markdown_table(
        cross_rows,
        cols_main,
        TABLES_DIR / "cross_dataset.csv",
        TABLES_DIR / "cross_dataset.md",
        "Cross-Dataset Generalization Results (3 Seeds)",
    )

    if abl_data is not None:
        abl_rows = [
            {
                "name": row["name"],
                "description": row["description"],
                "accuracy": f"{row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f}",
                "precision": f"{row['precision_mean']:.4f} ± {row['precision_std']:.4f}",
                "recall": f"{row['recall_mean']:.4f} ± {row['recall_std']:.4f}",
                "f1": f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f}",
                "far": f"{row['false_alarm_rate_mean']:.4f} ± {row['false_alarm_rate_std']:.4f}",
                "lead_frames": f"{row['lead_frames_mean']} ± {row['lead_frames_std']}"
                if row.get("lead_frames_mean") is not None
                else "N/A",
            }
            for row in abl_data
        ]
        cols_abl = [
            ("name", "Ablation Variant"),
            ("description", "Modification"),
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1 Score"),
            ("far", "False-Alarm Rate"),
            ("lead_frames", "Lead Time (Frames)"),
        ]
        write_csv_and_markdown_table(
            abl_rows,
            cols_abl,
            TABLES_DIR / "ablations.csv",
            TABLES_DIR / "ablations.md",
            "Ablation Study on Main Hybrid Spatio-Temporal Model (UMN-3Scenes, 3 Seeds)",
        )

    baseline_leads = {
        rec["video_id"]: rec for rec in main_data["umn_3scenes_all11_out_of_fold_lead_times"]["baseline_per_video"]
    }
    main_leads = {
        rec["video_id"]: rec for rec in main_data["umn_3scenes_all11_out_of_fold_lead_times"]["main_per_video"]
    }
    lead_rows = [
        {
            "video_id": vid,
            "onset_frame": main_leads[vid].get("onset_frame", ""),
            "baseline_alarm_frame": baseline_leads.get(vid, {}).get("first_alarm_frame", ""),
            "baseline_lead_frames": baseline_leads.get(vid, {}).get("lead_time_frames", ""),
            "baseline_lead_sec": baseline_leads.get(vid, {}).get("lead_time_seconds", ""),
            "main_alarm_frame": main_leads[vid].get("first_alarm_frame", ""),
            "main_lead_frames": main_leads[vid].get("lead_time_frames", ""),
            "main_lead_sec": main_leads[vid].get("lead_time_seconds", ""),
        }
        for vid in sorted(main_leads.keys())
    ]
    cols_lead = [
        ("video_id", "Sub-Clip ID"),
        ("onset_frame", "GT Onset Frame"),
        ("baseline_alarm_frame", "Baseline Alarm Frame"),
        ("baseline_lead_frames", "Baseline Lead (Frames)"),
        ("baseline_lead_sec", "Baseline Lead (s)"),
        ("main_alarm_frame", "Main Alarm Frame"),
        ("main_lead_frames", "Main Lead (Frames)"),
        ("main_lead_sec", "Main Lead (s)"),
    ]
    write_csv_and_markdown_table(
        lead_rows,
        cols_lead,
        TABLES_DIR / "lead_time_per_video.csv",
        TABLES_DIR / "lead_time_per_video.md",
        "Per-Subclip Out-of-Fold Early Warning Lead Time (UMN-3Scenes)",
    )


def generate_figures_and_tables() -> None:
    """Generate all required comparison tables (CSV + Markdown) and figures from executed results."""
    main_data = json.loads((RESULTS_DIR / "main_experiments.json").read_text(encoding="utf-8"))
    abl_path = RESULTS_DIR / "ablations.json"
    abl_data = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else None
    dens_data = json.loads((RESULTS_DIR / "density_metrics.json").read_text(encoding="utf-8"))

    _write_benchmark_comparison_tables(main_data, abl_data)

    u3_split = main_data["umn_3scenes_subclip_split"]
    plot_confusion_matrices(
        {
            "Baseline (Global)": u3_split["baseline_global"]["representative_cm"],
            "Main (Per-Region)": u3_split["main_per_region"]["representative_cm"],
        },
        FIG_DIR / "confusion_matrices.png",
    )
    plot_training_curves(
        {
            "Baseline (Global Features)": u3_split["baseline_global"]["representative_history"],
            "Main (Per-Region Spatio-Temporal)": u3_split["main_per_region"]["representative_history"],
        },
        FIG_DIR / "training_curves.png",
    )
    plot_lead_time_comparison(
        main_data["umn_3scenes_all11_out_of_fold_lead_times"]["baseline_per_video"],
        main_data["umn_3scenes_all11_out_of_fold_lead_times"]["main_per_video"],
        FIG_DIR / "lead_time_histogram.png",
    )
    if abl_data is not None:
        plot_ablation_summary(abl_data, FIG_DIR / "ablation_summary.png")

    consolidated = {
        "density_estimator": dens_data["test_metrics"],
        "main_comparison": main_data["umn_3scenes_subclip_split"],
        "umn_courtyard_mall": main_data["umn_courtyard_mall_split"],
        "cross_dataset": main_data["cross_dataset"],
        "wilcoxon_test": main_data["wilcoxon_tests"],
    }
    (RESULTS_DIR / "experiment_summary.json").write_text(json.dumps(consolidated, indent=2), encoding="utf-8")
    print("[figures] Generated all CSV/Markdown tables in results/tables/ and figures in results/figures/")


def run_severity_stage() -> dict[str, Any]:
    """Train on ALL data/processed/train/ photos (balanced) and videos (3-class), evaluate on test/."""
    from torch.utils.data import TensorDataset, WeightedRandomSampler
    from src.datasets import extract_and_cache_severity_folders
    from src.density import DENSITY_SCALE, evaluate_density_regressor

    set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ("normal", "moderate", "extreme")

    # 1. Train ScratchDensityRegressor on balanced train/ photos (CUHK Mall + ShanghaiTech + UCF-QNRF)
    print("[severity] Loading data/processed/{train,test}/{normal,moderate,extreme}/images_counting.npz...")
    tr_imgs, tr_dmaps, tr_cls = [], [], []
    te_imgs, te_dmaps, te_cnts = [], [], []
    for cid, cls in enumerate(classes):
        with np.load(PROC_DIR / "train" / cls / "images_counting.npz") as z:
            tr_imgs.append(z["imgs"].astype(np.float32) / 255.0)
            tr_dmaps.append(z["dmaps"].astype(np.float32))
            tr_cls.append(np.full(len(z["counts"]), cid, dtype=np.int64))
        with np.load(PROC_DIR / "test" / cls / "images_counting.npz") as z:
            te_imgs.append(z["imgs"].astype(np.float32) / 255.0)
            te_dmaps.append(z["dmaps"].astype(np.float32))
            te_cnts.append(z["counts"].astype(np.float32))

    x_tr = torch.from_numpy(np.concatenate(tr_imgs, axis=0))
    y_tr = torch.from_numpy(np.concatenate(tr_dmaps, axis=0))
    c_tr = np.concatenate(tr_cls, axis=0)
    x_te = torch.from_numpy(np.concatenate(te_imgs, axis=0))
    y_te = torch.from_numpy(np.concatenate(te_dmaps, axis=0))
    cnt_te = torch.from_numpy(np.concatenate(te_cnts, axis=0))

    cls_counts = np.bincount(c_tr, minlength=3).astype(np.float64)
    sample_weights = torch.from_numpy(1.0 / cls_counts[c_tr]).double()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(c_tr), replacement=True)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=32, sampler=sampler)
    te_loader = DataLoader(TensorDataset(x_te, y_te, cnt_te), batch_size=64, shuffle=False)

    dens_ckpt = CKPT_DIR / "density_regressor_all.pt"
    dens_model = ScratchDensityRegressor(base_channels=32).to(device)
    if dens_ckpt.exists():
        print(f"[severity] Loading cached {dens_ckpt}...")
        dens_model.load_state_dict(torch.load(dens_ckpt, map_location=device, weights_only=True))
    else:
        opt = torch.optim.AdamW(dens_model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
        mse_fn = nn.MSELoss()
        l1_fn = nn.L1Loss()

        t0 = time.time()
        print(f"[severity] Training ScratchDensityRegressor on {len(x_tr)} balanced train photos (12 epochs)...")
        for ep in range(1, 13):
            dens_model.train()
            for imgs_b, dmaps_b in tr_loader:
                imgs_b, dmaps_b = imgs_b.to(device), dmaps_b.to(device)
                opt.zero_grad()
                pred = dens_model(imgs_b)
                loss = mse_fn(pred * DENSITY_SCALE, dmaps_b * DENSITY_SCALE) + 0.05 * l1_fn(
                    pred.sum(dim=(1, 2, 3)), dmaps_b.sum(dim=(1, 2, 3))
                )
                loss.backward()
                nn.utils.clip_grad_norm_(dens_model.parameters(), 5.0)
                opt.step()
            sched.step()
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(dens_model.state_dict(), dens_ckpt)
        print(f"[severity] DensityRegressor trained in {time.time() - t0:.1f}s")

    dens_test_metrics = evaluate_density_regressor(dens_model, te_loader, device)
    print(f"[severity] DensityRegressor test MAE={dens_test_metrics['MAE']}, RMSE={dens_test_metrics['RMSE']}")

    # 2. Train 3-class HybridStampedeModel on ALL 232 train/val videos, test on ALL 55 test videos
    t1 = time.time()
    tr_recs, va_recs, te_recs = extract_and_cache_severity_folders(
        raw_dir=RAW_DIR,
        cache_path=PROC_DIR / "train" / "normal" / "videos_features.npz",
        density_model=dens_model,
        img_size=84,
        frame_stride=2,
        clip_len=16,
        grid_size=7,
        device=device,
    )
    print(f"[severity] 3-class video clips: train={len(tr_recs)}, val={len(va_recs)}, test={len(te_recs)}")

    cfg = load_default_config()
    model_cfg = cfg["model"].copy()
    model_cfg["num_classes"] = 3
    train_cfg = cfg["training"].copy()
    train_cfg["epochs"] = 12
    train_cfg["batch_size"] = 32

    run = train_and_evaluate_single_run(
        tr_recs,
        va_recs,
        te_recs,
        model_type="hybrid",
        feature_mode="per_region_spatiotemporal",
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        seed=42,
    )
    torch.save(run["model"].state_dict(), CKPT_DIR / "severity_3class_hybrid.pt")

    # Compute train accuracy on train clips & video-level aggregated test metrics
    norm_tr = FeatureNormalizer().fit(tr_recs)
    tr_eval_ds = CrowdClipDataset(tr_recs, norm_tr, feature_mode="per_region_spatiotemporal", augment=False, seed=42)
    tr_pred = predict_dataset(run["model"], tr_eval_ds, batch_size=32, device=device)
    train_acc = round(float(accuracy_score(tr_pred["labels"], np.argmax(tr_pred["probs"], axis=1))), 4)

    summary = {
        "classes": list(classes),
        "density_all_train_photos": len(x_tr),
        "density_all_test_photos": len(x_te),
        "density_test_metrics": dens_test_metrics,
        "video_train_clips": len(tr_recs),
        "video_val_clips": len(va_recs),
        "video_test_clips": len(te_recs),
        "train_accuracy": train_acc,
        "best_val_macro_f1": run["best_val_f1"],
        "video_test_metrics": run["test_metrics"],
        "history": run["history"],
    }
    (RESULTS_DIR / "severity_3class_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[severity] 3-class Hybrid done in {time.time() - t1:.1f}s -> "
        f"train Acc={train_acc}, test Acc={run['test_metrics']['accuracy']}, "
        f"Macro-F1={run['test_metrics']['macro_f1']}, CM={run['test_metrics']['confusion_matrix']}"
    )
    return summary


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    parser = argparse.ArgumentParser(description="Hybrid Spatio-Temporal Stampede Detection Pipeline")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["prepare", "smoke", "main", "ablations", "figures", "severity", "all"],
    )
    args = parser.parse_args()

    if args.stage == "severity":
        run_severity_stage()
        return

    if args.stage in {"prepare", "smoke", "main", "ablations", "all"}:
        _, umn3_cache, mall_cache = prepare_all_caches()

    if args.stage in {"smoke", "all"}:
        run_smoke_stage(umn3_cache)

    if args.stage in {"main", "all"}:
        run_main_experiments(umn3_cache, mall_cache)

    if args.stage in {"ablations", "all"}:
        run_ablations_stage(umn3_cache)

    if args.stage in {"figures", "all"}:
        generate_figures_and_tables()


if __name__ == "__main__":
    main()

