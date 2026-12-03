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
import time
from pathlib import Path
from typing import Any

import numpy as np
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
    extract_and_cache_severity_folders,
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
from src.models import HybridStampedeModel, ScratchCNNLSTM
from src.visualize import (
    plot_ablation_summary,
    plot_confusion_matrices,
    plot_lead_time_comparison,
    plot_training_curves,
    render_risk_heatmap_overlays,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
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


def prepare_all_caches(img_size: int = 84, frame_stride: int = 2) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run Stage 1/2 preparation: populate data/processed/{normal,moderate,extreme}/{images_counting.npz, videos_features.npz}."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_or_load_severity_counting_caches(raw_dir=RAW_DIR, proc_dir=PROC_DIR)
    density_model, density_metrics = load_or_train_density_model(device)

    umn3_cache = extract_and_cache_subclips(
        UMN_3SCENES_SUBCLIPS,
        raw_dir=RAW_DIR,
        cache_path=PROC_DIR / "normal" / "videos_features.npz",
        density_model=density_model,
        img_size=img_size,
        frame_stride=frame_stride,
        device=device,
    )
    mall_cache = extract_and_cache_subclips(
        UMN_COURTYARD_MALL_SUBCLIPS,
        raw_dir=RAW_DIR,
        cache_path=PROC_DIR / "normal" / "videos_features.npz",
        density_model=density_model,
        img_size=img_size,
        frame_stride=frame_stride,
        device=device,
    )
    return density_metrics, umn3_cache, mall_cache


def build_model(
    model_type: str,
    model_cfg: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    """Instantiate a randomly-initialized HybridStampedeModel or ScratchCNNLSTM."""
    if model_type == "hybrid":
        model = HybridStampedeModel(
            in_channels=int(model_cfg.get("in_channels", 4)),
            grid_size=int(model_cfg.get("grid_size", 7)),
            token_dim=int(model_cfg.get("token_dim", 96)),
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
    elif model_type == "cnn_lstm":
        model = ScratchCNNLSTM(
            in_channels=int(model_cfg.get("in_channels", 4)),
            grid_size=int(model_cfg.get("grid_size", 7)),
            hidden_dim=int(model_cfg.get("token_dim", 96)),
            num_classes=int(model_cfg.get("num_classes", 2)),
            dropout=float(model_cfg.get("dropout", 0.15)),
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
    by_vid: dict[str, dict[str, Any]] = {}
    pos_probs = pred_dict["probs"][:, 1]
    for i, vid in enumerate(pred_dict["video_ids"]):
        if vid not in by_vid:
            by_vid[vid] = {
                "video_id": vid,
                "fps": pred_dict["fps"][i],
                "frame_indices": [],
                "frame_labels": [],
                "risk_scores": [],
            }
        end_f = pred_dict["end_frames"][i]
        onset_f = pred_dict["onsets"][i]
        # True frame label at clip end frame relative to ground-truth onset
        frame_lbl = 1 if end_f >= onset_f else 0
        by_vid[vid]["frame_indices"].append(end_f)
        by_vid[vid]["frame_labels"].append(frame_lbl)
        by_vid[vid]["risk_scores"].append(float(pos_probs[i]))
    return list(by_vid.values())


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

    # Compute square-root stabilized inverse class weights strictly from training labels
    train_y = (
        train_label_override
        if train_label_override is not None
        else np.array([r["label"] for r in train_records], dtype=np.int64)
    )
    class_counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    raw_weights = np.sum(class_counts) / (num_classes * np.maximum(class_counts, 1.0))
    class_weights = np.sqrt(raw_weights)
    class_weights_t = torch.from_numpy(class_weights).float().to(device)

    ce_loss_fn = nn.CrossEntropyLoss(
        weight=class_weights_t,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.05)),
    )
    bce_region_fn = nn.BCEWithLogitsLoss()
    reg_weight = float(train_cfg.get("region_loss_weight", 0.3))

    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-2))
    epochs = int(train_cfg.get("epochs", 12))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 2))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(warmup_epochs, 1))
        progress = float(ep - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            vis = batch["visual"].to(device)
            feats = batch["region_features"].to(device)
            reg_t = batch["region_target"].to(device)
            lbl = batch["label"].to(device)

            optimizer.zero_grad()
            out = model(vis, feats)
            c_loss = ce_loss_fn(out["clip_logits"], lbl)
            r_loss = bce_region_fn(out["region_logits"], reg_t)
            loss = c_loss + reg_weight * r_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(lbl)

        scheduler.step()
        tr_loss = total_loss / max(len(train_ds), 1)

        val_pred = predict_dataset(model, val_ds, batch_size=batch_size, device=device)
        if num_classes == 2:
            val_yhat = (val_pred["probs"][:, 1] >= 0.5).astype(np.int64)
            val_m = compute_classification_metrics(val_pred["labels"], val_yhat)
            val_f1 = val_m["f1"]
        else:
            val_yhat = np.argmax(val_pred["probs"], axis=1)
            from sklearn.metrics import f1_score
            val_f1 = float(f1_score(val_pred["labels"], val_yhat, average="macro", zero_division=0))

        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_f1": round(val_f1, 4)})
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_pred_final = predict_dataset(model, val_ds, batch_size=batch_size, device=device)
    test_pred_final = predict_dataset(model, test_ds, batch_size=batch_size, device=device)

    if num_classes == 2:
        opt_th = select_optimal_threshold_on_val(val_pred_final["labels"], val_pred_final["probs"][:, 1])
        test_yhat = (test_pred_final["probs"][:, 1] >= opt_th).astype(np.int64)
        test_metrics = compute_classification_metrics(test_pred_final["labels"], test_yhat)
        lead_records = build_video_lead_records(test_pred_final, test_records)
        lead_summary = summarize_lead_times(lead_records, threshold=opt_th, fps=30.0)
    else:
        opt_th = 0.5
        test_yhat = np.argmax(test_pred_final["probs"], axis=1)
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        test_metrics = {
            "accuracy": round(float(accuracy_score(test_pred_final["labels"], test_yhat)), 4),
            "macro_f1": round(float(f1_score(test_pred_final["labels"], test_yhat, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(test_pred_final["labels"], test_yhat, labels=[0, 1, 2, 3]).tolist(),
        }
        lead_summary = {}

    return {
        "seed": seed,
        "threshold": opt_th,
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
    tr_recs = build_clips_from_subclips(umn3_cache, ["umn_s1_c1", "umn_s2_c1"], clip_len=16, clip_step=8, grid_size=7)
    va_recs = build_clips_from_subclips(umn3_cache, ["umn_s3_c1"], clip_len=16, clip_step=8, grid_size=7)
    te_recs = build_clips_from_subclips(umn3_cache, ["umn_s1_c2"], clip_len=16, clip_step=8, grid_size=7)

    model_cfg = {"in_channels": 4, "grid_size": 7, "token_dim": 64, "vit_depth": 2, "vit_heads": 4}
    train_cfg = {"epochs": 2, "warmup_epochs": 1, "batch_size": 16, "lr": 1e-3}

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


def run_main_experiments(umn3_cache: dict[str, Any], mall_cache: dict[str, Any]) -> dict[str, Any]:
    """Run all primary multi-seed comparisons, LOSO scene CV, cross-dataset tests, and Wilcoxon test."""
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    model_cfg = cfg["model"].copy()
    model_cfg["token_dim"] = 64
    train_cfg = cfg["training"].copy()
    train_cfg["epochs"] = 8
    train_cfg["batch_size"] = 32
    seeds: list[int] = train_cfg["seeds"]  # [42, 123, 2024]

    # 1. UMN_3Scenes Standard Sub-Clip Split (disjoint sub-clips across all 3 scenes)
    tr_vids = ["umn_s1_c1", "umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c5", "umn_s3_c1", "umn_s3_c2"]
    va_vids = ["umn_s2_c4", "umn_s3_c3"]
    te_vids = ["umn_s1_c2", "umn_s2_c6"]

    tr_recs = build_clips_from_subclips(umn3_cache, tr_vids, clip_len=16, clip_step=8, grid_size=7)
    va_recs = build_clips_from_subclips(umn3_cache, va_vids, clip_len=16, clip_step=8, grid_size=7)
    te_recs = build_clips_from_subclips(umn3_cache, te_vids, clip_len=16, clip_step=4, grid_size=7)

    print(f"[main] UMN_3Scenes clips: train={len(tr_recs)}, val={len(va_recs)}, test={len(te_recs)}")

    progress_path = RESULTS_DIR / "main_progress.json"
    progress: dict[str, Any] = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}

    def _save_progress() -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")

    if "umn_3scenes_subclip_split" in progress and (CKPT_DIR / "main_hybrid_seed42.pt").exists():
        print("  -> Reusing cached UMN_3Scenes sub-clip split results from main_progress.json")
        u3_split = progress["umn_3scenes_subclip_split"]
    else:
        baseline_runs = []
        main_runs = []
        cnnlstm_runs = []

        for s in seeds:
            t0 = time.time()
            print(f"  -> Running UMN_3Scenes seed={s} (Baseline, Main, CNN-LSTM)...")
            b_run = train_and_evaluate_single_run(
                tr_recs, va_recs, te_recs, "hybrid", "global_baseline", model_cfg, train_cfg, seed=s
            )
            m_run = train_and_evaluate_single_run(
                tr_recs, va_recs, te_recs, "hybrid", "per_region_spatiotemporal", model_cfg, train_cfg, seed=s
            )
            c_run = train_and_evaluate_single_run(
                tr_recs, va_recs, te_recs, "cnn_lstm", "global_baseline", model_cfg, train_cfg, seed=s
            )
            baseline_runs.append(b_run)
            main_runs.append(m_run)
            cnnlstm_runs.append(c_run)
            print(f"     done in {time.time() - t0:.1f}s (Main F1={m_run['test_metrics']['f1']}, Base F1={b_run['test_metrics']['f1']})")

        # Save best Main model checkpoint and render qualitative heatmap overlay on test clip umn_s1_c2
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(main_runs[0]["model"].state_dict(), CKPT_DIR / "main_hybrid_seed42.pt")
        torch.save(baseline_runs[0]["model"].state_dict(), CKPT_DIR / "baseline_hybrid_seed42.pt")

        te_pred0 = main_runs[0]["test_predictions"]
        s1_c2_frames = [r["end_bgr_frame"] for r in te_recs if r["video_id"] == "umn_s1_c2"]
        s1_c2_idx = [i for i, vid in enumerate(te_pred0["video_ids"]) if vid == "umn_s1_c2"]
        s1_c2_onset = int(te_pred0["onsets"][s1_c2_idx[0]]) if s1_c2_idx else 1330
        render_risk_heatmap_overlays(
            frames_bgr=s1_c2_frames,
            region_maps=[te_pred0["region_probs"][i] for i in s1_c2_idx],
            frame_indices=[te_pred0["end_frames"][i] for i in s1_c2_idx],
            gt_labels=[int(te_pred0["labels"][i]) for i in s1_c2_idx],
            clip_probs=[float(te_pred0["probs"][i, 1]) for i in s1_c2_idx],
            onset_frame=s1_c2_onset,
            out_avi_path=FIG_DIR / "risk_heatmap_overlay_umn_s1_c2.avi",
            out_contact_png_path=FIG_DIR / "heatmap_contact_sheet.png",
        )
        u3_split = {
            "baseline_global": aggregate_seed_runs(baseline_runs),
            "main_per_region": aggregate_seed_runs(main_runs),
            "reference_cnn_lstm": aggregate_seed_runs(cnnlstm_runs),
        }
        progress["umn_3scenes_subclip_split"] = u3_split
        _save_progress()

    # 2. Leave-One-Scene-Out (3-Fold Scene Cross-Validation on UMN_3Scenes across 3 seeds = 9 paired runs)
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
    paired_baseline_f1s: list[float] = list(u3_split["baseline_global"]["f1_per_seed"])
    paired_main_f1s: list[float] = list(u3_split["main_per_region"]["f1_per_seed"])
    all_loso_b_video_leads: list[dict[str, Any]] = []
    all_loso_m_video_leads: list[dict[str, Any]] = []

    for fold in scene_folds:
        fname = fold["fold_name"]
        if fname in loso_results:
            print(f"  -> Reusing cached LOSO {fname}")
            paired_baseline_f1s.extend(loso_results[fname]["baseline"]["f1_per_seed"])
            paired_main_f1s.extend(loso_results[fname]["main"]["f1_per_seed"])
            all_loso_b_video_leads.extend(loso_results[fname]["baseline"]["representative_per_video_lead"])
            all_loso_m_video_leads.extend(loso_results[fname]["main"]["representative_per_video_lead"])
            continue

        t0 = time.time()
        print(f"  -> Running LOSO {fname} (3 seeds, Baseline & Main)...")
        f_tr = build_clips_from_subclips(umn3_cache, fold["train"], clip_len=16, clip_step=8, grid_size=7)
        f_va = build_clips_from_subclips(umn3_cache, fold["val"], clip_len=16, clip_step=8, grid_size=7)
        f_te = build_clips_from_subclips(umn3_cache, fold["test"], clip_len=16, clip_step=4, grid_size=7)

        f_b_runs = []
        f_m_runs = []
        for s in seeds:
            fb = train_and_evaluate_single_run(
                f_tr, f_va, f_te, "hybrid", "global_baseline", model_cfg, train_cfg, seed=s
            )
            fm = train_and_evaluate_single_run(
                f_tr, f_va, f_te, "hybrid", "per_region_spatiotemporal", model_cfg, train_cfg, seed=s
            )
            f_b_runs.append(fb)
            f_m_runs.append(fm)
            paired_baseline_f1s.append(fb["test_metrics"]["f1"])
            paired_main_f1s.append(fm["test_metrics"]["f1"])

        all_loso_b_video_leads.extend(f_b_runs[0]["lead_time"].get("per_video", []))
        all_loso_m_video_leads.extend(f_m_runs[0]["lead_time"].get("per_video", []))
        loso_results[fname] = {
            "baseline": aggregate_seed_runs(f_b_runs),
            "main": aggregate_seed_runs(f_m_runs),
        }
        progress["umn_3scenes_loso_cv"] = loso_results
        _save_progress()
        print(f"     done {fname} in {time.time() - t0:.1f}s")

    # 3. Dataset 2: UMN_Courtyard_Mall within-dataset split (3 seeds)
    m_tr = build_clips_from_subclips(
        mall_cache, ["mall_seg_1", "mall_seg_2", "mall_seg_3", "mall_seg_4"], clip_len=16, clip_step=8, grid_size=7
    )
    m_va = build_clips_from_subclips(mall_cache, ["mall_seg_5"], clip_len=16, clip_step=8, grid_size=7)
    m_te = build_clips_from_subclips(mall_cache, ["mall_seg_6"], clip_len=16, clip_step=4, grid_size=7)

    if "umn_courtyard_mall_split" in progress:
        print("  -> Reusing cached UMN_Courtyard_Mall split results")
        mall_split = progress["umn_courtyard_mall_split"]
        paired_baseline_f1s.extend(mall_split["baseline_global"]["f1_per_seed"])
        paired_main_f1s.extend(mall_split["main_per_region"]["f1_per_seed"])
    else:
        t0 = time.time()
        print(f"  -> Running UMN_Courtyard_Mall split (train={len(m_tr)}, val={len(m_va)}, test={len(m_te)})...")
        mall_b_runs = []
        mall_m_runs = []
        for s in seeds:
            mb = train_and_evaluate_single_run(
                m_tr, m_va, m_te, "hybrid", "global_baseline", model_cfg, train_cfg, seed=s
            )
            mm = train_and_evaluate_single_run(
                m_tr, m_va, m_te, "hybrid", "per_region_spatiotemporal", model_cfg, train_cfg, seed=s
            )
            mall_b_runs.append(mb)
            mall_m_runs.append(mm)
            paired_baseline_f1s.append(mb["test_metrics"]["f1"])
            paired_main_f1s.append(mm["test_metrics"]["f1"])
        mall_split = {
            "baseline_global": aggregate_seed_runs(mall_b_runs),
            "main_per_region": aggregate_seed_runs(mall_m_runs),
        }
        progress["umn_courtyard_mall_split"] = mall_split
        _save_progress()
        print(f"     done Mall split in {time.time() - t0:.1f}s")

    # 4. Cross-Dataset Generalization Test (Train on UMN_3Scenes -> Test on UMN_Courtyard_Mall, and vice versa)
    if "cross_dataset" in progress:
        print("  -> Reusing cached cross-dataset results")
        cross_data = progress["cross_dataset"]
    else:
        t0 = time.time()
        print("  -> Running Cross-Dataset Generalization (UMN_3Scenes <-> UMN_Courtyard_Mall)...")
        all_mall_te = m_tr + m_va + m_te
        all_umn3_te = tr_recs + va_recs + te_recs
        cross_u2m_b = []
        cross_u2m_m = []
        cross_m2u_b = []
        cross_m2u_m = []
        for s in seeds:
            cross_u2m_b.append(
                train_and_evaluate_single_run(
                    tr_recs, va_recs, all_mall_te, "hybrid", "global_baseline", model_cfg, train_cfg, seed=s
                )
            )
            cross_u2m_m.append(
                train_and_evaluate_single_run(
                    tr_recs, va_recs, all_mall_te, "hybrid", "per_region_spatiotemporal", model_cfg, train_cfg, seed=s
                )
            )
            cross_m2u_b.append(
                train_and_evaluate_single_run(
                    m_tr, m_va, all_umn3_te, "hybrid", "global_baseline", model_cfg, train_cfg, seed=s
                )
            )
            cross_m2u_m.append(
                train_and_evaluate_single_run(
                    m_tr, m_va, all_umn3_te, "hybrid", "per_region_spatiotemporal", model_cfg, train_cfg, seed=s
                )
            )
        cross_data = {
            "train_umn3_test_courtyard_mall": {
                "baseline_global": aggregate_seed_runs(cross_u2m_b),
                "main_per_region": aggregate_seed_runs(cross_u2m_m),
            },
            "train_courtyard_mall_test_umn3": {
                "baseline_global": aggregate_seed_runs(cross_m2u_b),
                "main_per_region": aggregate_seed_runs(cross_m2u_m),
            },
        }
        progress["cross_dataset"] = cross_data
        _save_progress()
        print(f"     done cross-dataset in {time.time() - t0:.1f}s")

    # 5. Paired Wilcoxon Signed-Rank Test between Baseline and Main
    wilcoxon_f1 = run_paired_wilcoxon_test(paired_baseline_f1s, paired_main_f1s)
    b_lead_vals = [float(r.get("lead_time_frames") or 0) for r in all_loso_b_video_leads if r.get("has_clear_onset")]
    m_lead_vals = [float(r.get("lead_time_frames") or 0) for r in all_loso_m_video_leads if r.get("has_clear_onset")]
    wilcoxon_lead = run_paired_wilcoxon_test(b_lead_vals, m_lead_vals)

    # 6. Optional Secondary Task: WEAK Self-Derived 4-Class Evaluation (strictly separate, circularity warning)
    tr_feat_arr = np.stack([r["region_features"] for r in tr_recs], axis=0)
    va_feat_arr = np.stack([r["region_features"] for r in va_recs], axis=0)
    te_feat_arr = np.stack([r["region_features"] for r in te_recs], axis=0)
    weak_thresh = fit_weak_4class_thresholds(tr_feat_arr)
    y4_tr = derive_weak_4class_labels(tr_feat_arr, weak_thresh)
    y4_va = derive_weak_4class_labels(va_feat_arr, weak_thresh)
    y4_te = derive_weak_4class_labels(te_feat_arr, weak_thresh)

    cfg_4c = model_cfg.copy()
    cfg_4c["num_classes"] = 4
    weak_4c_run = train_and_evaluate_single_run(
        tr_recs,
        va_recs,
        te_recs,
        model_type="hybrid",
        feature_mode="per_region_spatiotemporal",
        model_cfg=cfg_4c,
        train_cfg=train_cfg,
        seed=42,
        train_label_override=y4_tr,
        val_label_override=y4_va,
        test_label_override=y4_te,
    )
    weak_4class_summary = {
        "label_type": "WEAK_SELF_DERIVED_4CLASS (0=normal, 1=moderate, 2=dense, 3=risky)",
        "circularity_warning": (
            "WARNING: These 4-class labels are self-derived from training-split density and motion speed "
            "percentiles (features that the model also observes). High accuracy/F1 reflects feature-threshold "
            "consistency (circular supervision) and is never mixed into primary binary ground-truth results."
        ),
        "thresholds_fit_on_train": weak_thresh,
        "test_metrics": weak_4c_run["test_metrics"],
    }
    (RESULTS_DIR / "weak_4class_results.json").write_text(json.dumps(weak_4class_summary, indent=2), encoding="utf-8")

    summary = {
        "umn_3scenes_subclip_split": u3_split,
        "umn_3scenes_loso_cv": loso_results,
        "umn_3scenes_all11_out_of_fold_lead_times": {
            "baseline_per_video": all_loso_b_video_leads,
            "main_per_video": all_loso_m_video_leads,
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
    base_cfg = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    abl_cfg = yaml.safe_load((REPO_ROOT / "configs" / "ablations.yaml").read_text(encoding="utf-8"))["ablations"]

    tr_vids = ["umn_s1_c1", "umn_s2_c1", "umn_s2_c2", "umn_s2_c3", "umn_s2_c5", "umn_s3_c1", "umn_s3_c2"]
    va_vids = ["umn_s2_c4", "umn_s3_c3"]
    te_vids = ["umn_s1_c2", "umn_s2_c6"]

    seeds: list[int] = [42, 123, 2024]
    base_model_cfg = base_cfg["model"].copy()
    base_model_cfg["token_dim"] = 64
    train_cfg = base_cfg["training"].copy()
    train_cfg["epochs"] = 8
    train_cfg["batch_size"] = 32

    # Cache clip sets by (clip_len, grid_size, region_mode) so we only slice once per geometry
    clip_sets_cache: dict[tuple[int, int, str], tuple[list[Any], list[Any], list[Any]]] = {}

    def get_clips(c_len: int, g_sz: int, r_mode: str) -> tuple[list[Any], list[Any], list[Any]]:
        key = (c_len, g_sz, r_mode)
        if key not in clip_sets_cache:
            clip_sets_cache[key] = (
                build_clips_from_subclips(umn3_cache, tr_vids, clip_len=c_len, clip_step=8, grid_size=g_sz, region_mode=r_mode),
                build_clips_from_subclips(umn3_cache, va_vids, clip_len=c_len, clip_step=8, grid_size=g_sz, region_mode=r_mode),
                build_clips_from_subclips(umn3_cache, te_vids, clip_len=c_len, clip_step=4, grid_size=g_sz, region_mode=r_mode),
            )
        return clip_sets_cache[key]

    abl_progress_path = RESULTS_DIR / "ablations_progress.json"
    ablation_rows: list[dict[str, Any]] = (
        json.loads(abl_progress_path.read_text(encoding="utf-8")) if abl_progress_path.exists() else []
    )
    done_names = {r["name"] for r in ablation_rows}

    # Include Main full reference row first
    main_ref_name = "Main (Full Hybrid, G=7, L=4, T=16)"
    if main_ref_name not in done_names:
        tr_0, va_0, te_0 = get_clips(16, 7, "grid")
        main_ref_runs = [
            train_and_evaluate_single_run(
                tr_0, va_0, te_0, "hybrid", "per_region_spatiotemporal", base_model_cfg, train_cfg, seed=s
            )
            for s in seeds
        ]
        main_agg = aggregate_seed_runs(main_ref_runs)
        ablation_rows.append(
            {
                "name": main_ref_name,
                "description": "Full per-region spatio-temporal hybrid model",
                **main_agg,
            }
        )
        abl_progress_path.write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")

    for abl_key, spec in abl_cfg.items():
        if abl_key in done_names:
            print(f"[ablation] Reusing cached {abl_key}")
            continue
        t0 = time.time()
        print(f"[ablation] Running {abl_key}: {spec['description']}...")
        m_cfg = base_model_cfg.copy()
        if "model" in spec:
            m_cfg.update(spec["model"])
        c_len = int(spec.get("data", {}).get("clip_len", 16))
        g_sz = int(m_cfg.get("grid_size", 7))
        r_mode = str(spec.get("region_mode", "grid"))
        drop_f = spec.get("drop_features", None)

        tr_c, va_c, te_c = get_clips(c_len, g_sz, r_mode)
        runs = [
            train_and_evaluate_single_run(
                tr_c,
                va_c,
                te_c,
                "hybrid",
                "per_region_spatiotemporal",
                m_cfg,
                train_cfg,
                seed=s,
                drop_features=drop_f,
            )
            for s in seeds
        ]
        agg = aggregate_seed_runs(runs)
        ablation_rows.append(
            {
                "name": abl_key,
                "description": spec["description"],
                **agg,
            }
        )
        abl_progress_path.write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")
        print(f"           done {abl_key} in {time.time() - t0:.1f}s (F1={agg['f1_mean']})")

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

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in rows:
            writer.writerow([r.get(k, "") for k in keys])

    lines = [f"# {title}\n", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_figures_and_tables() -> None:
    """Generate all required comparison tables (CSV + Markdown) and figures from executed results."""
    main_data = json.loads((RESULTS_DIR / "main_experiments.json").read_text(encoding="utf-8"))
    abl_path = RESULTS_DIR / "ablations.json"
    abl_data = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else None
    dens_data = json.loads((RESULTS_DIR / "density_metrics.json").read_text(encoding="utf-8"))

    # 1. Main comparison table (UMN-3Scenes & UMN-Courtyard-Mall)
    u3 = main_data["umn_3scenes_subclip_split"]
    um = main_data["umn_courtyard_mall_split"]

    def fmt_row(dataset_label: str, model_label: str, d: dict[str, Any]) -> dict[str, str]:
        lf = f"{d['lead_frames_mean']} ± {d['lead_frames_std']} (med {d['lead_frames_median']})" if d.get("lead_frames_mean") is not None else "N/A"
        ls = f"{d['lead_seconds_mean']} ± {d['lead_seconds_std']}s" if d.get("lead_seconds_mean") is not None else "N/A"
        return {
            "dataset": dataset_label,
            "model": model_label,
            "accuracy": f"{d['accuracy_mean']:.4f} ± {d['accuracy_std']:.4f}",
            "precision": f"{d['precision_mean']:.4f} ± {d['precision_std']:.4f}",
            "recall": f"{d['recall_mean']:.4f} ± {d['recall_std']:.4f}",
            "f1": f"{d['f1_mean']:.4f} ± {d['f1_std']:.4f}",
            "far": f"{d['false_alarm_rate_mean']:.4f} ± {d['false_alarm_rate_std']:.4f}",
            "lead_frames": lf,
            "lead_sec": ls,
        }

    main_rows = [
        fmt_row("UMN-3Scenes (Sub-clip Split)", "Baseline (Hybrid Global Features)", u3["baseline_global"]),
        fmt_row("UMN-3Scenes (Sub-clip Split)", "Main (Hybrid Per-Region Spatio-Temporal)", u3["main_per_region"]),
        fmt_row("UMN-3Scenes (Sub-clip Split)", "Reference (Plain CNN-LSTM Global)", u3["reference_cnn_lstm"]),
        fmt_row("UMN-Courtyard-Mall (Segment Split)", "Baseline (Hybrid Global Features)", um["baseline_global"]),
        fmt_row("UMN-Courtyard-Mall (Segment Split)", "Main (Hybrid Per-Region Spatio-Temporal)", um["main_per_region"]),
    ]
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
    write_csv_and_markdown_table(
        main_rows,
        cols_main,
        TABLES_DIR / "main_comparison.csv",
        TABLES_DIR / "main_comparison.md",
        "Primary Comparison Table (3 Seeds, Real Data, Per Dataset)",
    )

    # 2. Leave-One-Scene-Out (LOSO) 3-Fold Scene Cross-Validation table
    loso_rows = []
    for fold_name, fold_d in main_data["umn_3scenes_loso_cv"].items():
        loso_rows.append(fmt_row(fold_name, "Baseline (Global Features)", fold_d["baseline"]))
        loso_rows.append(fmt_row(fold_name, "Main (Per-Region Spatio-Temporal)", fold_d["main"]))
    write_csv_and_markdown_table(
        loso_rows,
        cols_main,
        TABLES_DIR / "loso_cv_comparison.csv",
        TABLES_DIR / "loso_cv_comparison.md",
        "UMN-3Scenes Leave-One-Scene-Out (3-Fold Scene Cross-Validation, 3 Seeds)",
    )

    # 3. Cross-Dataset Generalization table
    cd = main_data["cross_dataset"]
    cd_rows = [
        fmt_row("Train UMN-3Scenes -> Test UMN-Courtyard-Mall", "Baseline (Global)", cd["train_umn3_test_courtyard_mall"]["baseline_global"]),
        fmt_row("Train UMN-3Scenes -> Test UMN-Courtyard-Mall", "Main (Per-Region)", cd["train_umn3_test_courtyard_mall"]["main_per_region"]),
        fmt_row("Train UMN-Courtyard-Mall -> Test UMN-3Scenes", "Baseline (Global)", cd["train_courtyard_mall_test_umn3"]["baseline_global"]),
        fmt_row("Train UMN-Courtyard-Mall -> Test UMN-3Scenes", "Main (Per-Region)", cd["train_courtyard_mall_test_umn3"]["main_per_region"]),
    ]
    write_csv_and_markdown_table(
        cd_rows,
        cols_main,
        TABLES_DIR / "cross_dataset.csv",
        TABLES_DIR / "cross_dataset.md",
        "Cross-Dataset Generalization Results (3 Seeds)",
    )

    # 4. Ablation study table (if ablations stage has run)
    if abl_data is not None:
        abl_rows_fmt = []
        for r in abl_data:
            abl_rows_fmt.append(
                {
                    "name": r["name"],
                    "description": r["description"],
                    "accuracy": f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}",
                    "precision": f"{r['precision_mean']:.4f} ± {r['precision_std']:.4f}",
                    "recall": f"{r['recall_mean']:.4f} ± {r['recall_std']:.4f}",
                    "f1": f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f}",
                    "far": f"{r['false_alarm_rate_mean']:.4f} ± {r['false_alarm_rate_std']:.4f}",
                    "lead_frames": f"{r['lead_frames_mean']} ± {r['lead_frames_std']}" if r.get("lead_frames_mean") is not None else "N/A",
                }
            )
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
            abl_rows_fmt,
            cols_abl,
            TABLES_DIR / "ablations.csv",
            TABLES_DIR / "ablations.md",
            "Ablation Study on Main Hybrid Spatio-Temporal Model (UMN-3Scenes, 3 Seeds)",
        )

    # 5. Per-video out-of-fold lead time table across all 11 UMN-3Scenes sub-clips
    b_vids = {r["video_id"]: r for r in main_data["umn_3scenes_all11_out_of_fold_lead_times"]["baseline_per_video"]}
    m_vids = {r["video_id"]: r for r in main_data["umn_3scenes_all11_out_of_fold_lead_times"]["main_per_video"]}
    lead_rows = []
    for vid in sorted(m_vids.keys()):
        br = b_vids.get(vid, {})
        mr = m_vids.get(vid, {})
        lead_rows.append(
            {
                "video_id": vid,
                "onset_frame": mr.get("onset_frame", ""),
                "baseline_alarm_frame": br.get("first_alarm_frame", ""),
                "baseline_lead_frames": br.get("lead_time_frames", ""),
                "baseline_lead_sec": br.get("lead_time_seconds", ""),
                "main_alarm_frame": mr.get("first_alarm_frame", ""),
                "main_lead_frames": mr.get("lead_time_frames", ""),
                "main_lead_sec": mr.get("lead_time_seconds", ""),
            }
        )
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

    # 6. Plot figures
    plot_confusion_matrices(
        {
            "Baseline (Global)": u3["baseline_global"]["representative_cm"],
            "Main (Per-Region)": u3["main_per_region"]["representative_cm"],
            "CNN-LSTM (Global)": u3["reference_cnn_lstm"]["representative_cm"],
        },
        FIG_DIR / "confusion_matrices.png",
    )
    plot_training_curves(
        {
            "Baseline (Global Features)": u3["baseline_global"]["representative_history"],
            "Main (Per-Region Spatio-Temporal)": u3["main_per_region"]["representative_history"],
            "Reference (CNN-LSTM Global)": u3["reference_cnn_lstm"]["representative_history"],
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

    # Save consolidated experiment_summary.json for notebook & README
    consolidated = {
        "density_estimator": dens_data["test_metrics"],
        "main_comparison": main_data["umn_3scenes_subclip_split"],
        "umn_courtyard_mall": main_data["umn_courtyard_mall_split"],
        "cross_dataset": main_data["cross_dataset"],
        "wilcoxon_test": main_data["wilcoxon_tests"],
    }
    (RESULTS_DIR / "experiment_summary.json").write_text(json.dumps(consolidated, indent=2), encoding="utf-8")
    print("[figures] Generated all CSV/Markdown tables in results/tables/ and figures in results/figures/")


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    parser = argparse.ArgumentParser(description="Hybrid Spatio-Temporal Stampede Detection Pipeline")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["prepare", "smoke", "main", "ablations", "figures", "all"],
    )
    args = parser.parse_args()

    if args.stage in {"prepare", "smoke", "main", "ablations", "all"}:
        _, umn3_cache, mall_cache = prepare_all_caches(img_size=84, frame_stride=2)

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

