"""3-class hybrid stampede detection training pipeline (`--stage severity`).

Trains the from-scratch ScratchDensityRegressor on balanced counting photos and
the 3-class HybridStampedeModel on curated video clips, saving checkpoints under
`checkpoints/`.
"""
from __future__ import annotations

import argparse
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import yaml

from src.datasets import (
    CrowdClipDataset,
    FeatureNormalizer,
    extract_and_cache_severity_folders,
    verify_no_split_leakage,
)
from src.density import DENSITY_SCALE, ScratchDensityRegressor, evaluate_density_regressor
from src.models import HybridStampedeModel

RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "training_and_testing" / "results"
CKPT_DIR = REPO_ROOT / "checkpoints"


def set_deterministic_seed(seed: int) -> None:
    """Set deterministic random seeds across NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_default_config() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))


def build_model(model_cfg: dict[str, Any], device: torch.device) -> HybridStampedeModel:
    """Instantiate a randomly-initialized HybridStampedeModel."""
    return HybridStampedeModel(
        in_channels=int(model_cfg.get("in_channels", 4)),
        grid_size=int(model_cfg.get("grid_size", 7)),
        token_dim=int(model_cfg.get("token_dim", 64)),
        vit_depth=int(model_cfg.get("vit_depth", 4)),
        vit_heads=int(model_cfg.get("vit_heads", 4)),
        temporal_mode=str(model_cfg.get("temporal_mode", "lstm")),
        fusion_mode=str(model_cfg.get("fusion_mode", "concat")),
        num_classes=int(model_cfg.get("num_classes", 3)),
        dropout=float(model_cfg.get("dropout", 0.15)),
        drop_path_rate=float(model_cfg.get("drop_path_rate", 0.1)),
        use_cnn_stem=bool(model_cfg.get("use_cnn_stem", True)),
        use_vit=bool(model_cfg.get("use_vit", True)),
        use_temporal=bool(model_cfg.get("use_temporal", True)),
        use_feature_branch=bool(model_cfg.get("use_feature_branch", True)),
    ).to(device)


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset: CrowdClipDataset,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run inference over a CrowdClipDataset and collect clip logits, probabilities, and region maps."""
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
        outputs = model(batch["visual"].to(device), batch["region_features"].to(device))
        all_logits.append(outputs["clip_logits"].cpu().numpy())
        all_probs.append(torch.softmax(outputs["clip_logits"], dim=-1).cpu().numpy())
        all_labels.append(batch["label"].numpy())
        all_reg_probs.append(outputs["region_probs"].cpu().numpy())
        all_vids.extend(batch["video_id"])
        all_end_frames.extend([int(x) for x in batch["end_frame_idx"]])
        all_onsets.extend([int(x) for x in batch["onset_frame"]])
        all_fps.extend([float(x) for x in batch["fps"]])

    return {
        "logits": np.concatenate(all_logits, axis=0),
        "probs": np.concatenate(all_probs, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "region_probs": np.concatenate(all_reg_probs, axis=0),
        "video_ids": all_vids,
        "end_frames": all_end_frames,
        "onsets": all_onsets,
        "fps": all_fps,
    }


def _compute_sqrt_class_weights(train_labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    class_counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    raw_weights = np.sum(class_counts) / (num_classes * np.maximum(class_counts, 1.0))
    return torch.from_numpy(np.sqrt(raw_weights)).float().to(device)


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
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
        loss = ce_loss_fn(outputs["clip_logits"], labels) + region_loss_weight * bce_region_fn(
            outputs["region_logits"], region_target
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        batch_size = len(labels)
        total_loss += float(loss.item()) * batch_size
        num_samples += batch_size
    return total_loss / max(num_samples, 1)


def train_and_evaluate_single_run(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Train HybridStampedeModel from scratch with fixed seed and evaluate on val and test splits."""
    verify_no_split_leakage(train_records, val_records, test_records)
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    normalizer = FeatureNormalizer().fit(train_records)
    train_ds = CrowdClipDataset(train_records, normalizer, augment=True, seed=seed)
    val_ds = CrowdClipDataset(val_records, normalizer, augment=False, seed=seed)
    test_ds = CrowdClipDataset(test_records, normalizer, augment=False, seed=seed)

    batch_size = int(train_cfg.get("batch_size", 32))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = build_model(model_cfg, device)
    num_classes = int(model_cfg.get("num_classes", 3))
    train_labels = np.array([record["label"] for record in train_records], dtype=np.int64)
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
        val_yhat = np.argmax(val_pred["probs"], axis=1)
        val_f1 = float(f1_score(val_pred["labels"], val_yhat, average="macro", zero_division=0))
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

    test_pred = predict_dataset(model, test_ds, batch_size=batch_size, device=device)
    test_yhat = np.argmax(test_pred["probs"], axis=1)
    test_metrics = {
        "accuracy": round(float(accuracy_score(test_pred["labels"], test_yhat)), 4),
        "precision_macro": round(float(precision_score(test_pred["labels"], test_yhat, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(test_pred["labels"], test_yhat, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(test_pred["labels"], test_yhat, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(
            test_pred["labels"], test_yhat, labels=list(range(num_classes))
        ).tolist(),
    }
    return {
        "model": model,
        "best_val_f1": round(best_val_f1, 4),
        "test_metrics": test_metrics,
        "history": history,
    }


def run_severity_stage() -> dict[str, Any]:
    """Train on data/processed/train/ photos (balanced) and videos (3-class), evaluate on test/."""
    set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ("normal", "moderate", "extreme")

    print("[severity] Loading data/processed/{train,test}/{normal,moderate,extreme}/images_counting.npz...")
    tr_imgs, tr_dmaps, tr_cls = [], [], []
    te_imgs, te_dmaps, te_cnts = [], [], []
    for cid, cls in enumerate(classes):
        with np.load(PROC_DIR / "train" / cls / "images_counting.npz") as archive:
            tr_imgs.append(archive["imgs"].astype(np.float32) / 255.0)
            tr_dmaps.append(archive["dmaps"].astype(np.float32))
            tr_cls.append(np.full(len(archive["counts"]), cid, dtype=np.int64))
        with np.load(PROC_DIR / "test" / cls / "images_counting.npz") as archive:
            te_imgs.append(archive["imgs"].astype(np.float32) / 255.0)
            te_dmaps.append(archive["dmaps"].astype(np.float32))
            te_cnts.append(archive["counts"].astype(np.float32))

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
        mse_fn, l1_fn = nn.MSELoss(), nn.L1Loss()

        start_time = time.time()
        print(f"[severity] Training ScratchDensityRegressor on {len(x_tr)} balanced train photos (12 epochs)...")
        for _ in range(12):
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
        print(f"[severity] DensityRegressor trained in {time.time() - start_time:.1f}s")

    dens_test_metrics = evaluate_density_regressor(dens_model, te_loader, device)
    print(f"[severity] DensityRegressor test MAE={dens_test_metrics['MAE']}, RMSE={dens_test_metrics['RMSE']}")

    start_time = time.time()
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
    model_cfg = {**cfg["model"], "num_classes": 3}
    train_cfg = {**cfg["training"], "epochs": 12, "batch_size": 32}

    run = train_and_evaluate_single_run(tr_recs, va_recs, te_recs, model_cfg=model_cfg, train_cfg=train_cfg, seed=42)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(run["model"].state_dict(), CKPT_DIR / "severity_3class_hybrid.pt")

    norm_tr = FeatureNormalizer().fit(tr_recs)
    tr_eval_ds = CrowdClipDataset(tr_recs, norm_tr, augment=False, seed=42)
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
    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "training_metrics.json").write_text(
        json.dumps(
            {
                "train_clips": len(tr_recs),
                "val_clips": len(va_recs),
                "train_accuracy": train_acc,
                "best_val_macro_f1": run["best_val_f1"],
                "density_test_metrics": dens_test_metrics,
                "history": run["history"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[severity] 3-class Hybrid done in {time.time() - start_time:.1f}s -> "
        f"train Acc={train_acc}, test Acc={run['test_metrics']['accuracy']}, "
        f"Macro-F1={run['test_metrics']['macro_f1']}, CM={run['test_metrics']['confusion_matrix']}"
    )
    return summary


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    parser = argparse.ArgumentParser(description="3-Class Hybrid Spatio-Temporal Stampede Detection Trainer")
    parser.add_argument("--stage", type=str, default="severity", choices=["severity"])
    parser.parse_args()
    run_severity_stage()


if __name__ == "__main__":
    main()
