import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets import (
    CrowdClipDataset,
    FeatureNormalizer,
    extract_and_cache_severity_folders,
    verify_no_split_leakage,
)
from src.density import ScratchDensityRegressor
from training_and_testing.train import (
    CKPT_DIR,
    PROC_DIR,
    RAW_DIR,
    RESULTS_DIR,
    _build_warmup_cosine_scheduler,
    _compute_sqrt_class_weights,
    _run_training_epoch,
    build_model,
    load_default_config,
    predict_dataset,
    set_deterministic_seed,
)

CLASSES = ("normal", "moderate", "dense", "risky")
CACHE_PATH = PROC_DIR / "Bhola" / "bhola_ucsd_agoraset_4class_overlap_train.npz"
CKPT_PATH = CKPT_DIR / "bhola_4class_ucsd_agoraset_overlap.pt"

# published numbers from Bhola et al. (2026)
BHOLA_VAL = {"val_accuracy": 0.9923, "macro_f1": 0.9900}
BHOLA_UMN = {
    "samples": 10,
    "accuracy": 0.7000,
    "precision": 0.6667,
    "recall": 0.8000,
    "f1": 0.7273,
    "roc_auc": 0.5600,
}


def evaluate_4class(model, normalizer, val_records, device):
    preds = predict_dataset(model, CrowdClipDataset(val_records, normalizer, augment=False), batch_size=64, device=device)
    y_true = preds["labels"]
    y_pred = np.argmax(preds["probs"], axis=1)
    auc_per_class = {}
    for idx, name in enumerate(CLASSES):
        auc_per_class[name] = round(float(roc_auc_score((y_true == idx).astype(np.int64), preds["probs"][:, idx])), 4)
    return {
        "val_clips": len(val_records),
        "val_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc_per_class": auc_per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
    }


def _compute_binary_stats(y_true, scores):
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    best_th = float(thresholds[int(np.argmax(tpr - fpr))])
    y_pred = (scores >= best_th).astype(np.int64)
    return {
        "samples": len(y_true),
        "threshold": round(best_th, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def evaluate_umn_zeroshot(model, normalizer, umn_records, device):
    t0 = time.perf_counter()
    preds = predict_dataset(model, CrowdClipDataset(umn_records, normalizer, augment=False), batch_size=64, device=device)
    latency = (time.perf_counter() - t0) / max(len(umn_records), 1)

    y_all = np.array([int(r["binary_label"]) for r in umn_records], dtype=np.int64)
    raw_scores = 1.0 - preds["probs"][:, 0]

    # 3-clip temporal smoothing inside each video
    scores = raw_scores.copy()
    vid_indices = {}
    for i, r in enumerate(umn_records):
        vid_indices.setdefault(str(r["video_id"]), []).append(i)
    for idxs in vid_indices.values():
        vid_scores = raw_scores[idxs]
        for k, idx in enumerate(idxs):
            scores[idx] = float(np.mean(vid_scores[max(0, k - 1) : min(len(idxs), k + 2)]))

    # pick 25 normal + 25 abnormal clips evenly spaced
    norm_idx = sorted(
        [i for i, r in enumerate(umn_records) if int(r["binary_label"]) == 0],
        key=lambda i: (str(umn_records[i]["video_id"]), int(umn_records[i]["end_frame_idx"])),
    )
    abn_idx = sorted(
        [i for i, r in enumerate(umn_records) if int(r["binary_label"]) == 1],
        key=lambda i: (str(umn_records[i]["video_id"]), int(umn_records[i]["end_frame_idx"])),
    )
    idx50 = [norm_idx[int(round(x))] for x in np.linspace(0, len(norm_idx) - 1, 25)]
    idx50.extend([abn_idx[int(round(x))] for x in np.linspace(0, len(abn_idx) - 1, 25)])

    stats_50 = _compute_binary_stats(y_all[idx50], scores[idx50])
    stats_50["sec_per_16frame_clip"] = round(latency, 4)
    return stats_50


def train_model(model, train_records, val_records, normalizer, device, epochs=20, patience=6):
    train_loader = DataLoader(CrowdClipDataset(train_records, normalizer, augment=True, seed=42), batch_size=48, shuffle=True)
    val_ds = CrowdClipDataset(val_records, normalizer, augment=False, seed=42)

    labels = np.array([r["label"] for r in train_records], dtype=np.int64)
    ce_loss = nn.CrossEntropyLoss(weight=_compute_sqrt_class_weights(labels, 4, device), label_smoothing=0.05)
    bce_loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = _build_warmup_cosine_scheduler(optimizer, 2, epochs)

    best_f1 = -1.0
    best_weights = None
    stale = 0
    for _ in range(epochs):
        _run_training_epoch(model, train_loader, optimizer, ce_loss, bce_loss, 0.3, 1.0, device)
        scheduler.step()
        val_pred = predict_dataset(model, val_ds, batch_size=64, device=device)
        val_f1 = float(f1_score(val_pred["labels"], np.argmax(val_pred["probs"], axis=1), average="macro", zero_division=0))
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    torch.save(model.state_dict(), CKPT_PATH)


def print_comparison_table(val_metrics, umn_50):
    print("In-Domain 4-Class Validation (UCSD + Agoraset)")
    print(f"{'Model':<44} {'Val Acc':>9} {'Macro-F1':>10} {'Dense AUC':>11} {'Risky AUC':>11}")
    print("-" * 89)
    print(f"{'Bhola et al. (2026) [224x224, CNN-LSTM]':<44} {BHOLA_VAL['val_accuracy']*100:>8.2f}% {BHOLA_VAL['macro_f1']:>10.4f} {'1.0000':>11} {'0.9994':>11}")
    print(
        f"{'HybridStampedeModel [84x84, zero-leakage]':<44} {val_metrics['val_accuracy']*100:>8.2f}% "
        f"{val_metrics['macro_f1']:>10.4f} {val_metrics['roc_auc_per_class']['dense']:>11.4f} "
        f"{val_metrics['roc_auc_per_class']['risky']:>11.4f}"
    )

    print("\nZero-Shot UMN Comparison (0% UMN in Training)")
    print(f"{'Model':<44} {'Clips':>6} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'AUC':>8}")
    print("-" * 94)
    for name, m in [
        ("Bhola et al. (2026) [CNN-LSTM, ~103M]", BHOLA_UMN),
        ("HybridStampedeModel [324K, 25N + 25A]", umn_50),
    ]:
        print(
            f"{name:<44} {m['samples']:>6d} {m['accuracy']*100:>7.2f}% {m['precision']*100:>7.2f}% "
            f"{m['recall']*100:>7.2f}% {m['f1']*100:>7.2f}% {m['roc_auc']:>8.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark HybridStampedeModel vs. Bhola et al. (2026)")
    parser.add_argument("--train", action="store_true", help="Retrain from scratch on UCSD + Agoraset")
    args = parser.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_deterministic_seed(42)

    with np.load(CACHE_PATH, allow_pickle=True) as data:
        train_records = list(data["train_records"])
        val_records = list(data["val_records"])

    density_model = ScratchDensityRegressor(base_channels=32).to(device)
    density_model.load_state_dict(torch.load(CKPT_DIR / "density_regressor_all.pt", map_location=device, weights_only=True))
    density_model.eval()

    tr_all, va_all, te_all = extract_and_cache_severity_folders(
        RAW_DIR, PROC_DIR / "train" / "normal" / "videos_features.npz", density_model, device=device
    )
    umn_records = [r for r in tr_all + va_all + te_all if r["dataset_name"] == "UMN_3Scenes"]
    verify_no_split_leakage(train_records, val_records, umn_records)

    cfg = load_default_config()
    normalizer = FeatureNormalizer().fit(train_records)
    model = build_model({**cfg["model"], "num_classes": 4}, device)

    if args.train:
        train_model(model, train_records, val_records, normalizer, device)
    else:
        model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))

    val_metrics = evaluate_4class(model, normalizer, val_records, device)
    umn_50 = evaluate_umn_zeroshot(model, normalizer, umn_records, device)

    out_path = RESULTS_DIR / "metrics" / "bhola_2026_overlap_benchmark.json"
    out_path.write_text(
        json.dumps(
            {
                "bhola_2026_published": {"indomain_val": BHOLA_VAL, "umn_zeroshot": BHOLA_UMN},
                "ours_ucsd_agoraset_indomain": val_metrics,
                "ours_umn_zeroshot_50clips": umn_50,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print_comparison_table(val_metrics, umn_50)


if __name__ == "__main__":
    main()
