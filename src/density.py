"""From-scratch crowd density-map regressor trained on counting-only datasets.

Strictly randomly initialized (no pretrained weights). Generates Gaussian-smoothed
density maps from head point annotations (where spatial sum equals pedestrian count),
trains on the CUHK Mall counting dataset, reports MAE and RMSE/MSE, and infers
per-frame density maps on video datasets.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DENSITY_SCALE: float = 100.0


def points_to_density_map(
    height: int,
    width: int,
    points_xy: np.ndarray,
    out_h: int = 28,
    out_w: int = 28,
    sigma: float = 1.2,
) -> np.ndarray:
    """Rasterize (N, 2) head coordinates (x, y) into an (out_h, out_w) Gaussian density map.

    The integral (sum) of the returned density map equals len(points_xy) for points inside bounds.
    """
    density_map = np.zeros((out_h, out_w), dtype=np.float32)
    if points_xy is None or len(points_xy) == 0:
        return density_map

    scale_x = out_w / max(float(width), 1.0)
    scale_y = out_h / max(float(height), 1.0)

    points = np.asarray(points_xy, dtype=np.float32)
    col_indices = np.clip(np.round(points[:, 0] * scale_x).astype(int), 0, out_w - 1)
    row_indices = np.clip(np.round(points[:, 1] * scale_y).astype(int), 0, out_h - 1)
    np.add.at(density_map, (row_indices, col_indices), 1.0)

    kernel_size = int(2 * round(3 * sigma) + 1)
    smoothed = cv2.GaussianBlur(
        density_map,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    raw_sum = float(density_map.sum())
    smooth_sum = float(smoothed.sum())
    if smooth_sum > 1e-6:
        smoothed *= raw_sum / smooth_sum
    return smoothed.astype(np.float32)


class ScratchDensityRegressor(nn.Module):
    """Compact from-scratch dilated CNN for crowd density map estimation.

    Input: (B, 3, H, W) RGB normalized image.
    Output: (B, 1, H/4, W/4) non-negative density map in true pedestrian count scale.
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        channels = base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.MaxPool2d(2),  # H/2
            nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels * 2),
            nn.GELU(),
            nn.MaxPool2d(2),  # H/4
            nn.Conv2d(channels * 2, channels * 2, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, channels * 2),
            nn.GELU(),
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
        )
        self.head_conv = nn.Conv2d(channels, 1, kernel_size=1)
        # Softplus avoids dead-ReLU collapse at random initialization while keeping density >= 0.
        self.act = nn.Softplus(beta=5.0)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if self.head_conv.bias is not None:
            nn.init.constant_(self.head_conv.bias, 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        scaled_map = self.act(self.head_conv(features))
        return scaled_map / DENSITY_SCALE


def _parse_count_from_name(name: str) -> int:
    match = re.search(r"_(?:count_|n)(\d+)$", name.lower())
    return int(match.group(1)) if match else 0


def _load_existing_counting_caches(
    proc_dir: Path,
    severity_classes: list[str],
) -> dict[str, dict[str, np.ndarray]] | None:
    if not all((proc_dir / cls_name / "images_counting.npz").exists() for cls_name in severity_classes):
        return None
    caches: dict[str, dict[str, np.ndarray]] = {}
    for cls_name in severity_classes:
        with np.load(proc_dir / cls_name / "images_counting.npz") as archive:
            caches[cls_name] = {key: archive[key] for key in archive.files}
    return caches


def _load_legacy_mall_cache(legacy_mall_path: Path) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """Load exact 2D Gaussian density maps from legacy mall_counting_<size>.npz if present."""
    if not legacy_mall_path.exists():
        return {}
    mall_dmaps_by_id: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    with np.load(legacy_mall_path) as archive:
        imgs = archive["imgs"]
        dmaps = archive["dmaps"]
        counts = archive["counts"]
        for idx in range(len(counts)):
            mall_dmaps_by_id[idx + 1] = (imgs[idx], dmaps[idx], float(counts[idx]))
    return mall_dmaps_by_id


def _infer_image_metadata(image_path: Path, fallback_idx: int) -> tuple[float, str, str, int]:
    """Parse (head_count, split, source_dataset, frame_id) from a curated image filename."""
    stem = image_path.stem.lower()
    count = float(_parse_count_from_name(stem))
    split = "test" if "_test_" in stem else ("val" if "_val_" in stem else "train")
    if stem.startswith("cuhk_mall_"):
        source = "cuhk_mall"
    elif stem.startswith("shanghaitech_part_a_"):
        source = "shanghaitech_part_a"
    elif stem.startswith("shanghaitech_part_b_"):
        source = "shanghaitech_part_b"
    else:
        source = "ucf_qnrf"

    frame_match = re.search(r"_(?:train|val|test)_(\d+)_", stem)
    frame_id = int(frame_match.group(1)) if frame_match else (fallback_idx + 1)
    return count, split, source, frame_id


def _estimate_edge_weighted_density_map(
    bgr_image: np.ndarray,
    total_count: float,
    map_size: int,
) -> np.ndarray:
    """Fallback spatial density target weighted by image gradient magnitude when point annotations are absent."""
    gray_small = cv2.resize(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY), (map_size, map_size)).astype(np.float32)
    grad_x = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    weight = cv2.GaussianBlur(np.hypot(grad_x, grad_y) + 1.0, (5, 5), 1.2)
    weight_sum = float(weight.sum())
    if weight_sum > 1e-6:
        return (weight * (total_count / weight_sum)).astype(np.float32)
    return np.full((map_size, map_size), total_count / (map_size * map_size), dtype=np.float32)


def build_or_load_severity_counting_caches(
    raw_dir: Path,
    proc_dir: Path,
    img_size: int = 112,
    map_size: int = 28,
) -> dict[str, dict[str, np.ndarray]]:
    """Build or load data/processed/{normal,moderate,extreme}/images_counting.npz mirroring data/raw/."""
    severity_classes = ["normal", "moderate", "extreme"]
    existing = _load_existing_counting_caches(proc_dir, severity_classes)
    if existing is not None:
        return existing

    has_any_images = any(
        (raw_dir / cls_name / "images").exists() and any((raw_dir / cls_name / "images").glob("*.jpg"))
        for cls_name in severity_classes
    )
    if not has_any_images:
        raise FileNotFoundError(
            f"No counting caches in '{proc_dir}' and no .jpg images in '{raw_dir}/{{normal,moderate,extreme}}/images/'. "
            "See data/README.md to download data.zip."
        )

    legacy_mall_path = proc_dir / f"mall_counting_{img_size}.npz"
    mall_dmaps_by_id = _load_legacy_mall_cache(legacy_mall_path)

    caches: dict[str, dict[str, np.ndarray]] = {}
    for cls_name in severity_classes:
        img_dir = raw_dir / cls_name / "images"
        files = sorted(img_dir.glob("*.jpg")) if img_dir.exists() else []
        # Keep all CUHK Mall frames plus up to 120 ShanghaiTech/UCF-QNRF images per severity class.
        mall_files = [path for path in files if path.name.startswith("cuhk_mall_")]
        other_files = [path for path in files if not path.name.startswith("cuhk_mall_")][:120]
        selected_files = mall_files + other_files

        num_images = len(selected_files)
        imgs_u8 = np.zeros((num_images, 3, img_size, img_size), dtype=np.uint8)
        dmaps_f32 = np.zeros((num_images, 1, map_size, map_size), dtype=np.float32)
        counts_f32 = np.zeros(num_images, dtype=np.float32)
        splits_arr: list[str] = []
        sources_arr: list[str] = []

        for idx, image_path in enumerate(selected_files):
            count, split, source, frame_id = _infer_image_metadata(image_path, idx)
            if source == "cuhk_mall" and frame_id in mall_dmaps_by_id:
                cached_img, cached_dmap, exact_count = mall_dmaps_by_id[frame_id]
                imgs_u8[idx] = cached_img
                dmaps_f32[idx] = cached_dmap
                counts_f32[idx] = exact_count
            else:
                bgr_image = cv2.imread(str(image_path))
                if bgr_image is not None:
                    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(rgb_image, (img_size, img_size), interpolation=cv2.INTER_AREA)
                    imgs_u8[idx] = resized.transpose(2, 0, 1)
                    dmaps_f32[idx, 0] = _estimate_edge_weighted_density_map(bgr_image, count, map_size)
                counts_f32[idx] = count

            splits_arr.append(split)
            sources_arr.append(source)

        out_file = proc_dir / cls_name / "images_counting.npz"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        splits_np = np.array(splits_arr)
        sources_np = np.array(sources_arr)
        np.savez_compressed(
            out_file,
            imgs=imgs_u8,
            dmaps=dmaps_f32,
            counts=counts_f32,
            splits=splits_np,
            sources=sources_np,
        )
        print(
            f"[cache] Saved data/processed/{cls_name}/images_counting.npz: "
            f"{num_images} photos (mean count={float(np.mean(counts_f32)):.1f})",
            flush=True,
        )
        caches[cls_name] = {
            "imgs": imgs_u8,
            "dmaps": dmaps_f32,
            "counts": counts_f32,
            "splits": splits_np,
            "sources": sources_np,
        }

    if legacy_mall_path.exists():
        legacy_mall_path.unlink()
        print(f"[cache] Removed old flat file: {legacy_mall_path.name}", flush=True)

    return caches


def load_mall_tensors(
    root_dir: Path,
    img_size: int = 112,
    map_size: int = 28,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load CUHK Mall counting tensors from data/processed/{normal,moderate,extreme}/images_counting.npz."""
    raw_dir = root_dir if root_dir.name == "raw" else root_dir.parent
    proc_dir = raw_dir.parent / "processed"
    caches = build_or_load_severity_counting_caches(raw_dir, proc_dir, img_size=img_size, map_size=map_size)

    split_buckets: dict[str, dict[str, list[np.ndarray]]] = {
        split_name: {"imgs": [], "dmaps": [], "counts": []}
        for split_name in ("train", "val", "test")
    }

    for severity_class in ["normal", "moderate", "extreme"]:
        class_cache = caches[severity_class]
        mall_mask = class_cache["sources"] == "cuhk_mall"
        for split_name, bucket in split_buckets.items():
            split_mask = mall_mask & (class_cache["splits"] == split_name)
            if np.any(split_mask):
                bucket["imgs"].append(class_cache["imgs"][split_mask])
                bucket["dmaps"].append(class_cache["dmaps"][split_mask])
                bucket["counts"].append(class_cache["counts"][split_mask])

    if not any(bucket["imgs"] for bucket in split_buckets.values()):
        raise FileNotFoundError(
            f"No CUHK Mall samples found in '{proc_dir}/{{normal,moderate,extreme}}/images_counting.npz'."
        )

    imgs_all = np.concatenate(
        split_buckets["train"]["imgs"] + split_buckets["val"]["imgs"] + split_buckets["test"]["imgs"],
        axis=0,
    )
    dmaps_all = np.concatenate(
        split_buckets["train"]["dmaps"] + split_buckets["val"]["dmaps"] + split_buckets["test"]["dmaps"],
        axis=0,
    )
    counts_all = np.concatenate(
        split_buckets["train"]["counts"] + split_buckets["val"]["counts"] + split_buckets["test"]["counts"],
        axis=0,
    )
    return (
        torch.from_numpy(imgs_all).float() / 255.0,
        torch.from_numpy(dmaps_all).float(),
        torch.from_numpy(counts_all).float(),
    )


def evaluate_density_regressor(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate density regressor on a counting split, returning MAE, RMSE, and MSE."""
    model.eval()
    abs_errors: list[float] = []
    sq_errors: list[float] = []
    with torch.no_grad():
        for imgs, _, gt_counts in loader:
            imgs = imgs.to(device)
            pred_maps = model(imgs)
            pred_counts = pred_maps.sum(dim=(1, 2, 3)).cpu().numpy()
            gt_arr = gt_counts.numpy().astype(np.float64)
            diff = pred_counts - gt_arr
            abs_errors.extend(np.abs(diff).tolist())
            sq_errors.extend((diff * diff).tolist())

    mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    mse = float(np.mean(sq_errors)) if sq_errors else 0.0
    rmse = float(np.sqrt(mse))
    return {"MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(rmse, 4)}


def train_density_on_mall(
    mall_dir: Path,
    checkpoint_path: Path,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
    img_size: int = 112,
    map_size: int = 28,
) -> dict[str, Any]:
    """Train from-scratch density regressor on the CUHK Mall dataset (official split: 1-800 train/val, 801-2000 test)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    imgs_all, dmaps_all, counts_all = load_mall_tensors(mall_dir, img_size=img_size, map_size=map_size)

    # Official CUHK Mall benchmark split: frames 1..700 train, 701..800 val, 801..2000 test.
    train_ds = TensorDataset(imgs_all[:700], dmaps_all[:700], counts_all[:700])
    val_ds = TensorDataset(imgs_all[700:800], dmaps_all[700:800], counts_all[700:800])
    test_ds = TensorDataset(imgs_all[800:2000], dmaps_all[800:2000], counts_all[800:2000])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = ScratchDensityRegressor(base_channels=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    mse_loss_fn = nn.MSELoss()

    best_val_mae = float("inf")
    history: list[dict[str, float]] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, dmaps, gt_counts in train_loader:
            imgs = imgs.to(device)
            dmaps = dmaps.to(device)
            gt_counts = gt_counts.to(device)
            if np.random.rand() < 0.5:
                imgs = torch.flip(imgs, dims=[-1])
                dmaps = torch.flip(dmaps, dims=[-1])

            optimizer.zero_grad()
            preds = model(imgs)
            pixel_loss = mse_loss_fn(preds * DENSITY_SCALE, dmaps * DENSITY_SCALE)
            pred_counts = preds.sum(dim=(1, 2, 3))
            count_loss = torch.mean(torch.abs(pred_counts - gt_counts))
            loss = pixel_loss + 0.15 * count_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(imgs)

        scheduler.step()
        train_loss = running_loss / max(len(train_ds), 1)
        val_metrics = evaluate_density_regressor(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 6), **val_metrics})
        if val_metrics["MAE"] < best_val_mae:
            best_val_mae = val_metrics["MAE"]
            torch.save(model.state_dict(), checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    test_metrics = evaluate_density_regressor(model, test_loader, device)
    return {
        "dataset": "CUHK_Mall",
        "train_frames": len(train_ds),
        "val_frames": len(val_ds),
        "test_frames": len(test_ds),
        "best_val_MAE": round(best_val_mae, 4),
        "test_metrics": test_metrics,
        "history": history,
    }


@torch.no_grad()
def infer_video_density_maps(
    model: nn.Module,
    frames_bgr_or_rgb: np.ndarray,
    out_size: tuple[int, int] = (84, 84),
    batch_size: int = 32,
    device: torch.device | None = None,
) -> np.ndarray:
    """Apply trained from-scratch density regressor to a sequence of video frames.

    Resizes output density maps to out_size while preserving total predicted head count.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    num_frames = len(frames_bgr_or_rgb)
    out_h, out_w = out_size
    results = np.zeros((num_frames, out_h, out_w), dtype=np.float32)

    for start in range(0, num_frames, batch_size):
        batch_frames = frames_bgr_or_rgb[start : start + batch_size]
        tensors = []
        for frame in batch_frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB) if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
            tensors.append(resized.transpose(2, 0, 1))
        batch_tensor = torch.from_numpy(np.stack(tensors, axis=0)).float().to(device) / 255.0
        preds = model(batch_tensor).squeeze(1).cpu().numpy()
        for offset, dmap in enumerate(preds):
            count_before = float(dmap.sum())
            upsampled = cv2.resize(dmap, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            upsampled_sum = float(upsampled.sum())
            # Rescale after spatial interpolation so the integrated crowd count stays invariant.
            if upsampled_sum > 1e-6:
                upsampled *= count_before / upsampled_sum
            results[start + offset] = upsampled
    return results
