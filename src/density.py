"""From-scratch crowd density-map regressor trained on counting-only datasets.

Strictly randomly initialized (no pretrained weights). Generates Gaussian-smoothed
density maps from head point annotations (where spatial sum equals pedestrian count),
trains on the CUHK Mall counting dataset, reports MAE and RMSE/MSE, and infers
per-frame density maps on video datasets.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.io as sio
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
    dmap = np.zeros((out_h, out_w), dtype=np.float32)
    if points_xy is None or len(points_xy) == 0:
        return dmap

    scale_x = out_w / max(float(width), 1.0)
    scale_y = out_h / max(float(height), 1.0)

    pts = np.asarray(points_xy, dtype=np.float32)
    px = np.clip(np.round(pts[:, 0] * scale_x).astype(int), 0, out_w - 1)
    py = np.clip(np.round(pts[:, 1] * scale_y).astype(int), 0, out_h - 1)
    np.add.at(dmap, (py, px), 1.0)

    ksize = int(2 * round(3 * sigma) + 1)
    smoothed = cv2.GaussianBlur(dmap, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    raw_sum = float(dmap.sum())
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
        c = base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.MaxPool2d(2),  # H/2
            nn.Conv2d(c, c * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c * 2),
            nn.GELU(),
            nn.MaxPool2d(2),  # H/4
            nn.Conv2d(c * 2, c * 2, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, c * 2),
            nn.GELU(),
            nn.Conv2d(c * 2, c, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, c),
            nn.GELU(),
        )
        self.head_conv = nn.Conv2d(c, 1, kernel_size=1)
        # Softplus avoids dead-ReLU collapse at random initialization while keeping density >= 0
        self.act = nn.Softplus(beta=5.0)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if self.head_conv.bias is not None:
            nn.init.constant_(self.head_conv.bias, 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        scaled_map = self.act(self.head_conv(feat))
        return scaled_map / DENSITY_SCALE


def _parse_count_from_name(name: str) -> int:
    import re
    m = re.search(r"_(?:count_|n)(\d+)$", name.lower())
    return int(m.group(1)) if m else 0


def build_or_load_severity_counting_caches(
    raw_dir: Path,
    proc_dir: Path,
    img_size: int = 112,
    map_size: int = 28,
) -> dict[str, dict[str, np.ndarray]]:
    """Build or load data/processed/{normal,moderate,extreme}/images_counting.npz mirroring data/raw/."""
    classes = ["normal", "moderate", "extreme"]
    all_exist = all((proc_dir / c / "images_counting.npz").exists() for c in classes)
    if all_exist:
        out: dict[str, dict[str, np.ndarray]] = {}
        for c in classes:
            z = np.load(proc_dir / c / "images_counting.npz")
            out[c] = {k: z[k] for k in z.files}
        return out

    # Reuse exact 2D Gaussian density maps from legacy mall_counting_112.npz if present before removing it
    legacy_mall_path = proc_dir / f"mall_counting_{img_size}.npz"
    mall_dmaps_by_id: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    if legacy_mall_path.exists():
        with np.load(legacy_mall_path) as z_mall:
            m_imgs = z_mall["imgs"]
            m_dmaps = z_mall["dmaps"]
            m_counts = z_mall["counts"]
            for i in range(len(m_counts)):
                mall_dmaps_by_id[i + 1] = (m_imgs[i], m_dmaps[i], float(m_counts[i]))

    import re
    out = {}
    for c in classes:
        img_dir = raw_dir / c / "images"
        files = sorted(img_dir.glob("*.jpg")) if img_dir.exists() else []
        # Keep all CUHK Mall frames + deterministic sample of up to 120 high-res ShanghaiTech/UCF-QNRF images per class
        mall_files = [p for p in files if p.name.startswith("cuhk_mall_")]
        other_files = [p for p in files if not p.name.startswith("cuhk_mall_")][:120]
        selected = mall_files + other_files

        n = len(selected)
        imgs_u8 = np.zeros((n, 3, img_size, img_size), dtype=np.uint8)
        dmaps_f32 = np.zeros((n, 1, map_size, map_size), dtype=np.float32)
        counts_f32 = np.zeros(n, dtype=np.float32)
        splits_arr: list[str] = []
        sources_arr: list[str] = []

        for idx, p in enumerate(selected):
            stem = p.stem.lower()
            cnt = float(_parse_count_from_name(stem))
            split = "test" if "_test_" in stem else ("val" if "_val_" in stem else "train")
            source = "cuhk_mall" if stem.startswith("cuhk_mall_") else (
                "shanghaitech_part_a" if stem.startswith("shanghaitech_part_a_") else (
                    "shanghaitech_part_b" if stem.startswith("shanghaitech_part_b_") else "ucf_qnrf"
                )
            )
            m_id = re.search(r"_(?:train|val|test)_(\d+)_", stem)
            frame_id = int(m_id.group(1)) if m_id else (idx + 1)

            if source == "cuhk_mall" and frame_id in mall_dmaps_by_id:
                im_arr, dm_arr, exact_c = mall_dmaps_by_id[frame_id]
                imgs_u8[idx] = im_arr
                dmaps_f32[idx] = dm_arr
                counts_f32[idx] = exact_c
            else:
                bgr = cv2.imread(str(p))
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
                    imgs_u8[idx] = resized.transpose(2, 0, 1)
                    gray_small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (map_size, map_size)).astype(np.float32)
                    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
                    weight = cv2.GaussianBlur(np.hypot(gx, gy) + 1.0, (5, 5), 1.2)
                    w_sum = float(weight.sum())
                    dmaps_f32[idx, 0] = (weight * (cnt / w_sum)) if w_sum > 1e-6 else np.full((map_size, map_size), cnt / (map_size * map_size), dtype=np.float32)
                counts_f32[idx] = cnt

            splits_arr.append(split)
            sources_arr.append(source)

        out_file = proc_dir / c / "images_counting.npz"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_file,
            imgs=imgs_u8,
            dmaps=dmaps_f32,
            counts=counts_f32,
            splits=np.array(splits_arr),
            sources=np.array(sources_arr),
        )
        print(f"[cache] Saved data/processed/{c}/images_counting.npz: {n} photos (mean count={float(np.mean(counts_f32)):.1f})", flush=True)
        out[c] = {
            "imgs": imgs_u8,
            "dmaps": dmaps_f32,
            "counts": counts_f32,
            "splits": np.array(splits_arr),
            "sources": np.array(sources_arr),
        }

    if legacy_mall_path.exists():
        legacy_mall_path.unlink()
        print(f"[cache] Removed old flat file: {legacy_mall_path.name}", flush=True)

    return out


def load_mall_tensors(
    root_dir: Path,
    img_size: int = 112,
    map_size: int = 28,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load CUHK Mall counting tensors from data/processed/{normal,moderate,extreme}/images_counting.npz."""
    raw_dir = root_dir if root_dir.name == "raw" else root_dir.parent
    proc_dir = raw_dir.parent / "processed"
    caches = build_or_load_severity_counting_caches(raw_dir, proc_dir, img_size=img_size, map_size=map_size)

    tr_imgs, tr_dmaps, tr_counts = [], [], []
    va_imgs, va_dmaps, va_counts = [], [], []
    te_imgs, te_dmaps, te_counts = [], [], []

    for c in ["normal", "moderate", "extreme"]:
        d = caches[c]
        mask_mall = d["sources"] == "cuhk_mall"
        for split_name, (i_l, d_l, c_l) in [
            ("train", (tr_imgs, tr_dmaps, tr_counts)),
            ("val", (va_imgs, va_dmaps, va_counts)),
            ("test", (te_imgs, te_dmaps, te_counts)),
        ]:
            m = mask_mall & (d["splits"] == split_name)
            if np.any(m):
                i_l.append(d["imgs"][m])
                d_l.append(d["dmaps"][m])
                c_l.append(d["counts"][m])

    imgs_all = np.concatenate(tr_imgs + va_imgs + te_imgs, axis=0)
    dmaps_all = np.concatenate(tr_dmaps + va_dmaps + te_dmaps, axis=0)
    counts_all = np.concatenate(tr_counts + va_counts + te_counts, axis=0)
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

    # Official CUHK Mall benchmark split: frames 1..700 train, 701..800 val, 801..2000 test
    train_ds = TensorDataset(imgs_all[:700], dmaps_all[:700], counts_all[:700])
    val_ds = TensorDataset(imgs_all[700:800], dmaps_all[700:800], counts_all[700:800])
    test_ds = TensorDataset(imgs_all[800:2000], dmaps_all[800:2000], counts_all[800:2000])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = ScratchDensityRegressor(base_channels=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    mse_crit = nn.MSELoss()

    best_val_mae = float("inf")
    history: list[dict[str, float]] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, dmaps, gt_c in train_loader:
            imgs = imgs.to(device)
            dmaps = dmaps.to(device)
            gt_c = gt_c.to(device)
            # Random horizontal flip augmentation
            if np.random.rand() < 0.5:
                imgs = torch.flip(imgs, dims=[-1])
                dmaps = torch.flip(dmaps, dims=[-1])

            optimizer.zero_grad()
            preds = model(imgs)
            # Compute scaled pixel MSE + relative count L1 loss
            pixel_loss = mse_crit(preds * DENSITY_SCALE, dmaps * DENSITY_SCALE)
            pred_c = preds.sum(dim=(1, 2, 3))
            count_loss = torch.mean(torch.abs(pred_c - gt_c))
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
    n_frames = len(frames_bgr_or_rgb)
    out_h, out_w = out_size
    results = np.zeros((n_frames, out_h, out_w), dtype=np.float32)

    for start in range(0, n_frames, batch_size):
        batch_np = frames_bgr_or_rgb[start : start + batch_size]
        tensors = []
        for frame in batch_np:
            if frame.ndim == 2:
                rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
            tensors.append(resized.transpose(2, 0, 1))
        batch_t = torch.from_numpy(np.stack(tensors, axis=0)).float().to(device) / 255.0
        preds = model(batch_t).squeeze(1).cpu().numpy()
        for i, dmap in enumerate(preds):
            count_before = float(dmap.sum())
            up = cv2.resize(dmap, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            up_sum = float(up.sum())
            if up_sum > 1e-6:
                up *= count_before / up_sum
            results[start + i] = up
    return results
