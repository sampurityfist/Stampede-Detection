"""Dataset splitting guard, training-only Z-score normalization, and PyTorch clip Dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.density import ScratchDensityRegressor
from src.features import NUM_REGION_FEATURES
from src.flow import flow_to_mag_sincos
from data.preprocess import SEVERITY_CLASSES, extract_and_cache_severity_videos


def verify_no_split_leakage(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> None:
    """Assert zero overlap in video_id across train, validation, and test splits."""
    train_vids = {r["video_id"] for r in train_records}
    val_vids = {r["video_id"] for r in val_records}
    test_vids = {r["video_id"] for r in test_records}

    overlap_tr_val = train_vids & val_vids
    overlap_tr_te = train_vids & test_vids
    overlap_val_te = val_vids & test_vids

    if overlap_tr_val or overlap_tr_te or overlap_val_te:
        raise AssertionError(
            f"Data leakage detected across splits! "
            f"train&val={overlap_tr_val}, train&test={overlap_tr_te}, val&test={overlap_val_te}"
        )


class FeatureNormalizer:
    """Z-score normalizer for the 12 per-region features, fit strictly on the training split."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, train_records: list[dict[str, Any]]) -> "FeatureNormalizer":
        if not train_records:
            raise ValueError("Cannot fit FeatureNormalizer on empty training split")
        stacked = np.concatenate([r["region_features"].reshape(-1, NUM_REGION_FEATURES) for r in train_records], axis=0)
        self.mean = np.mean(stacked, axis=0, dtype=np.float64).astype(np.float32)
        self.std = (np.std(stacked, axis=0, dtype=np.float64) + 1e-5).astype(np.float32)
        return self

    def transform_array(self, feats: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureNormalizer must be fit on training data before transform")
        return ((feats - self.mean) / self.std).astype(np.float32)


def _compute_weak_region_target(
    region_features: np.ndarray,
    is_abnormal: bool,
    grid_size: int,
    high_speed_value: float,
    low_speed_value: float,
) -> np.ndarray:
    """Create weak per-region heatmap targets highlighting regions at or above median final-frame speed."""
    if not is_abnormal:
        return np.zeros((grid_size, grid_size), dtype=np.float32)
    region_speeds = region_features[-1, :, :, 0]
    median_speed = float(np.median(region_speeds))
    return np.where(region_speeds >= median_speed, high_speed_value, low_speed_value).astype(np.float32)


class CrowdClipDataset(Dataset):
    """PyTorch Dataset wrapping extracted 16-frame crowd clips with training augmentations."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        normalizer: FeatureNormalizer,
        feature_mode: str = "per_region_spatiotemporal",
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.normalizer = normalizer
        self.feature_mode = feature_mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _apply_augmentations(
        self,
        visual: np.ndarray,
        reg_feats: np.ndarray,
        reg_target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply flow-consistent horizontal flip, magnitude jitter, and adjacent-frame swap."""
        if self.rng.random() < 0.5:
            visual = np.flip(visual, axis=-1).copy()
            if visual.shape[1] == 4:
                visual[:, 2, :, :] = -visual[:, 2, :, :]
            elif visual.shape[1] == 3:
                visual[:, 0, :, :] = -visual[:, 0, :, :]
            reg_feats = np.flip(reg_feats, axis=2).copy()
            theta = reg_feats[..., 1]
            reflected = np.arctan2(np.sin(theta), -np.cos(theta))
            reg_feats[..., 1] = np.where(reg_feats[..., 0] > 1e-6, reflected, 0.0)
            reg_target = np.flip(reg_target, axis=1).copy()

        if self.rng.random() < 0.5:
            scale = float(self.rng.uniform(0.9, 1.1))
            if visual.shape[1] == 4:
                visual[:, 0, :, :] = visual[:, 0, :, :] * scale
                visual[:, 3, :, :] = visual[:, 3, :, :] * scale
            else:
                visual = visual * scale

        if self.rng.random() < 0.3 and len(visual) >= 4:
            swap_idx = int(self.rng.integers(1, len(visual) - 1))
            visual[[swap_idx, swap_idx - 1]] = visual[[swap_idx - 1, swap_idx]]
            reg_feats[[swap_idx, swap_idx - 1]] = reg_feats[[swap_idx - 1, swap_idx]]

        return visual, reg_feats, reg_target

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        visual = rec["visual"].copy()
        reg_feats = rec["region_features"].copy()
        reg_target = rec["region_target"].copy()
        label = int(rec["label"])

        if self.augment:
            visual, reg_feats, reg_target = self._apply_augmentations(visual, reg_feats, reg_target)

        norm_feats = self.normalizer.transform_array(reg_feats)
        return {
            "visual": torch.from_numpy(visual).float(),
            "region_features": torch.from_numpy(norm_feats).float(),
            "region_target": torch.from_numpy(reg_target).float(),
            "label": torch.tensor(label, dtype=torch.long),
            "video_id": rec["video_id"],
            "end_frame_idx": rec["end_frame_idx"],
            "onset_frame": rec["onset_frame"],
            "fps": rec["fps"],
        }


def extract_and_cache_severity_folders(
    raw_dir: Path,
    cache_path: Path,
    density_model: ScratchDensityRegressor,
    img_size: int = 84,
    frame_stride: int = 2,
    clip_len: int = 16,
    grid_size: int = 7,
    device: torch.device | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Slice cached videos from data/processed/{train,test}/ into 3-class 16-frame clip records."""
    _ = cache_path
    proc_dir = raw_dir.parent / "processed"
    sev_caches = extract_and_cache_severity_videos(
        raw_dir=raw_dir,
        proc_dir=proc_dir,
        density_model=density_model,
        img_size=img_size,
        frame_stride=frame_stride,
        device=device,
    )

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for cls_name in SEVERITY_CLASSES:
        for vid_key, entry in sorted(sev_caches[cls_name].items()):
            flows_all = entry["flows"]
            dmaps_all = entry["density_maps"]
            reg_all = entry["reg_grid_7"]
            bgr_all = entry["bgr_frames"]
            n_frames = len(flows_all)
            if n_frames < clip_len:
                continue

            max_start = n_frames - clip_len
            if max_start == 0:
                starts = [0]
            else:
                n_clips = min(4, 1 + max_start // max(clip_len // 2, 1))
                starts = sorted(set(int(round(s)) for s in np.linspace(0, max_start, n_clips)))

            label_3c = int(entry["severity_label"])
            for start in starts:
                end = start + clip_len
                flows = flows_all[start:end]
                dmaps = dmaps_all[start:end]
                reg_f = reg_all[start:end]
                bgr_arr = bgr_all[start:end]
                enc_flow = flow_to_mag_sincos(flows)
                visual = np.concatenate([enc_flow, dmaps[..., None]], axis=-1).transpose(0, 3, 1, 2)

                reg_target = _compute_weak_region_target(
                    reg_f,
                    is_abnormal=(label_3c > 0),
                    grid_size=grid_size,
                    high_speed_value=1.0 if label_3c == 2 else 0.65,
                    low_speed_value=0.2,
                )

                splits[str(entry["split"])].append(
                    {
                        "video_id": vid_key,
                        "scene_id": cls_name,
                        "dataset_name": str(entry["source_dataset"]),
                        "fps": float(entry["fps"]),
                        "onset_frame": 0 if label_3c > 0 else 999999,
                        "end_frame_idx": end * frame_stride,
                        "label": label_3c,
                        "binary_label": int(entry["binary_label"]),
                        "visual": visual.astype(np.float32),
                        "region_features": reg_f.astype(np.float32),
                        "region_target": reg_target,
                        "end_bgr_frame": bgr_arr[-1],
                    }
                )
    return splits["train"], splits["val"], splits["test"]
