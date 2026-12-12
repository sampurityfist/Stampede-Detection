from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.density import ScratchDensityRegressor
from src.features import NUM_REGION_FEATURES
from src.flow import flow_to_mag_sincos
from data.preprocess import SEVERITY_CLASSES, extract_and_cache_severity_videos


def verify_no_split_leakage(train_records, val_records, test_records):
    # make sure no video appears in more than one split
    train_vids = set()
    for r in train_records:
        train_vids.add(r["video_id"])

    val_vids = set()
    for r in val_records:
        val_vids.add(r["video_id"])

    test_vids = set()
    for r in test_records:
        test_vids.add(r["video_id"])

    overlap_tr_val = train_vids & val_vids
    overlap_tr_te = train_vids & test_vids
    overlap_val_te = val_vids & test_vids

    if overlap_tr_val or overlap_tr_te or overlap_val_te:
        raise AssertionError(
            f"Data leakage detected across splits! "
            f"train&val={overlap_tr_val}, train&test={overlap_tr_te}, val&test={overlap_val_te}"
        )


class FeatureNormalizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, train_records):
        if not train_records:
            raise ValueError("Cannot fit FeatureNormalizer on empty training split")

        all_feats = []
        for r in train_records:
            all_feats.append(r["region_features"].reshape(-1, NUM_REGION_FEATURES))

        stacked = np.concatenate(all_feats, axis=0)
        self.mean = np.mean(stacked, axis=0, dtype=np.float64).astype(np.float32)
        self.std = (np.std(stacked, axis=0, dtype=np.float64) + 1e-5).astype(np.float32)
        return self

    def transform_array(self, feats):
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureNormalizer must be fit on training data before transform")
        return ((feats - self.mean) / self.std).astype(np.float32)


def _compute_weak_region_target(region_features, is_abnormal, grid_size, high_speed_value, low_speed_value):
    if not is_abnormal:
        return np.zeros((grid_size, grid_size), dtype=np.float32)

    region_speeds = region_features[-1, :, :, 0]
    median_speed = float(np.median(region_speeds))
    target = np.full((grid_size, grid_size), low_speed_value, dtype=np.float32)
    target[region_speeds >= median_speed] = high_speed_value
    return target


class CrowdClipDataset(Dataset):
    def __init__(self, records, normalizer, feature_mode="per_region_spatiotemporal", augment=False, seed=42):
        self.records = records
        self.normalizer = normalizer
        self.feature_mode = feature_mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.records)

    def _apply_augmentations(self, visual, reg_feats, reg_target):
        # horizontal flip (also flip flow direction and angle)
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

        # randomly swap two neighboring frames
        if self.rng.random() < 0.3 and len(visual) >= 4:
            swap_idx = int(self.rng.integers(1, len(visual) - 1))
            visual[[swap_idx, swap_idx - 1]] = visual[[swap_idx - 1, swap_idx]]
            reg_feats[[swap_idx, swap_idx - 1]] = reg_feats[[swap_idx - 1, swap_idx]]

        return visual, reg_feats, reg_target

    def __getitem__(self, idx):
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
    raw_dir,
    cache_path,
    density_model,
    img_size=84,
    frame_stride=2,
    clip_len=16,
    grid_size=7,
    device=None,
    train_clip_step=None,
):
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

    splits = {"train": [], "val": [], "test": []}
    for cls_name in SEVERITY_CLASSES:
        for vid_key, entry in sorted(sev_caches[cls_name].items()):
            flows_all = entry["flows"]
            dmaps_all = entry["density_maps"]
            reg_all = entry["reg_grid_7"]
            bgr_all = entry["bgr_frames"]
            n_frames = len(flows_all)
            if n_frames < clip_len:
                continue

            # pick start frames for slicing clips from the video
            max_start = n_frames - clip_len
            if max_start == 0:
                starts = [0]
            elif train_clip_step is not None and str(entry["split"]) == "train":
                starts = list(range(0, max_start + 1, train_clip_step))
                if max_start not in starts:
                    starts.append(max_start)
                starts.sort()
            else:
                n_clips = min(4, 1 + max_start // max(clip_len // 2, 1))
                starts_set = set()
                for s in np.linspace(0, max_start, n_clips):
                    starts_set.add(int(round(s)))
                starts = sorted(starts_set)

            label_3c = int(entry["severity_label"])
            is_abnormal = label_3c > 0
            if label_3c == 2:
                high_speed_value = 1.0
            else:
                high_speed_value = 0.65

            if is_abnormal:
                onset_frame = 0
            else:
                onset_frame = 999999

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
                    is_abnormal=is_abnormal,
                    grid_size=grid_size,
                    high_speed_value=high_speed_value,
                    low_speed_value=0.2,
                )

                splits[str(entry["split"])].append(
                    {
                        "video_id": vid_key,
                        "scene_id": cls_name,
                        "dataset_name": str(entry["source_dataset"]),
                        "fps": float(entry["fps"]),
                        "onset_frame": onset_frame,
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
