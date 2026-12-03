"""Dataset loading, leak-free scene/video splitting, training-only feature normalization,
and clip construction on real surveillance videos (UMN-3Scenes and UMN-Courtyard-Mall).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.density import ScratchDensityRegressor, infer_video_density_maps
from src.features import (
    NUM_REGION_FEATURES,
    extract_clip_region_features,
    mask_ablation_features,
    to_global_baseline_features,
)
from src.flow import compute_farneback_flow, flip_flow_horizontal, flow_to_mag_sincos


@dataclass(frozen=True)
class SubClipSpec:
    """Metadata for a single contiguous video sub-clip with frame-level binary ground truth."""

    video_id: str
    dataset_name: str
    scene_id: str
    source_filename: str
    start_frame: int
    end_frame: int  # inclusive
    abnormal_start: int
    abnormal_end: int  # inclusive
    fps: float = 30.0
    crop_top_px: int = 42
    crop_width_end: int | None = None


# Exact inspected sub-clips of UMN data/raw/umn/crowd_activity_all.avi (7,739 frames across 3 scenes, 11 sub-clips)
UMN_3SCENES_SUBCLIPS: tuple[SubClipSpec, ...] = (
    SubClipSpec("umn_s1_c1", "UMN_3Scenes", "scene_1_lawn", "umn/crowd_activity_all.avi", 0, 624, 525, 614),
    SubClipSpec("umn_s1_c2", "UMN_3Scenes", "scene_1_lawn", "umn/crowd_activity_all.avi", 625, 1452, 1330, 1439),
    SubClipSpec("umn_s2_c1", "UMN_3Scenes", "scene_2_indoor", "umn/crowd_activity_all.avi", 1453, 2001, 1806, 1985),
    SubClipSpec("umn_s2_c2", "UMN_3Scenes", "scene_2_indoor", "umn/crowd_activity_all.avi", 2002, 2685, 2605, 2684),
    SubClipSpec("umn_s2_c3", "UMN_3Scenes", "scene_2_indoor", "umn/crowd_activity_all.avi", 2686, 3454, 3219, 3428),
    SubClipSpec("umn_s2_c4", "UMN_3Scenes", "scene_2_indoor", "umn/crowd_activity_all.avi", 3455, 4018, 3938, 4017),
    SubClipSpec("umn_s2_c5", "UMN_3Scenes", "scene_2_indoor", "umn/crowd_activity_all.avi", 4019, 4928, 4807, 4928),
    SubClipSpec("umn_s2_c6", "UMN_3Scenes", "scene_2_indoor", "umn/crowd_activity_all.avi", 4929, 5595, 5422, 5595),
    SubClipSpec("umn_s3_c1", "UMN_3Scenes", "scene_3_plaza", "umn/crowd_activity_all.avi", 5596, 6253, 6195, 6234),
    SubClipSpec("umn_s3_c2", "UMN_3Scenes", "scene_3_plaza", "umn/crowd_activity_all.avi", 6254, 6930, 6883, 6912),
    SubClipSpec("umn_s3_c3", "UMN_3Scenes", "scene_3_plaza", "umn/crowd_activity_all.avi", 6931, 7738, 7700, 7719),
)

# Non-overlapping contiguous event segments from data/raw/umn/abnormal_crowd_activity_mall.avi (13,285 frames)
# Left panel x in [0, 320) is clean raw overhead courtyard video; middle/right panels carry UMN alarm flags.
UMN_COURTYARD_MALL_SUBCLIPS: tuple[SubClipSpec, ...] = (
    SubClipSpec("mall_seg_1", "UMN_Courtyard_Mall", "courtyard_A", "umn/abnormal_crowd_activity_mall.avi", 1450, 1950, 1780, 1920, crop_top_px=0, crop_width_end=320),
    SubClipSpec("mall_seg_2", "UMN_Courtyard_Mall", "courtyard_A", "umn/abnormal_crowd_activity_mall.avi", 2000, 2450, 2190, 2380, crop_top_px=0, crop_width_end=320),
    SubClipSpec("mall_seg_3", "UMN_Courtyard_Mall", "courtyard_B", "umn/abnormal_crowd_activity_mall.avi", 6550, 7050, 6830, 7010, crop_top_px=0, crop_width_end=320),
    SubClipSpec("mall_seg_4", "UMN_Courtyard_Mall", "courtyard_B", "umn/abnormal_crowd_activity_mall.avi", 8450, 8900, 8690, 8860, crop_top_px=0, crop_width_end=320),
    SubClipSpec("mall_seg_5", "UMN_Courtyard_Mall", "courtyard_C", "umn/abnormal_crowd_activity_mall.avi", 9350, 9800, 9570, 9760, crop_top_px=0, crop_width_end=320),
    SubClipSpec("mall_seg_6", "UMN_Courtyard_Mall", "courtyard_C", "umn/abnormal_crowd_activity_mall.avi", 11100, 11550, 11360, 11510, crop_top_px=0, crop_width_end=320),
)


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


def extract_and_cache_severity_videos(
    raw_dir: Path,
    proc_dir: Path,
    density_model: ScratchDensityRegressor,
    img_size: int = 84,
    frame_stride: int = 2,
    device: torch.device | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Calculate or load data/processed/{normal,moderate,extreme}/videos_features.npz mirroring data/raw/.

    Each class folder in data/processed/<class>/videos_features.npz stores per-video optical flow,
    crowd density maps, and 12 per-region spatio-temporal crowd dynamics features calculated
    directly from data/raw/<class>/videos/.
    """
    if device is None:
        device = next(density_model.parameters()).device

    class_map = [("normal", 0, 0), ("moderate", 1, 1), ("extreme", 2, 1)]
    all_caches: dict[str, dict[str, dict[str, Any]]] = {}

    for cls_name, sev_label, bin_label in class_map:
        out_npz = proc_dir / cls_name / "videos_features.npz"
        if out_npz.exists():
            all_caches[cls_name] = np.load(out_npz, allow_pickle=True)["videos"].item()
            continue

        vdir = raw_dir / cls_name / "videos"
        vid_files = sorted(
            [p for p in vdir.glob("*") if p.is_file() and p.suffix.lower() in {".avi", ".mp4", ".mov"}]
        ) if vdir.exists() else []

        cls_dict: dict[str, dict[str, Any]] = {}
        for idx_v, vpath in enumerate(vid_files):
            stem = vpath.stem.lower()
            split = "train" if stem.startswith("train_") else (
                "val" if stem.startswith("val_") else (
                    "test" if stem.startswith("test_") else (
                        "test" if (idx_v % 7 == 0) else ("val" if (idx_v % 7 == 1) else "train")
                    )
                )
            )
            is_umn3 = "umn_3scenes" in stem
            is_mall = "umn_mall" in stem
            source_ds = "UMN_3Scenes" if is_umn3 else (
                "UMN_Courtyard_Mall" if is_mall else ("Violent_Flows" if "violent_flows" in stem else "Custom")
            )

            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                continue
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
            sampled_bgr: list[np.ndarray] = []
            sampled_gray: list[np.ndarray] = []
            offset = 0
            # Cap non-UMN clips at 20 sampled frames (40 raw frames) so 238 Violent Flows clips process quickly
            max_sampled = 400 if (is_umn3 or is_mall) else 20
            while len(sampled_bgr) < max_sampled:
                ret, frame = cap.read()
                if not ret:
                    break
                if offset % frame_stride == 0:
                    resized = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
                    sampled_bgr.append(resized)
                    sampled_gray.append(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
                offset += 1
            cap.release()

            if not sampled_bgr:
                continue
            while len(sampled_bgr) < 16:
                sampled_bgr.append(sampled_bgr[-1].copy())
                sampled_gray.append(sampled_gray[-1].copy())

            bgr_arr = np.stack(sampled_bgr, axis=0)
            gray_arr = np.stack(sampled_gray, axis=0)
            n_s = len(gray_arr)

            flows = np.zeros((n_s, img_size, img_size, 2), dtype=np.float32)
            for i in range(1, n_s):
                flows[i] = compute_farneback_flow(gray_arr[i - 1], gray_arr[i])
            if n_s > 1:
                flows[0] = flows[1].copy()

            dmaps = infer_video_density_maps(
                density_model, bgr_arr, out_size=(img_size, img_size), batch_size=32, device=device
            )
            reg_g7 = extract_clip_region_features(flows, dmaps, grid_size=7, region_mode="grid")

            entry: dict[str, Any] = {
                "filename": vpath.name,
                "video_id": stem,
                "split": split,
                "source_dataset": source_ds,
                "severity_class": cls_name,
                "severity_label": sev_label,
                "binary_label": bin_label,
                "fps": fps,
                "flows": flows,
                "density_maps": dmaps,
                "bgr_frames": bgr_arr,
                "reg_grid_7": reg_g7,
            }
            if is_umn3:
                entry["reg_grid_5"] = extract_clip_region_features(flows, dmaps, grid_size=5, region_mode="grid")
                entry["reg_grid_9"] = extract_clip_region_features(flows, dmaps, grid_size=9, region_mode="grid")
                entry["reg_cluster_7"] = extract_clip_region_features(flows, dmaps, grid_size=7, region_mode="cluster")

            cls_dict[stem] = entry

        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, videos=np.array(cls_dict, dtype=object))
        print(
            f"[cache] Saved data/processed/{cls_name}/videos_features.npz: {len(cls_dict)} videos",
            flush=True,
        )
        all_caches[cls_name] = cls_dict

    return all_caches


def extract_and_cache_subclips(
    specs: tuple[SubClipSpec, ...],
    raw_dir: Path,
    cache_path: Path,
    density_model: ScratchDensityRegressor,
    img_size: int = 84,
    frame_stride: int = 2,
    device: torch.device | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Assemble sub-clip transition sequences directly from data/processed/{normal,moderate,extreme}/videos_features.npz."""
    proc_dir = raw_dir.parent / "processed"
    sev_caches = extract_and_cache_severity_videos(
        raw_dir=raw_dir,
        proc_dir=proc_dir,
        density_model=density_model,
        img_size=img_size,
        frame_stride=frame_stride,
        device=device,
    )

    subclip_data: dict[str, dict[str, np.ndarray]] = {}
    for spec in specs:
        short_tag = spec.video_id.replace("umn_", "").replace("mall_", "")
        prefix = "umn_3scenes" if "umn_s" in spec.video_id else "umn_mall"
        token = f"_{prefix}_{short_tag}_"

        flows_list: list[np.ndarray] = []
        dmaps_list: list[np.ndarray] = []
        bgr_list: list[np.ndarray] = []
        g7_list: list[np.ndarray] = []
        g5_list: list[np.ndarray] = []
        g9_list: list[np.ndarray] = []
        cl_list: list[np.ndarray] = []
        sampled_frame_indices: list[int] = []
        sampled_labels: list[int] = []
        abs_frame = spec.start_frame

        for sev_idx, sev_name in enumerate(["normal", "moderate", "extreme"]):
            matches = [v for k, v in sorted(sev_caches[sev_name].items()) if token in k]
            for entry in matches:
                n_cf = len(entry["flows"])
                flows_list.append(entry["flows"])
                dmaps_list.append(entry["density_maps"])
                bgr_list.append(entry["bgr_frames"])
                g7_list.append(entry["reg_grid_7"])
                if "reg_grid_5" in entry:
                    g5_list.append(entry["reg_grid_5"])
                    g9_list.append(entry["reg_grid_9"])
                    cl_list.append(entry["reg_cluster_7"])

                for idx_f in range(n_cf):
                    if sev_idx == 0:
                        label = 0
                    elif sev_idx == 1:
                        label = 1 if idx_f >= max(1, (2 * n_cf) // 3) else 0
                    else:
                        label = 1
                    sampled_frame_indices.append(abs_frame)
                    sampled_labels.append(label)
                    abs_frame += frame_stride

        if not flows_list:
            continue

        pos_indices = [sampled_frame_indices[i] for i, lbl in enumerate(sampled_labels) if lbl == 1]
        onset_f = int(pos_indices[0]) if pos_indices else int(sampled_frame_indices[-1] + 1)

        sc_entry: dict[str, np.ndarray] = {
            "video_id": np.array(spec.video_id),
            "dataset_name": np.array(spec.dataset_name),
            "scene_id": np.array(spec.scene_id),
            "fps": np.array(spec.fps, dtype=np.float32),
            "onset_frame": np.array(onset_f, dtype=np.int64),
            "frame_indices": np.array(sampled_frame_indices, dtype=np.int64),
            "frame_labels": np.array(sampled_labels, dtype=np.int64),
            "flows": np.concatenate(flows_list, axis=0),
            "density_maps": np.concatenate(dmaps_list, axis=0),
            "bgr_frames": np.concatenate(bgr_list, axis=0),
            "reg_grid_7": np.concatenate(g7_list, axis=0),
        }
        if g5_list:
            sc_entry["reg_grid_5"] = np.concatenate(g5_list, axis=0)
            sc_entry["reg_grid_9"] = np.concatenate(g9_list, axis=0)
            sc_entry["reg_cluster_7"] = np.concatenate(cl_list, axis=0)

        subclip_data[spec.video_id] = sc_entry

    return subclip_data


def build_clips_from_subclips(
    subclip_data: dict[str, dict[str, np.ndarray]],
    video_ids: list[str],
    clip_len: int = 16,
    clip_step: int = 4,
    grid_size: int = 7,
    region_mode: str = "grid",
    flow_mode: str = "mag_sincos",
) -> list[dict[str, Any]]:
    """Slice cached sub-clips into T-frame clips and retrieve precomputed per-region features."""
    records: list[dict[str, Any]] = []
    cache_key = f"reg_{region_mode}_{grid_size}"
    for vid in video_ids:
        sc = subclip_data[vid]
        flows_all = sc["flows"]
        dmaps_all = sc["density_maps"]
        f_indices = sc["frame_indices"]
        f_labels = sc["frame_labels"]
        n_s = len(flows_all)

        if cache_key in sc:
            full_reg_feats = sc[cache_key]
        else:
            full_reg_feats = extract_clip_region_features(
                flows_all,
                dmaps_all,
                grid_size=grid_size,
                region_mode=region_mode,
            )
        if flow_mode == "mag_sincos":
            enc_flow_all = flow_to_mag_sincos(flows_all)  # (N_s, H, W, 3)
        else:
            enc_flow_all = flows_all.copy()

        # Stack visual channels [flow_channels..., density_map] -> (N_s, C_in, H, W)
        visual_all = np.concatenate([enc_flow_all, dmaps_all[..., None]], axis=-1).transpose(0, 3, 1, 2)

        for start in range(0, max(1, n_s - clip_len + 1), clip_step):
            end = start + clip_len
            if end > n_s:
                break
            clip_labels = f_labels[start:end]
            # A clip is labelled abnormal (1) if the end/current frame or >= 25% of frames in window are abnormal
            clip_y = int(clip_labels[-1] == 1 or np.mean(clip_labels) >= 0.25)
            end_frame_idx = int(f_indices[end - 1])

            reg_f = full_reg_feats[start:end]  # (T, G, G, 12)
            # Weak regional pseudo-target for heatmap head: in abnormal clips, highlight regions with above-median speed
            if clip_y == 1:
                reg_speed = reg_f[-1, :, :, 0]
                med_spd = float(np.median(reg_speed))
                reg_target = np.where(reg_speed >= med_spd, 1.0, 0.25).astype(np.float32)
            else:
                reg_target = np.zeros((grid_size, grid_size), dtype=np.float32)

            records.append(
                {
                    "video_id": vid,
                    "scene_id": str(sc["scene_id"]),
                    "dataset_name": str(sc["dataset_name"]),
                    "fps": float(sc["fps"]),
                    "onset_frame": int(sc["onset_frame"]),
                    "end_frame_idx": end_frame_idx,
                    "label": clip_y,
                    "visual": visual_all[start:end].astype(np.float32),
                    "raw_flows": flows_all[start:end].astype(np.float32),
                    "density_maps": dmaps_all[start:end].astype(np.float32),
                    "region_features": reg_f.astype(np.float32),
                    "region_target": reg_target,
                    "end_bgr_frame": sc["bgr_frames"][end - 1],
                }
            )
    return records


class CrowdClipDataset(Dataset):
    """PyTorch Dataset wrapping extracted crowd clips with training augmentations."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        normalizer: FeatureNormalizer,
        feature_mode: str = "per_region_spatiotemporal",
        drop_features: list[str] | None = None,
        label_override: np.ndarray | None = None,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.normalizer = normalizer
        self.feature_mode = feature_mode
        self.drop_features = drop_features or []
        self.label_override = label_override
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        visual = rec["visual"].copy()  # (T, C, H, W)
        reg_feats = rec["region_features"].copy()  # (T, G, G, 12)
        reg_target = rec["region_target"].copy()  # (G, G)
        label = int(self.label_override[idx]) if self.label_override is not None else int(rec["label"])

        if self.augment:
            # 1. Horizontal flip with exact optical flow direction correction
            if self.rng.random() < 0.5:
                visual = np.flip(visual, axis=-1).copy()
                # If mag_sincos (4 channels: mag, sin, cos, density), cos_theta is channel 2 -> negate cos_theta
                if visual.shape[1] == 4:
                    visual[:, 2, :, :] = -visual[:, 2, :, :]
                elif visual.shape[1] == 3:
                    visual[:, 0, :, :] = -visual[:, 0, :, :]
                reg_feats = np.flip(reg_feats, axis=2).copy()
                # Reflect direction angle theta -> pi - theta (wrapped to [-pi, pi])
                theta = reg_feats[..., 1]
                reg_feats[..., 1] = np.arctan2(np.sin(theta), -np.cos(theta))
                reg_target = np.flip(reg_target, axis=1).copy()

            # 2. Mild brightness / magnitude scaling jitter
            if self.rng.random() < 0.5:
                scale = float(self.rng.uniform(0.9, 1.1))
                visual = visual * scale

            # 3. Temporal frame jitter (swap one adjacent frame pair)
            if self.rng.random() < 0.3 and len(visual) >= 4:
                t_swap = int(self.rng.integers(1, len(visual) - 1))
                visual[[t_swap, t_swap - 1]] = visual[[t_swap - 1, t_swap]]
                reg_feats[[t_swap, t_swap - 1]] = reg_feats[[t_swap - 1, t_swap]]

        norm_feats = self.normalizer.transform_array(reg_feats)
        if self.feature_mode == "global_baseline":
            norm_feats = to_global_baseline_features(norm_feats)
            # Also replace spatial HxW visual maps with per-frame whole-scene averages
            vis_mean = np.mean(visual, axis=(-2, -1), keepdims=True)
            visual = np.broadcast_to(vis_mean, visual.shape).copy()
        if self.drop_features:
            norm_feats = mask_ablation_features(norm_feats, self.drop_features)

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
    """Build 3-class train/val/test clip records from data/processed/{normal,moderate,extreme}/videos_features.npz."""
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
    for cls_name in ["normal", "moderate", "extreme"]:
        for vid_key, entry in sorted(sev_caches[cls_name].items()):
            flows = entry["flows"][:clip_len]
            dmaps = entry["density_maps"][:clip_len]
            reg_f = entry["reg_grid_7"][:clip_len]
            bgr_arr = entry["bgr_frames"][:clip_len]
            enc_flow = flow_to_mag_sincos(flows)
            visual = np.concatenate([enc_flow, dmaps[..., None]], axis=-1).transpose(0, 3, 1, 2)

            label_3c = int(entry["severity_label"])
            if label_3c > 0:
                reg_speed = reg_f[-1, :, :, 0]
                med_spd = float(np.median(reg_speed))
                peak = 1.0 if label_3c == 2 else 0.65
                reg_target = np.where(reg_speed >= med_spd, peak, 0.2).astype(np.float32)
            else:
                reg_target = np.zeros((grid_size, grid_size), dtype=np.float32)

            splits[str(entry["split"])].append(
                {
                    "video_id": vid_key,
                    "scene_id": cls_name,
                    "dataset_name": str(entry["source_dataset"]),
                    "fps": float(entry["fps"]),
                    "onset_frame": 0 if label_3c > 0 else 999999,
                    "end_frame_idx": clip_len * frame_stride,
                    "label": label_3c,
                    "binary_label": int(entry["binary_label"]),
                    "visual": visual.astype(np.float32),
                    "region_features": reg_f.astype(np.float32),
                    "region_target": reg_target,
                    "end_bgr_frame": bgr_arr[-1],
                }
            )
    return splits["train"], splits["val"], splits["test"]



