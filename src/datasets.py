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
from src.flow import compute_clip_flow_sequence, flow_to_mag_sincos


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


# UMN 3-Scenes event boundaries (7,739 frames across 11 clips).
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

# UMN courtyard segments (13,285 frames); use the clean left video panel.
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


def _infer_video_metadata(video_path: Path, video_index: int) -> tuple[str, bool, bool, str]:
    """Infer split, dataset flags, and source dataset name from a curated video path."""
    stem = video_path.stem.lower()
    if stem.startswith("train_"):
        split = "train"
    elif stem.startswith("val_"):
        split = "val"
    elif stem.startswith("test_"):
        split = "test"
    elif video_index % 7 == 0:
        split = "test"
    elif video_index % 7 == 1:
        split = "val"
    else:
        split = "train"

    is_umn3 = "umn_3scenes" in stem
    is_mall = "umn_mall" in stem
    if is_umn3:
        source_dataset = "UMN_3Scenes"
    elif is_mall:
        source_dataset = "UMN_Courtyard_Mall"
    elif "violent_flows" in stem:
        source_dataset = "Violent_Flows"
    else:
        source_dataset = "Custom"
    return split, is_umn3, is_mall, source_dataset


def _sample_and_preprocess_video_frames(
    video_path: Path,
    img_size: int,
    frame_stride: int,
    crop_top_banner_px: int,
    is_umn3: bool,
    is_mall: bool,
    min_frames: int = 16,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Read, crop dataset-specific borders, resize, and pad a video to at least min_frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    sampled_bgr: list[np.ndarray] = []
    sampled_gray: list[np.ndarray] = []
    raw_frame_idx = 0
    # Limit non-UMN clips to 20 sampled frames for faster processing.
    max_sampled = 400 if (is_umn3 or is_mall) else 20

    while len(sampled_bgr) < max_sampled:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_frame_idx % frame_stride == 0:
            if is_umn3 and frame.shape[0] >= 200 and crop_top_banner_px > 0:
                frame = frame[crop_top_banner_px:, :]
            if is_mall and frame.shape[1] >= 900:
                # Keep the clean courtyard panel; discard alarm overlays.
                frame = frame[:, :320]
            resized = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA)
            sampled_bgr.append(resized)
            sampled_gray.append(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))
        raw_frame_idx += 1
    cap.release()

    if not sampled_bgr:
        return None

    while len(sampled_bgr) < min_frames:
        sampled_bgr.append(sampled_bgr[-1].copy())
        sampled_gray.append(sampled_gray[-1].copy())

    return fps, np.stack(sampled_bgr, axis=0), np.stack(sampled_gray, axis=0)


def extract_and_cache_severity_videos(
    raw_dir: Path,
    proc_dir: Path,
    density_model: ScratchDensityRegressor,
    img_size: int = 84,
    frame_stride: int = 2,
    crop_top_banner_px: int = 42,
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

    has_all_caches = all(
        (proc_dir / sp / cls_name / "videos_features.npz").exists()
        for sp in ("train", "test")
        for cls_name, _, _ in class_map
    )
    if not has_all_caches:
        has_any_raw = any(
            (raw_dir / sp / cls_name / "videos").exists()
            and any(
                path.is_file() and path.suffix.lower() in {".avi", ".mp4", ".mov"}
                for path in (raw_dir / sp / cls_name / "videos").glob("*")
            )
            for sp in ("train", "test")
            for cls_name, _, _ in class_map
        )
        if not has_any_raw:
            raise FileNotFoundError(
                f"No processed caches in '{proc_dir}/{{train,test}}' and no raw video files in '{raw_dir}/{{train,test}}/{{normal,moderate,extreme}}/videos/'. "
                "See data/README.md to download data.zip."
            )

    for cls_name, severity_label, binary_label in class_map:
        tr_npz = proc_dir / "train" / cls_name / "videos_features.npz"
        te_npz = proc_dir / "test" / cls_name / "videos_features.npz"
        if tr_npz.exists() and te_npz.exists():
            merged: dict[str, dict[str, Any]] = {}
            for p in (tr_npz, te_npz):
                with np.load(p, allow_pickle=True) as z:
                    merged.update(z["videos"].item())
            if merged:
                all_caches[cls_name] = merged
                continue

        video_files: list[Path] = []
        for sp in ("train", "test"):
            vdir = raw_dir / sp / cls_name / "videos"
            if vdir.exists():
                video_files.extend(
                    sorted(path for path in vdir.glob("*") if path.is_file() and path.suffix.lower() in {".avi", ".mp4", ".mov"})
                )

        tr_cache: dict[str, dict[str, Any]] = {}
        te_cache: dict[str, dict[str, Any]] = {}
        for video_idx, video_path in enumerate(video_files):
            split, is_umn3, is_mall, source_dataset = _infer_video_metadata(video_path, video_idx)
            sampled = _sample_and_preprocess_video_frames(
                video_path=video_path,
                img_size=img_size,
                frame_stride=frame_stride,
                crop_top_banner_px=crop_top_banner_px,
                is_umn3=is_umn3,
                is_mall=is_mall,
            )
            if sampled is None:
                continue

            fps, bgr_arr, gray_arr = sampled
            flows, _ = compute_clip_flow_sequence(gray_arr, mode="dxdy")
            dmaps = infer_video_density_maps(
                density_model, bgr_arr, out_size=(img_size, img_size), batch_size=32, device=device
            )
            stem = video_path.stem.lower()
            entry: dict[str, Any] = {
                "filename": video_path.name,
                "video_id": stem,
                "split": split,
                "source_dataset": source_dataset,
                "severity_class": cls_name,
                "severity_label": severity_label,
                "binary_label": binary_label,
                "fps": fps,
                "flows": flows,
                "density_maps": dmaps,
                "bgr_frames": bgr_arr,
                "reg_grid_7": extract_clip_region_features(flows, dmaps, grid_size=7, region_mode="grid"),
            }
            if is_umn3:
                entry["reg_grid_5"] = extract_clip_region_features(flows, dmaps, grid_size=5, region_mode="grid")
                entry["reg_grid_9"] = extract_clip_region_features(flows, dmaps, grid_size=9, region_mode="grid")
                entry["reg_cluster_7"] = extract_clip_region_features(flows, dmaps, grid_size=7, region_mode="cluster")

            if split == "test":
                te_cache[stem] = entry
            else:
                tr_cache[stem] = entry

        for sp, sub in (("train", tr_cache), ("test", te_cache)):
            out_npz = proc_dir / sp / cls_name / "videos_features.npz"
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_npz, videos=np.array(sub, dtype=object))
            print(f"[cache] Saved data/processed/{sp}/{cls_name}/videos_features.npz: {len(sub)} videos", flush=True)
        all_caches[cls_name] = {**tr_cache, **te_cache}

    return all_caches


def _assign_subclip_frame_labels(severity_idx: int, num_frames: int) -> list[int]:
    """Assign binary frame labels for a severity segment (last third of moderate marks transition onset)."""
    if severity_idx == 0:
        return [0] * num_frames
    if severity_idx == 1:
        onset_offset = max(1, (2 * num_frames) // 3)
        return [1 if frame_idx >= onset_offset else 0 for frame_idx in range(num_frames)]
    return [1] * num_frames


def _assemble_single_subclip(
    spec: SubClipSpec,
    severity_caches: dict[str, dict[str, dict[str, Any]]],
    frame_stride: int,
) -> dict[str, np.ndarray] | None:
    """Concatenate normal/moderate/extreme segments belonging to one SubClipSpec."""
    short_tag = spec.video_id.replace("umn_", "").replace("mall_", "")
    prefix = "umn_3scenes" if "umn_s" in spec.video_id else "umn_mall"
    match_token = f"_{prefix}_{short_tag}_"

    flows_list: list[np.ndarray] = []
    dmaps_list: list[np.ndarray] = []
    bgr_list: list[np.ndarray] = []
    grid7_list: list[np.ndarray] = []
    grid5_list: list[np.ndarray] = []
    grid9_list: list[np.ndarray] = []
    cluster7_list: list[np.ndarray] = []
    sampled_frame_indices: list[int] = []
    sampled_labels: list[int] = []
    abs_frame = spec.start_frame

    for severity_idx, severity_name in enumerate(["normal", "moderate", "extreme"]):
        matches = [entry for key, entry in sorted(severity_caches[severity_name].items()) if match_token in key]
        for entry in matches:
            num_clip_frames = len(entry["flows"])
            flows_list.append(entry["flows"])
            dmaps_list.append(entry["density_maps"])
            bgr_list.append(entry["bgr_frames"])
            grid7_list.append(entry["reg_grid_7"])
            if "reg_grid_5" in entry:
                grid5_list.append(entry["reg_grid_5"])
                grid9_list.append(entry["reg_grid_9"])
                cluster7_list.append(entry["reg_cluster_7"])

            frame_labels = _assign_subclip_frame_labels(severity_idx, num_clip_frames)
            sampled_labels.extend(frame_labels)
            sampled_frame_indices.extend(range(abs_frame, abs_frame + num_clip_frames * frame_stride, frame_stride))
            abs_frame += num_clip_frames * frame_stride

    if not flows_list:
        return None

    positive_indices = [sampled_frame_indices[i] for i, lbl in enumerate(sampled_labels) if lbl == 1]
    onset_frame = int(positive_indices[0]) if positive_indices else int(sampled_frame_indices[-1] + 1)

    subclip_entry: dict[str, np.ndarray] = {
        "video_id": np.array(spec.video_id),
        "dataset_name": np.array(spec.dataset_name),
        "scene_id": np.array(spec.scene_id),
        "fps": np.array(spec.fps, dtype=np.float32),
        "onset_frame": np.array(onset_frame, dtype=np.int64),
        "frame_indices": np.array(sampled_frame_indices, dtype=np.int64),
        "frame_labels": np.array(sampled_labels, dtype=np.int64),
        "flows": np.concatenate(flows_list, axis=0),
        "density_maps": np.concatenate(dmaps_list, axis=0),
        "bgr_frames": np.concatenate(bgr_list, axis=0),
        "reg_grid_7": np.concatenate(grid7_list, axis=0),
    }
    if grid5_list:
        subclip_entry["reg_grid_5"] = np.concatenate(grid5_list, axis=0)
        subclip_entry["reg_grid_9"] = np.concatenate(grid9_list, axis=0)
        subclip_entry["reg_cluster_7"] = np.concatenate(cluster7_list, axis=0)
    return subclip_entry


def extract_and_cache_subclips(
    specs: tuple[SubClipSpec, ...],
    raw_dir: Path,
    cache_path: Path,
    density_model: ScratchDensityRegressor,
    img_size: int = 84,
    frame_stride: int = 2,
    crop_top_banner_px: int = 42,
    device: torch.device | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Assemble sub-clip transition sequences directly from data/processed/{normal,moderate,extreme}/videos_features.npz."""
    _ = cache_path  # Retained in public signature; caches live per severity class under proc_dir.
    proc_dir = raw_dir.parent / "processed"
    severity_caches = extract_and_cache_severity_videos(
        raw_dir=raw_dir,
        proc_dir=proc_dir,
        density_model=density_model,
        img_size=img_size,
        frame_stride=frame_stride,
        crop_top_banner_px=crop_top_banner_px,
        device=device,
    )

    subclip_data: dict[str, dict[str, np.ndarray]] = {}
    for spec in specs:
        entry = _assemble_single_subclip(spec, severity_caches, frame_stride)
        if entry is not None:
            subclip_data[spec.video_id] = entry
    return subclip_data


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
    for video_id in video_ids:
        subclip = subclip_data[video_id]
        flows_all = subclip["flows"]
        dmaps_all = subclip["density_maps"]
        frame_indices = subclip["frame_indices"]
        frame_labels = subclip["frame_labels"]
        num_frames = len(flows_all)

        if cache_key in subclip:
            full_reg_feats = subclip[cache_key]
        else:
            full_reg_feats = extract_clip_region_features(
                flows_all,
                dmaps_all,
                grid_size=grid_size,
                region_mode=region_mode,
            )

        encoded_flows = flow_to_mag_sincos(flows_all) if flow_mode == "mag_sincos" else flows_all.copy()
        # Stack flow and density as (N, C_in, H, W).
        visual_all = np.concatenate([encoded_flows, dmaps_all[..., None]], axis=-1).transpose(0, 3, 1, 2)

        for start in range(0, max(1, num_frames - clip_len + 1), clip_step):
            end = start + clip_len
            if end > num_frames:
                break
            clip_labels = frame_labels[start:end]
            # Mark abnormal if the final frame or at least 25% of the clip is abnormal.
            clip_label = int(clip_labels[-1] == 1 or np.mean(clip_labels) >= 0.25)
            end_frame_idx = int(frame_indices[end - 1])

            clip_reg_feats = full_reg_feats[start:end]
            region_target = _compute_weak_region_target(
                clip_reg_feats,
                is_abnormal=(clip_label == 1),
                grid_size=grid_size,
                high_speed_value=1.0,
                low_speed_value=0.25,
            )

            records.append(
                {
                    "video_id": video_id,
                    "scene_id": str(subclip["scene_id"]),
                    "dataset_name": str(subclip["dataset_name"]),
                    "fps": float(subclip["fps"]),
                    "onset_frame": int(subclip["onset_frame"]),
                    "end_frame_idx": end_frame_idx,
                    "label": clip_label,
                    "visual": visual_all[start:end].astype(np.float32),
                    "raw_flows": flows_all[start:end].astype(np.float32),
                    "density_maps": dmaps_all[start:end].astype(np.float32),
                    "region_features": clip_reg_feats.astype(np.float32),
                    "region_target": region_target,
                    "end_bgr_frame": subclip["bgr_frames"][end - 1],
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

    def _apply_augmentations(
        self,
        visual: np.ndarray,
        reg_feats: np.ndarray,
        reg_target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply flow-consistent horizontal flip, magnitude jitter, and adjacent-frame swap."""
        if self.rng.random() < 0.5:
            visual = np.flip(visual, axis=-1).copy()
            # Negate horizontal flow: cos(theta) in 4-channel input, dx in 3-channel input.
            if visual.shape[1] == 4:
                visual[:, 2, :, :] = -visual[:, 2, :, :]
            elif visual.shape[1] == 3:
                visual[:, 0, :, :] = -visual[:, 0, :, :]
            reg_feats = np.flip(reg_feats, axis=2).copy()
            # Reflect direction across the vertical axis.
            theta = reg_feats[..., 1]
            reflected = np.arctan2(np.sin(theta), -np.cos(theta))
            reg_feats[..., 1] = np.where(reg_feats[..., 0] > 1e-6, reflected, 0.0)
            reg_target = np.flip(reg_target, axis=1).copy()

        if self.rng.random() < 0.5:
            scale = float(self.rng.uniform(0.9, 1.1))
            if visual.shape[1] == 4:
                # Scale magnitude and density, preserving the unit sin/cos channels.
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
        visual = rec["visual"].copy()  # (T, C, H, W)
        reg_feats = rec["region_features"].copy()  # (T, G, G, 12)
        reg_target = rec["region_target"].copy()  # (G, G)
        label = int(self.label_override[idx]) if self.label_override is not None else int(rec["label"])

        if self.augment:
            visual, reg_feats, reg_target = self._apply_augmentations(visual, reg_feats, reg_target)

        norm_feats = self.normalizer.transform_array(reg_feats)
        if self.feature_mode == "global_baseline":
            norm_feats = to_global_baseline_features(norm_feats)
            # Replace spatial maps with scene averages for the global baseline.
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
    _ = cache_path  # Retained in public signature; caches live per severity class under proc_dir.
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
            flows_all = entry["flows"]
            dmaps_all = entry["density_maps"]
            reg_all = entry["reg_grid_7"]
            bgr_all = entry["bgr_frames"]
            n_frames = len(flows_all)
            if n_frames < clip_len:
                continue

            # Extract up to 4 evenly-spaced sliding clips per video so all motion phases are covered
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



