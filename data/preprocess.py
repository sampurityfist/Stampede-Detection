"""Raw-to-processed dataset preprocessing for Hybrid Stampede Detection.

Converts raw crowd photos and CCTV videos from `data/raw/{train,test}/{normal,moderate,extreme}/`
into compressed `.npz` caches under `data/processed/{train,test}/{normal,moderate,extreme}/`:
  - `images_counting.npz`: 112x112 RGB images, 28x28 target density maps, and head counts
  - `videos_features.npz`: 84x84 frames, Farneback optical flow, density maps, and 7x7 physics features
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import torch

from src.density import ScratchDensityRegressor, infer_video_density_maps
from src.features import extract_clip_region_features
from src.flow import compute_clip_flow_sequence

SEVERITY_CLASSES: tuple[str, ...] = ("normal", "moderate", "extreme")


# Image Preprocessing

def points_to_density_map(
    height: int,
    width: int,
    points_xy: np.ndarray,
    out_h: int = 28,
    out_w: int = 28,
    sigma: float = 1.2,
) -> np.ndarray:
    """Rasterize (N, 2) head coordinates (x, y) into a count-preserving Gaussian density map."""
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
        density_map, (kernel_size, kernel_size), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE
    )
    smooth_sum = float(smoothed.sum())
    if smooth_sum > 1e-6:
        smoothed *= float(density_map.sum()) / smooth_sum
    return smoothed.astype(np.float32)


def _parse_count_from_name(name: str) -> int:
    match = re.search(r"_(?:count_|n)(\d+)$", name.lower())
    return int(match.group(1)) if match else 0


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


def _estimate_edge_weighted_density_map(bgr_image: np.ndarray, total_count: float, map_size: int) -> np.ndarray:
    """Estimate a count-preserving spatial density map from Sobel gradients when point labels are absent."""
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
    """Build or load data/processed/{train,test}/{normal,moderate,extreme}/images_counting.npz."""
    has_all = all(
        (proc_dir / split / cls_name / "images_counting.npz").exists()
        for split in ("train", "test")
        for cls_name in SEVERITY_CLASSES
    )
    if has_all:
        caches: dict[str, dict[str, np.ndarray]] = {}
        for cls_name in SEVERITY_CLASSES:
            parts = [dict(np.load(proc_dir / split / cls_name / "images_counting.npz")) for split in ("train", "test")]
            caches[cls_name] = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
        return caches

    caches = {}
    for cls_name in SEVERITY_CLASSES:
        files: list[Path] = []
        for split in ("train", "test"):
            img_dir = raw_dir / split / cls_name / "images"
            if img_dir.exists():
                files.extend(sorted(img_dir.glob("*.jpg")))
        if not files:
            raise FileNotFoundError(
                f"No .jpg images in '{raw_dir}/{{train,test}}/{cls_name}/images/'. See data/README.md to download data.zip."
            )

        mall_files = [p for p in files if p.name.startswith("cuhk_mall_")]
        other_files = [p for p in files if not p.name.startswith("cuhk_mall_")][:120]
        selected_files = mall_files + other_files

        num_images = len(selected_files)
        imgs_u8 = np.zeros((num_images, 3, img_size, img_size), dtype=np.uint8)
        dmaps_f32 = np.zeros((num_images, 1, map_size, map_size), dtype=np.float32)
        counts_f32 = np.zeros(num_images, dtype=np.float32)
        splits_arr: list[str] = []
        sources_arr: list[str] = []

        for idx, image_path in enumerate(selected_files):
            count, split, source, _ = _infer_image_metadata(image_path, idx)
            bgr_image = cv2.imread(str(image_path))
            if bgr_image is not None:
                rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb_image, (img_size, img_size), interpolation=cv2.INTER_AREA)
                imgs_u8[idx] = resized.transpose(2, 0, 1)
                dmaps_f32[idx, 0] = _estimate_edge_weighted_density_map(bgr_image, count, map_size)
            counts_f32[idx] = count
            splits_arr.append(split)
            sources_arr.append(source)

        splits_np, sources_np = np.array(splits_arr), np.array(sources_arr)
        is_test = splits_np == "test"
        for split_name, mask in (("train", ~is_test), ("test", is_test)):
            out_file = proc_dir / split_name / cls_name / "images_counting.npz"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_file,
                imgs=imgs_u8[mask],
                dmaps=dmaps_f32[mask],
                counts=counts_f32[mask],
                splits=splits_np[mask],
                sources=sources_np[mask],
            )
            print(f"[preprocess] Saved data/processed/{split_name}/{cls_name}/images_counting.npz: {int(mask.sum())} photos")
        caches[cls_name] = {"imgs": imgs_u8, "dmaps": dmaps_f32, "counts": counts_f32, "splits": splits_np, "sources": sources_np}

    return caches

# 2. Video Preprocessing

def _infer_video_metadata(video_path: Path, video_index: int) -> tuple[str, bool, bool, str]:
    """Infer (split, is_umn3, is_mall, source_dataset) from a curated video path."""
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
    """Decode, crop benchmark overlays, resize to img_size, and pad to at least min_frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    sampled_bgr: list[np.ndarray] = []
    sampled_gray: list[np.ndarray] = []
    raw_frame_idx = 0
    max_sampled = 400 if (is_umn3 or is_mall) else 20

    while len(sampled_bgr) < max_sampled:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_frame_idx % frame_stride == 0:
            if is_umn3 and frame.shape[0] >= 200 and crop_top_banner_px > 0:
                frame = frame[crop_top_banner_px:, :]
            if is_mall and frame.shape[1] >= 900:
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
    """Calculate or load data/processed/{train,test}/{normal,moderate,extreme}/videos_features.npz."""
    if device is None:
        device = next(density_model.parameters()).device

    class_map = [("normal", 0, 0), ("moderate", 1, 1), ("extreme", 2, 1)]
    all_caches: dict[str, dict[str, dict[str, Any]]] = {}

    has_all_caches = all(
        (proc_dir / split / cls_name / "videos_features.npz").exists()
        for split in ("train", "test")
        for cls_name, _, _ in class_map
    )
    if not has_all_caches:
        has_any_raw = any(
            (raw_dir / split / cls_name / "videos").exists()
            and any(
                p.is_file() and p.suffix.lower() in {".avi", ".mp4", ".mov"}
                for p in (raw_dir / split / cls_name / "videos").glob("*")
            )
            for split in ("train", "test")
            for cls_name, _, _ in class_map
        )
        if not has_any_raw:
            raise FileNotFoundError(
                f"No processed caches in '{proc_dir}/{{train,test}}' and no raw videos in "
                f"'{raw_dir}/{{train,test}}/{{normal,moderate,extreme}}/videos/'. See data/README.md to download data.zip."
            )

    for cls_name, severity_label, binary_label in class_map:
        tr_npz = proc_dir / "train" / cls_name / "videos_features.npz"
        te_npz = proc_dir / "test" / cls_name / "videos_features.npz"
        if tr_npz.exists() and te_npz.exists():
            merged: dict[str, dict[str, Any]] = {}
            for path in (tr_npz, te_npz):
                with np.load(path, allow_pickle=True) as archive:
                    merged.update(archive["videos"].item())
            if merged:
                all_caches[cls_name] = merged
                continue

        video_files: list[Path] = []
        for split in ("train", "test"):
            vdir = raw_dir / split / cls_name / "videos"
            if vdir.exists():
                video_files.extend(
                    sorted(p for p in vdir.glob("*") if p.is_file() and p.suffix.lower() in {".avi", ".mp4", ".mov"})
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
            if split == "test":
                te_cache[stem] = entry
            else:
                tr_cache[stem] = entry

        for split, sub in (("train", tr_cache), ("test", te_cache)):
            out_npz = proc_dir / split / cls_name / "videos_features.npz"
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_npz, videos=np.array(sub, dtype=object))
            print(f"[preprocess] Saved data/processed/{split}/{cls_name}/videos_features.npz: {len(sub)} videos", flush=True)
        all_caches[cls_name] = {**tr_cache, **te_cache}

    return all_caches

