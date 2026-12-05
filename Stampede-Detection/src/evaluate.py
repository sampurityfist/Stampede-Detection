"""Evaluation metrics, warning lead-time analysis, false-alarm rate, weak 4-class evaluation,
and paired Wilcoxon signed-rank statistical testing.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, false-alarm rate (FPR on normal clips), and confusion matrix."""
    _ = y_prob  # Retained in public signature for callers that also pass predicted probabilities.
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    # False-alarm rate = FP / (FP + TN) = fraction of normal clips/frames flagged as abnormal.
    normal_mask = y_true_arr == 0
    false_alarm_rate = float(np.mean(y_pred_arr[normal_mask] == 1)) if np.any(normal_mask) else 0.0

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist()
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "confusion_matrix": cm,
    }


def compute_video_lead_time(
    frame_indices: np.ndarray,
    frame_labels: np.ndarray,
    risk_scores: np.ndarray,
    threshold: float = 0.5,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Compute warning lead time for a single video/event sequence with a labelled transition onset.

    Definitions:
      - Transition onset: the first labelled abnormal frame (frame_labels == 1) in a video.
      - Warning lead time = onset_frame - first_alarm_frame where risk_score >= threshold.
        (Positive value = early warning before ground-truth onset; negative = late detection).
      - Reported only on videos that contain a clear transition from normal (0) to abnormal (1).
    """
    sorted_frames = np.asarray(frame_indices, dtype=np.int64)
    labels = np.asarray(frame_labels, dtype=np.int64)
    scores = np.asarray(risk_scores, dtype=np.float64)

    order = np.argsort(sorted_frames)
    sorted_frames = sorted_frames[order]
    labels = labels[order]
    scores = scores[order]

    abnormal_positions = np.where(labels == 1)[0]
    normal_positions = np.where(labels == 0)[0]
    if len(abnormal_positions) == 0 or len(normal_positions) == 0:
        return {"has_clear_onset": False}

    first_abnormal_pos = int(abnormal_positions[0])
    if first_abnormal_pos == 0:
        # Video starts abnormal at frame 0; there is no normal-to-abnormal transition.
        return {"has_clear_onset": False}

    onset_frame = int(sorted_frames[first_abnormal_pos])
    alarm_positions = np.where(scores >= threshold)[0]
    if len(alarm_positions) == 0:
        return {
            "has_clear_onset": True,
            "detected": False,
            "onset_frame": onset_frame,
            "first_alarm_frame": None,
            "lead_time_frames": None,
            "lead_time_seconds": None,
        }

    first_alarm_frame = int(sorted_frames[int(alarm_positions[0])])
    lead_frames = int(onset_frame - first_alarm_frame)
    lead_seconds = float(lead_frames / max(fps, 1e-6))
    return {
        "has_clear_onset": True,
        "detected": True,
        "onset_frame": onset_frame,
        "first_alarm_frame": first_alarm_frame,
        "lead_time_frames": lead_frames,
        "lead_time_seconds": round(lead_seconds, 4),
    }


def summarize_lead_times(video_records: list[dict[str, Any]], threshold: float = 0.5, fps: float = 30.0) -> dict[str, Any]:
    """Aggregate warning lead times across all videos with a clear labelled onset."""
    per_video: list[dict[str, Any]] = []
    lead_frames_list: list[int] = []
    lead_seconds_list: list[float] = []

    for record in video_records:
        video_result = compute_video_lead_time(
            record["frame_indices"],
            record["frame_labels"],
            record["risk_scores"],
            threshold=threshold,
            fps=float(record.get("fps", fps)),
        )
        video_result["video_id"] = record.get("video_id", "unknown")
        per_video.append(video_result)
        if video_result.get("has_clear_onset") and video_result.get("detected") and video_result["lead_time_frames"] is not None:
            lead_frames_list.append(int(video_result["lead_time_frames"]))
            lead_seconds_list.append(float(video_result["lead_time_seconds"]))

    num_onset_videos = sum(1 for result in per_video if result.get("has_clear_onset"))
    if not lead_frames_list:
        return {
            "num_onset_videos": num_onset_videos,
            "num_detected_videos": 0,
            "mean_lead_frames": None,
            "median_lead_frames": None,
            "mean_lead_seconds": None,
            "median_lead_seconds": None,
            "per_video": per_video,
        }

    return {
        "num_onset_videos": num_onset_videos,
        "num_detected_videos": len(lead_frames_list),
        "mean_lead_frames": round(float(np.mean(lead_frames_list)), 2),
        "median_lead_frames": round(float(np.median(lead_frames_list)), 2),
        "std_lead_frames": round(float(np.std(lead_frames_list)), 2),
        "mean_lead_seconds": round(float(np.mean(lead_seconds_list)), 3),
        "median_lead_seconds": round(float(np.median(lead_seconds_list)), 3),
        "std_lead_seconds": round(float(np.std(lead_seconds_list)), 3),
        "per_video": per_video,
    }


def run_paired_wilcoxon_test(
    baseline_scores: list[float] | np.ndarray,
    main_scores: list[float] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run paired Wilcoxon signed-rank test between Baseline and Main across folds/seeds.

    Explicitly reports whether the difference is statistically significant at alpha,
    handling ties or small sample sizes transparently.
    """
    baseline_arr = np.asarray(baseline_scores, dtype=np.float64)
    main_arr = np.asarray(main_scores, dtype=np.float64)
    if len(baseline_arr) != len(main_arr):
        raise ValueError("Baseline and Main score arrays must have identical length for paired test")

    diffs = main_arr - baseline_arr
    if np.allclose(diffs, 0.0):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "alpha": alpha,
            "n_pairs": len(baseline_arr),
            "mean_diff": 0.0,
            "statement": "Difference is NOT statistically significant (all paired differences are zero; p = 1.0).",
        }

    try:
        test_result = wilcoxon(main_arr, baseline_arr, zero_method="zsplit", alternative="two-sided")
        statistic = float(test_result.statistic)
        p_value = float(test_result.pvalue)
    except Exception as exc:
        return {
            "statistic": None,
            "p_value": 1.0,
            "significant": False,
            "alpha": alpha,
            "n_pairs": len(baseline_arr),
            "mean_diff": round(float(np.mean(diffs)), 4),
            "statement": f"Difference is NOT statistically significant (Wilcoxon could not reject null: {exc}).",
        }

    is_significant = bool(p_value < alpha)
    verdict = "IS statistically significant" if is_significant else "is NOT statistically significant"
    return {
        "statistic": round(statistic, 4),
        "p_value": round(p_value, 4),
        "significant": is_significant,
        "alpha": alpha,
        "n_pairs": len(baseline_arr),
        "mean_diff": round(float(np.mean(diffs)), 4),
        "statement": (
            f"Paired Wilcoxon signed-rank test (n={len(baseline_arr)}): "
            f"statistic={statistic:.4f}, p={p_value:.4f} -> difference {verdict} at alpha={alpha}."
        ),
    }


def fit_weak_4class_thresholds(train_region_features: np.ndarray) -> dict[str, float]:
    """Fit density and motion speed thresholds strictly on the training split for the WEAK 4-class task.

    WARNING: Labels derived from these thresholds are self-derived from the same features
    the model observes (circular supervision) and must ONLY be evaluated separately as a
    secondary diagnostic task, never mixed into primary binary results.
    """
    # train_region_features: (N, T, G, G, 12) -> index 0 is speed, index 3 is density
    clip_speed = train_region_features[..., 0].mean(axis=(1, 2, 3))
    clip_density = train_region_features[..., 3].mean(axis=(1, 2, 3))
    return {
        "speed_p50": float(np.percentile(clip_speed, 50)),
        "speed_p80": float(np.percentile(clip_speed, 80)),
        "density_p50": float(np.percentile(clip_density, 50)),
        "density_p75": float(np.percentile(clip_density, 75)),
    }


def derive_weak_4class_labels(
    region_features: np.ndarray,
    thresholds: dict[str, float],
) -> np.ndarray:
    """Assign WEAK self-derived 4-class state: 0=normal, 1=moderate, 2=dense, 3=risky."""
    clip_speed = region_features[..., 0].mean(axis=(1, 2, 3))
    clip_density = region_features[..., 3].mean(axis=(1, 2, 3))
    labels = np.zeros(len(region_features), dtype=np.int64)

    for i, (spd, rho) in enumerate(zip(clip_speed, clip_density)):
        if spd >= thresholds["speed_p80"]:
            labels[i] = 3  # risky (high kinetic speed / panic dispersal)
        elif rho >= thresholds["density_p75"]:
            labels[i] = 2  # dense
        elif spd >= thresholds["speed_p50"] or rho >= thresholds["density_p50"]:
            labels[i] = 1  # moderate
        else:
            labels[i] = 0  # normal
    return labels

