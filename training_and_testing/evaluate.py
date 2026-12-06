"""Warning lead-time evaluation for crowd transition video sequences."""
from __future__ import annotations

from typing import Any

import numpy as np


def compute_video_lead_time(
    frame_indices: np.ndarray,
    frame_labels: np.ndarray,
    risk_scores: np.ndarray,
    threshold: float = 0.5,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Compute warning lead time for a single video sequence with a labelled transition onset.

    Lead time = onset_frame - first_alarm_frame where risk_score >= threshold.
    Positive values indicate early warning before ground-truth onset.
    """
    sorted_frames = np.asarray(frame_indices, dtype=np.int64)
    labels = np.asarray(frame_labels, dtype=np.int64)
    scores = np.asarray(risk_scores, dtype=np.float64)

    order = np.argsort(sorted_frames)
    sorted_frames, labels, scores = sorted_frames[order], labels[order], scores[order]

    abnormal_positions = np.where(labels == 1)[0]
    normal_positions = np.where(labels == 0)[0]
    if len(abnormal_positions) == 0 or len(normal_positions) == 0:
        return {"has_clear_onset": False}

    first_abnormal_pos = int(abnormal_positions[0])
    if first_abnormal_pos == 0:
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
    return {
        "has_clear_onset": True,
        "detected": True,
        "onset_frame": onset_frame,
        "first_alarm_frame": first_alarm_frame,
        "lead_time_frames": lead_frames,
        "lead_time_seconds": round(float(lead_frames / max(fps, 1e-6)), 4),
    }
