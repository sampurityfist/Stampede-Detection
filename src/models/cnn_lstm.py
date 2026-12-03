"""Baseline CNN-LSTM Model.

A standard reference architecture combining 2D CNN feature extraction with an LSTM.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.features import NUM_REGION_FEATURES


class ScratchCNNLSTM(nn.Module):
    """Reference CNN-LSTM model processing video frames and scene-level crowd features."""

    def __init__(
        self,
        in_channels: int = 4,
        num_features: int = NUM_REGION_FEATURES,
        grid_size: int = 7,
        hidden_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.feat_proj = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.clip_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.region_head = nn.Linear(hidden_dim, grid_size * grid_size)

    def forward(
        self,
        visual_inputs: torch.Tensor,
        region_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, t, c, h, w = visual_inputs.shape
        cnn_out = self.cnn(visual_inputs.reshape(b * t, c, h, w)).reshape(b, t, -1)
        # Global average across regions
        global_feat = region_features.mean(dim=(2, 3))
        f_out = self.feat_proj(global_feat)
        seq = torch.cat([cnn_out, f_out], dim=-1)
        lstm_out, _ = self.lstm(seq)
        final_h = lstm_out[:, -1, :]
        clip_logits = self.clip_head(final_h)
        region_logits = self.region_head(final_h).reshape(b, self.grid_size, self.grid_size)
        return {
            "clip_logits": clip_logits,
            "region_logits": region_logits,
            "region_probs": torch.sigmoid(region_logits),
        }

