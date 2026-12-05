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
        batch_size, num_frames, channels, height, width = visual_inputs.shape
        flat_frames = visual_inputs.reshape(batch_size * num_frames, channels, height, width)
        visual_embeddings = self.cnn(flat_frames).reshape(batch_size, num_frames, -1)

        # Average across GxG spatial cells so the reference baseline sees only scene-level dynamics.
        global_features = region_features.mean(dim=(2, 3))
        feature_embeddings = self.feat_proj(global_features)

        fused_sequence = torch.cat([visual_embeddings, feature_embeddings], dim=-1)
        lstm_outputs, _ = self.lstm(fused_sequence)
        final_hidden = lstm_outputs[:, -1, :]

        clip_logits = self.clip_head(final_hidden)
        region_logits = self.region_head(final_hidden).reshape(batch_size, self.grid_size, self.grid_size)
        return {
            "clip_logits": clip_logits,
            "region_logits": region_logits,
            "region_probs": torch.sigmoid(region_logits),
        }

