"""Temporal sequence module.

Aggregates frame tokens across the time dimension using an LSTM or Temporal Attention.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAggregator(nn.Module):
    """Aggregates per-frame region representations (B, T, G, G, D) across T frames -> (B, G, G, D)."""

    def __init__(
        self,
        dim: int = 128,
        mode: str = "lstm",
        num_layers: int = 1,
        dropout: float = 0.1,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        self.enabled = enabled

        if enabled:
            if mode == "lstm":
                self.lstm = nn.LSTM(
                    input_size=dim,
                    hidden_size=dim,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=False,
                )
                self.norm = nn.LayerNorm(dim)
            elif mode == "attention":
                self.attn = nn.MultiheadAttention(
                    embed_dim=dim,
                    num_heads=4,
                    dropout=dropout,
                    batch_first=True,
                )
                self.score_proj = nn.Linear(dim, 1)
                self.norm = nn.LayerNorm(dim)
            else:
                raise ValueError(f"Unknown temporal mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate (B, T, G, G, D) over T -> (B, G, G, D)."""
        batch_size, num_frames, grid_rows, grid_cols, embed_dim = x.shape
        if not self.enabled:
            return x.mean(dim=1)

        region_sequences = x.permute(0, 2, 3, 1, 4).reshape(
            batch_size * grid_rows * grid_cols, num_frames, embed_dim
        )
        if self.mode == "lstm":
            lstm_outputs, _ = self.lstm(region_sequences)
            # Blend last step and temporal mean to preserve both late-frame sensitivity and gradient flow.
            aggregated = 0.5 * (lstm_outputs[:, -1, :] + lstm_outputs.mean(dim=1))
            aggregated = self.norm(aggregated)
        else:
            attn_outputs, _ = self.attn(region_sequences, region_sequences, region_sequences, need_weights=False)
            attn_weights = torch.softmax(self.score_proj(attn_outputs), dim=1)
            aggregated = self.norm(torch.sum(attn_outputs * attn_weights, dim=1))
        return aggregated.reshape(batch_size, grid_rows, grid_cols, embed_dim)

