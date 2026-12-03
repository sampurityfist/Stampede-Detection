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
        b, t, g1, g2, d = x.shape
        if not self.enabled:
            return x.mean(dim=1)

        seq = x.permute(0, 2, 3, 1, 4).reshape(b * g1 * g2, t, d)
        if self.mode == "lstm":
            out, _ = self.lstm(seq)
            # Combine last hidden state and temporal mean for stable gradient flow
            pooled = 0.5 * (out[:, -1, :] + out.mean(dim=1))
            pooled = self.norm(pooled)
        else:
            attn_out, _ = self.attn(seq, seq, seq, need_weights=False)
            weights = torch.softmax(self.score_proj(attn_out), dim=1)
            pooled = self.norm(torch.sum(attn_out * weights, dim=1))
        return pooled.reshape(b, g1, g2, d)

