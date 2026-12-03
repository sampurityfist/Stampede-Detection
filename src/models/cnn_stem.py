"""Region CNN Stem.

Extracts local spatial tokens from video frames and optical flow channels.
Uses lightweight Conv blocks with GroupNorm and GELU activations.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RegionCNNStem(nn.Module):
    """Convolutional stem that maps input frames (B, T, C, H, W) to region tokens (B, T, G, G, D)."""

    def __init__(
        self,
        in_channels: int = 4,
        token_dim: int = 128,
        grid_size: int = 7,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.token_dim = token_dim
        self.grid_size = grid_size
        self.enabled = enabled

        if enabled:
            c1 = max(token_dim // 4, 16)
            c2 = max(token_dim // 2, 32)
            self.conv_blocks = nn.Sequential(
                # Block 1
                nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, c1), num_channels=c1),
                nn.GELU(),
                # Block 2
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, c2), num_channels=c2),
                nn.GELU(),
                # Block 3
                nn.Conv2d(c2, token_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, token_dim), num_channels=token_dim),
                nn.GELU(),
                # Block 4: spatial refinement before adaptive GxG pooling
                nn.Conv2d(token_dim, token_dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(num_groups=min(8, token_dim), num_channels=token_dim),
                nn.GELU(),
            )
            self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        else:
            # Ablation: no CNN stem; average pool raw channels per GxG cell and linearly project
            self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
            self.linear_proj = nn.Linear(in_channels, token_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, T, C_in, H, W).

        Returns:
            tokens: Region tokens of shape (B, T, G, G, token_dim).
        """
        b, t, c, h, w = x.shape
        flat = x.reshape(b * t, c, h, w)
        if self.enabled:
            feat = self.conv_blocks(flat)
            grid = self.pool(feat)  # (B*T, D, G, G)
            grid = grid.permute(0, 2, 3, 1)  # (B*T, G, G, D)
        else:
            pooled = self.pool(flat).permute(0, 2, 3, 1)  # (B*T, G, G, C_in)
            grid = self.linear_proj(pooled)
        return grid.reshape(b, t, self.grid_size, self.grid_size, self.token_dim)

