"""Region CNN Stem.

Extracts local spatial tokens from video frames and optical flow channels.
Uses lightweight Conv blocks with GroupNorm and GELU activations.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _make_conv_gn_gelu_block(in_channels: int, out_channels: int, stride: int) -> list[nn.Module]:
    """Create a Conv2d -> GroupNorm -> GELU sequence without altering Sequential indexing."""
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
        nn.GELU(),
    ]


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
            stage1_channels = max(token_dim // 4, 16)
            stage2_channels = max(token_dim // 2, 32)
            # Keep Sequential layer order intact so saved checkpoint keys match exactly.
            layers = [
                *_make_conv_gn_gelu_block(in_channels, stage1_channels, stride=2),
                *_make_conv_gn_gelu_block(stage1_channels, stage2_channels, stride=2),
                *_make_conv_gn_gelu_block(stage2_channels, token_dim, stride=2),
                *_make_conv_gn_gelu_block(token_dim, token_dim, stride=1),
            ]
            self.conv_blocks = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        else:
            # Ablation path: average pool raw channels per GxG cell and linearly project.
            self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
            self.linear_proj = nn.Linear(in_channels, token_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, T, C_in, H, W).

        Returns:
            tokens: Region tokens of shape (B, T, G, G, token_dim).
        """
        batch_size, num_frames, channels, height, width = x.shape
        flat_frames = x.reshape(batch_size * num_frames, channels, height, width)
        if self.enabled:
            conv_features = self.conv_blocks(flat_frames)
            grid_tokens = self.pool(conv_features).permute(0, 2, 3, 1)  # (B*T, G, G, D)
        else:
            pooled_channels = self.pool(flat_frames).permute(0, 2, 3, 1)  # (B*T, G, G, C_in)
            grid_tokens = self.linear_proj(pooled_channels)
        return grid_tokens.reshape(batch_size, num_frames, self.grid_size, self.grid_size, self.token_dim)

