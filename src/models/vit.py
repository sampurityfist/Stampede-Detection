"""From-scratch Small Vision Transformer with factorized spatial-temporal attention."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic Depth (DropPath) per sample for regularizing from-scratch ViT on small datasets."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        binary_mask = torch.floor(random_tensor)
        return x.div(keep_prob) * binary_mask


class FactorizedSpaceTimeBlock(nn.Module):
    """Divided Space-Time Attention block with dynamic regional clustering.
    
    Attention-as-Clustering Principle:
    Multi-Head Spatial Self-Attention computes soft, continuous cluster assignments
    across the N = G*G spatial regions. Regions with correlated motion dynamics
    and high density naturally group via high mutual attention weights, replacing
    rigid discrete clustering (such as K-means) with learned, differentiable groupings.
    Temporal self-attention subsequently models dynamic cluster evolution across T frames.
    """

    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_spatial = nn.LayerNorm(dim)
        self.attn_spatial = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_temporal = nn.LayerNorm(dim)
        self.attn_temporal = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_mlp = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, return_attn_weights: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply factorized spatial (dynamic regional clustering) then temporal attention on (B, T, N, D)."""
        batch_size, num_frames, num_regions, embed_dim = x.shape

        # Spatial self-attention: soft dynamic clustering across N = G*G regions per frame.
        spatial_tokens = x.reshape(batch_size * num_frames, num_regions, embed_dim)
        spatial_norm = self.norm_spatial(spatial_tokens)
        spatial_attn, spatial_weights = self.attn_spatial(
            spatial_norm,
            spatial_norm,
            spatial_norm,
            need_weights=return_attn_weights,
            average_attn_weights=True,
        )
        x = x + self.drop_path(spatial_attn.reshape(batch_size, num_frames, num_regions, embed_dim))

        # Temporal self-attention across T frames independently per region.
        temporal_tokens = x.permute(0, 2, 1, 3).reshape(batch_size * num_regions, num_frames, embed_dim)
        temporal_norm = self.norm_temporal(temporal_tokens)
        temporal_attn, _ = self.attn_temporal(temporal_norm, temporal_norm, temporal_norm, need_weights=False)
        temporal_out = temporal_attn.reshape(batch_size, num_regions, num_frames, embed_dim).permute(0, 2, 1, 3)
        x = x + self.drop_path(temporal_out)

        x = x + self.drop_path(self.mlp(self.norm_mlp(x)))

        cluster_attn_map = (
            spatial_weights.reshape(batch_size, num_frames, num_regions, num_regions)
            if return_attn_weights and spatial_weights is not None
            else None
        )
        return x, cluster_attn_map


class FactorizedSpaceTimeViT(nn.Module):
    """Small ViT with learned spatial & temporal positional embeddings and attention-based clustering."""

    def __init__(
        self,
        dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        grid_size: int = 7,
        max_frames: int = 32,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.grid_size = grid_size
        self.num_regions = grid_size * grid_size
        self.enabled = enabled

        self.spatial_pos_embed = nn.Parameter(torch.zeros(1, 1, self.num_regions, dim))
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, max_frames, 1, dim))
        self.pos_drop = nn.Dropout(p=dropout)

        drop_path_rates = [rate.item() for rate in torch.linspace(0, drop_path_rate, max(depth, 1))]
        self.blocks = nn.ModuleList(
            [
                FactorizedSpaceTimeBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=drop_path_rates[layer_idx],
                )
                for layer_idx in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _get_temporal_pos_embed(self, num_frames: int) -> torch.Tensor:
        max_cached_frames = self.temporal_pos_embed.shape[1]
        if num_frames <= max_cached_frames:
            return self.temporal_pos_embed[:, :num_frames, :, :]
        # Interpolate learned temporal embeddings when a clip exceeds max_frames.
        return (
            F.interpolate(
                self.temporal_pos_embed.squeeze(2).permute(0, 2, 1),
                size=num_frames,
                mode="linear",
                align_corners=False,
            )
            .permute(0, 2, 1)
            .unsqueeze(2)
        )

    def forward(self, tokens: torch.Tensor, return_clustering_maps: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Process region tokens of shape (B, T, G, G, D) -> (B, T, G, G, D) with soft clustering."""
        batch_size, num_frames, grid_rows, grid_cols, embed_dim = tokens.shape
        x = tokens.reshape(batch_size, num_frames, grid_rows * grid_cols, embed_dim)
        if not self.enabled:
            return self.norm(x).reshape(batch_size, num_frames, grid_rows, grid_cols, embed_dim), None

        temporal_pos = self._get_temporal_pos_embed(num_frames)
        x = self.pos_drop(x + self.spatial_pos_embed + temporal_pos)

        last_cluster_map = None
        last_block_idx = len(self.blocks) - 1
        for block_idx, block in enumerate(self.blocks):
            collect_map = return_clustering_maps and (block_idx == last_block_idx)
            x, cluster_map = block(x, return_attn_weights=collect_map)
            if cluster_map is not None:
                last_cluster_map = cluster_map

        x = self.norm(x)
        return x.reshape(batch_size, num_frames, grid_rows, grid_cols, embed_dim), last_cluster_map

