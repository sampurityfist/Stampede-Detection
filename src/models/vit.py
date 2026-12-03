"""From-scratch Small Vision Transformer with factorized spatial-temporal attention."""
from __future__ import annotations

import torch
import torch.nn as nn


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
        b, t, n, d = x.shape

        # 1. Spatial self-attention: dynamic soft clustering across N = G*G regions per frame
        xs = x.reshape(b * t, n, d)
        xs_norm = self.norm_spatial(xs)
        xs_attn, spatial_weights = self.attn_spatial(
            xs_norm, xs_norm, xs_norm, need_weights=return_attn_weights, average_attn_weights=True
        )
        x = x + self.drop_path(xs_attn.reshape(b, t, n, d))

        # 2. Temporal self-attention across T frames per region
        xt = x.permute(0, 2, 1, 3).reshape(b * n, t, d)
        xt_norm = self.norm_temporal(xt)
        xt_attn, _ = self.attn_temporal(xt_norm, xt_norm, xt_norm, need_weights=False)
        xt_out = xt_attn.reshape(b, n, t, d).permute(0, 2, 1, 3)
        x = x + self.drop_path(xt_out)

        # 3. Feed-forward network
        x = x + self.drop_path(self.mlp(self.norm_mlp(x)))

        cluster_attn_map = spatial_weights.reshape(b, t, n, n) if return_attn_weights and spatial_weights is not None else None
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

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, max(depth, 1))]
        self.blocks = nn.ModuleList(
            [
                FactorizedSpaceTimeBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, tokens: torch.Tensor, return_clustering_maps: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Process region tokens of shape (B, T, G, G, D) -> (B, T, G, G, D) with soft clustering."""
        b, t, g1, g2, d = tokens.shape
        x = tokens.reshape(b, t, g1 * g2, d)
        if not self.enabled:
            return self.norm(x).reshape(b, t, g1, g2, d), None

        t_pos = self.temporal_pos_embed[:, :t, :, :]
        x = self.pos_drop(x + self.spatial_pos_embed + t_pos)
        last_cluster_map = None
        for i, blk in enumerate(self.blocks):
            need_map = return_clustering_maps and (i == len(self.blocks) - 1)
            x, cluster_map = blk(x, return_attn_weights=need_map)
            if cluster_map is not None:
                last_cluster_map = cluster_map

        x = self.norm(x)
        return x.reshape(b, t, g1, g2, d), last_cluster_map

