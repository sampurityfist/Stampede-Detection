import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        binary_mask = torch.floor(random_tensor)
        return x.div(keep_prob) * binary_mask


class FactorizedSpaceTimeBlock(nn.Module):
    def __init__(self, dim=128, num_heads=4, mlp_ratio=2.0, dropout=0.1, drop_path=0.1):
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

    def forward(self, x, return_attn_weights=False):
        batch_size, num_frames, num_regions, embed_dim = x.shape

        # spatial attention across the 7x7 grid cells in each frame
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

        # temporal attention across frames for each cell
        temporal_tokens = x.permute(0, 2, 1, 3).reshape(batch_size * num_regions, num_frames, embed_dim)
        temporal_norm = self.norm_temporal(temporal_tokens)
        temporal_attn, _ = self.attn_temporal(temporal_norm, temporal_norm, temporal_norm, need_weights=False)
        temporal_out = temporal_attn.reshape(batch_size, num_regions, num_frames, embed_dim).permute(0, 2, 1, 3)
        x = x + self.drop_path(temporal_out)

        x = x + self.drop_path(self.mlp(self.norm_mlp(x)))

        if return_attn_weights and spatial_weights is not None:
            cluster_attn_map = spatial_weights.reshape(batch_size, num_frames, num_regions, num_regions)
        else:
            cluster_attn_map = None
        return x, cluster_attn_map


class FactorizedSpaceTimeViT(nn.Module):
    def __init__(
        self,
        dim=128,
        depth=4,
        num_heads=4,
        grid_size=7,
        max_frames=32,
        mlp_ratio=2.0,
        dropout=0.1,
        drop_path_rate=0.1,
        enabled=True,
    ):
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
        blocks = []
        for i in range(depth):
            blocks.append(
                FactorizedSpaceTimeBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=drop_path_rates[i],
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(dim)
        self._init_weights()

    def _init_weights(self):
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

    def _get_temporal_pos_embed(self, num_frames):
        max_cached = self.temporal_pos_embed.shape[1]
        if num_frames <= max_cached:
            return self.temporal_pos_embed[:, :num_frames, :, :]
        # resize temporal embeddings if clip is longer than max_frames
        resized = F.interpolate(
            self.temporal_pos_embed.squeeze(2).permute(0, 2, 1),
            size=num_frames,
            mode="linear",
            align_corners=False,
        )
        return resized.permute(0, 2, 1).unsqueeze(2)

    def forward(self, tokens, return_clustering_maps=False):
        batch_size, num_frames, grid_rows, grid_cols, embed_dim = tokens.shape
        x = tokens.reshape(batch_size, num_frames, grid_rows * grid_cols, embed_dim)
        if not self.enabled:
            return self.norm(x).reshape(batch_size, num_frames, grid_rows, grid_cols, embed_dim), None

        temporal_pos = self._get_temporal_pos_embed(num_frames)
        x = self.pos_drop(x + self.spatial_pos_embed + temporal_pos)

        last_cluster_map = None
        last_idx = len(self.blocks) - 1
        for idx, block in enumerate(self.blocks):
            collect_map = return_clustering_maps and (idx == last_idx)
            x, cluster_map = block(x, return_attn_weights=collect_map)
            if cluster_map is not None:
                last_cluster_map = cluster_map

        x = self.norm(x)
        return x.reshape(batch_size, num_frames, grid_rows, grid_cols, embed_dim), last_cluster_map
