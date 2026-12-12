import torch
import torch.nn as nn

from src.features import NUM_REGION_FEATURES
from src.models.cnn_stem import RegionCNNStem
from src.models.temporal import TemporalAggregator
from src.models.vit import FactorizedSpaceTimeViT


class HybridStampedeModel(nn.Module):
    def __init__(
        self,
        in_channels=4,
        num_region_features=NUM_REGION_FEATURES,
        grid_size=7,
        token_dim=128,
        vit_depth=4,
        vit_heads=4,
        temporal_mode="lstm",
        fusion_mode="concat",
        num_classes=2,
        dropout=0.1,
        drop_path_rate=0.1,
        use_cnn_stem=True,
        use_vit=True,
        use_temporal=True,
        use_feature_branch=True,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.token_dim = token_dim
        self.fusion_mode = fusion_mode
        self.use_feature_branch = use_feature_branch
        self.num_classes = num_classes

        self.cnn_stem = RegionCNNStem(
            in_channels=in_channels,
            token_dim=token_dim,
            grid_size=grid_size,
            enabled=use_cnn_stem,
        )
        self.vit = FactorizedSpaceTimeViT(
            dim=token_dim,
            depth=vit_depth,
            num_heads=vit_heads,
            grid_size=grid_size,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
            enabled=use_vit,
        )

        if use_feature_branch:
            self.feature_mlp = nn.Sequential(
                nn.Linear(num_region_features, token_dim),
                nn.LayerNorm(token_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(token_dim, token_dim),
                nn.LayerNorm(token_dim),
                nn.GELU(),
            )
            if fusion_mode == "concat":
                self.fusion_proj = nn.Sequential(
                    nn.Linear(token_dim * 2, token_dim),
                    nn.LayerNorm(token_dim),
                    nn.GELU(),
                )
            elif fusion_mode == "cross_attn":
                self.cross_attn = nn.MultiheadAttention(
                    embed_dim=token_dim,
                    num_heads=vit_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                self.fusion_norm = nn.LayerNorm(token_dim)
            else:
                raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        self.temporal = TemporalAggregator(
            dim=token_dim,
            mode=temporal_mode,
            dropout=dropout,
            enabled=use_temporal,
        )

        # predicts risk per 7x7 grid cell
        self.region_head = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim // 2, 1),
        )

        # predicts overall clip class using mean + max over cells
        self.clip_head = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, num_classes),
        )

    def forward(self, visual_inputs, region_features, return_clustering_maps=False):
        tokens = self.cnn_stem(visual_inputs)
        tokens, cluster_map = self.vit(tokens, return_clustering_maps=return_clustering_maps)

        if self.use_feature_branch:
            feature_embeddings = self.feature_mlp(region_features)
            if self.fusion_mode == "concat":
                tokens = self.fusion_proj(torch.cat([tokens, feature_embeddings], dim=-1))
            else:
                batch_size, num_frames, grid_rows, grid_cols, embed_dim = tokens.shape
                query_tokens = tokens.reshape(batch_size * num_frames, grid_rows * grid_cols, embed_dim)
                feature_kv = feature_embeddings.reshape(batch_size * num_frames, grid_rows * grid_cols, embed_dim)
                attn_out, _ = self.cross_attn(query_tokens, feature_kv, feature_kv, need_weights=False)
                tokens = self.fusion_norm(query_tokens + attn_out).reshape(
                    batch_size, num_frames, grid_rows, grid_cols, embed_dim
                )

        aggregated = self.temporal(tokens)

        region_logits = self.region_head(aggregated).squeeze(-1)
        region_probs = torch.sigmoid(region_logits)

        batch_size, grid_rows, grid_cols, embed_dim = aggregated.shape
        flat_regions = aggregated.reshape(batch_size, grid_rows * grid_cols, embed_dim)
        mean_pool = flat_regions.mean(dim=1)
        max_pool = flat_regions.max(dim=1).values
        clip_rep = torch.cat([mean_pool, max_pool], dim=-1)
        clip_logits = self.clip_head(clip_rep)

        outputs = {
            "clip_logits": clip_logits,
            "region_logits": region_logits,
            "region_probs": region_probs,
        }
        if cluster_map is not None:
            outputs["cluster_attn_map"] = cluster_map
        return outputs
