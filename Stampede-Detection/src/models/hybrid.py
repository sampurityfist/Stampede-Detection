"""From-scratch Hybrid Spatio-Temporal Stampede Detection Model."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.features import NUM_REGION_FEATURES
from src.models.cnn_stem import RegionCNNStem
from src.models.temporal import TemporalAggregator
from src.models.vit import FactorizedSpaceTimeViT


class HybridStampedeModel(nn.Module):
    """From-scratch Hybrid CNN-ViT-Temporal + Physics Feature Branch architecture.

    Components:
      1. CNN stem: 3-4 conv blocks (GroupNorm, GELU) -> GxG region tokens (dim D).
      2. Small ViT (randomly initialized): factorized spatial + temporal self-attention.
      3. Feature branch: MLP over 12 per-region crowd dynamics scalars, fused with ViT
         tokens via concatenation or cross-attention.
      4. Temporal module: LSTM or temporal attention over per-frame fused tokens.
      5. Heads:
         (a) clip-level risk classification head (binary or 4-class weak secondary task)
         (b) GxG per-region risk score map used for spatial anomaly heatmap overlays.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_region_features: int = NUM_REGION_FEATURES,
        grid_size: int = 7,
        token_dim: int = 128,
        vit_depth: int = 4,
        vit_heads: int = 4,
        temporal_mode: str = "lstm",
        fusion_mode: str = "concat",
        num_classes: int = 2,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
        use_cnn_stem: bool = True,
        use_vit: bool = True,
        use_temporal: bool = True,
        use_feature_branch: bool = True,
    ) -> None:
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

        # Head (b): GxG per-region risk logit head
        self.region_head = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim // 2, 1),
        )

        # Head (a): Clip-level risk class head (combines global pooled + max region token)
        self.clip_head = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, num_classes),
        )

    def forward(
        self,
        visual_inputs: torch.Tensor,
        region_features: torch.Tensor,
        return_clustering_maps: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass of the Hybrid Stampede Detection model.

        Args:
            visual_inputs: Tensor of shape (B, T, C_in, H, W) containing per-frame optical
                flow channels and density map.
            region_features: Tensor of shape (B, T, G, G, 12) containing extracted per-region
                spatio-temporal motion and density features (or global baseline features).
            return_clustering_maps: Whether to return ViT spatial self-attention clustering maps.

        Returns:
            dict with:
              'clip_logits': (B, num_classes)
              'region_logits': (B, G, G)
              'region_probs': (B, G, G) sigmoid probabilities for heatmap visualization
              'cluster_attn_map': (B, T, G*G, G*G) soft dynamic clustering correlation map (if requested)
        """
        tokens = self.cnn_stem(visual_inputs)  # (B, T, G, G, D)
        tokens, cluster_map = self.vit(tokens, return_clustering_maps=return_clustering_maps)

        if self.use_feature_branch:
            feature_embeddings = self.feature_mlp(region_features)  # (B, T, G, G, D)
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

        aggregated_regions = self.temporal(tokens)  # (B, G, G, D)

        region_logits = self.region_head(aggregated_regions).squeeze(-1)  # (B, G, G)
        region_probs = torch.sigmoid(region_logits)

        batch_size, grid_rows, grid_cols, embed_dim = aggregated_regions.shape
        flattened_regions = aggregated_regions.reshape(batch_size, grid_rows * grid_cols, embed_dim)
        mean_pool = flattened_regions.mean(dim=1)
        max_pool = flattened_regions.max(dim=1).values
        clip_representation = torch.cat([mean_pool, max_pool], dim=-1)
        clip_logits = self.clip_head(clip_representation)

        outputs = {
            "clip_logits": clip_logits,
            "region_logits": region_logits,
            "region_probs": region_probs,
        }
        if cluster_map is not None:
            outputs["cluster_attn_map"] = cluster_map
        return outputs

