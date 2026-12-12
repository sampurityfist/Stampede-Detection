import torch.nn as nn


def _make_conv_gn_gelu_block(in_channels, out_channels, stride):
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
        nn.GELU(),
    ]


class RegionCNNStem(nn.Module):
    def __init__(self, in_channels=4, token_dim=128, grid_size=7, enabled=True):
        super().__init__()
        self.in_channels = in_channels
        self.token_dim = token_dim
        self.grid_size = grid_size
        self.enabled = enabled

        if enabled:
            c1 = max(token_dim // 4, 16)
            c2 = max(token_dim // 2, 32)
            # keep layer order same so saved checkpoints still load
            layers = [
                *_make_conv_gn_gelu_block(in_channels, c1, stride=2),
                *_make_conv_gn_gelu_block(c1, c2, stride=2),
                *_make_conv_gn_gelu_block(c2, token_dim, stride=2),
                *_make_conv_gn_gelu_block(token_dim, token_dim, stride=1),
            ]
            self.conv_blocks = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        else:
            self.pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
            self.linear_proj = nn.Linear(in_channels, token_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        batch_size, num_frames, channels, height, width = x.shape
        flat_frames = x.reshape(batch_size * num_frames, channels, height, width)
        if self.enabled:
            conv_features = self.conv_blocks(flat_frames)
            grid_tokens = self.pool(conv_features).permute(0, 2, 3, 1)
        else:
            pooled = self.pool(flat_frames).permute(0, 2, 3, 1)
            grid_tokens = self.linear_proj(pooled)
        return grid_tokens.reshape(batch_size, num_frames, self.grid_size, self.grid_size, self.token_dim)
