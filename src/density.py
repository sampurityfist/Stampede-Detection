import cv2
import numpy as np
import torch
import torch.nn as nn

DENSITY_SCALE = 100.0


class ScratchDensityRegressor(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        c = base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c, c * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c * 2),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c * 2, c * 2, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, c * 2),
            nn.GELU(),
            nn.Conv2d(c * 2, c, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, c),
            nn.GELU(),
        )
        self.head_conv = nn.Conv2d(c, 1, kernel_size=1)
        self.act = nn.Softplus(beta=5.0)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if self.head_conv.bias is not None:
            nn.init.constant_(self.head_conv.bias, 0.2)

    def forward(self, x):
        features = self.encoder(x)
        scaled_map = self.act(self.head_conv(features))
        return scaled_map / DENSITY_SCALE


def evaluate_density_regressor(model, loader, device):
    model.eval()
    abs_errors = []
    sq_errors = []
    with torch.no_grad():
        for imgs, _, gt_counts in loader:
            pred_counts = model(imgs.to(device)).sum(dim=(1, 2, 3)).cpu().numpy()
            diff = pred_counts - gt_counts.numpy().astype(np.float64)
            abs_errors.extend(np.abs(diff).tolist())
            sq_errors.extend((diff * diff).tolist())

    mae = float(np.mean(abs_errors)) if abs_errors else 0.0
    mse = float(np.mean(sq_errors)) if sq_errors else 0.0
    return {"MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(float(np.sqrt(mse)), 4)}


@torch.no_grad()
def infer_video_density_maps(model, frames_bgr_or_rgb, out_size=(84, 84), batch_size=32, device=None):
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    num_frames = len(frames_bgr_or_rgb)
    out_h, out_w = out_size
    results = np.zeros((num_frames, out_h, out_w), dtype=np.float32)

    for start in range(0, num_frames, batch_size):
        batch_frames = frames_bgr_or_rgb[start : start + batch_size]
        tensors = []
        for frame in batch_frames:
            if frame.ndim == 2:
                rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
            tensors.append(resized.transpose(2, 0, 1))

        batch_tensor = torch.from_numpy(np.stack(tensors, axis=0)).float().to(device) / 255.0
        preds = model(batch_tensor).squeeze(1).cpu().numpy()
        for offset, dmap in enumerate(preds):
            count_before = float(dmap.sum())
            upsampled = cv2.resize(dmap, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            upsampled_sum = float(upsampled.sum())
            # keep the total head count the same after resizing
            if upsampled_sum > 1e-6:
                upsampled *= count_before / upsampled_sum
            results[start + offset] = upsampled
    return results
