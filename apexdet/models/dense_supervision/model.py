"""Dense CenterV network: HGNetv2-B0 + HybridEncoder + stride-4 heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...core import register
from ..geometry.geometry import safe_normalize


class _Head(nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True))
        self.out = nn.Conv2d(256, out_channels, 1)

    def forward(self, x):
        return self.out(self.body(x))


@register()
class DenseCenterV(nn.Module):
    """Dense moving-apex detector with no decoder/query/matching path."""

    __inject__ = ["backbone", "encoder"]

    def __init__(self, backbone: nn.Module, encoder: nn.Module, eps: float = 1e-6):
        super().__init__()
        self.backbone, self.encoder, self.eps = backbone, encoder, eps
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )
        self.heatmap_head = _Head(1)
        self.offset_head = _Head(2)
        self.ray_head = _Head(4)
        nn.init.constant_(self.heatmap_head.out.bias, -2.19)

    def forward(self, x, targets=None):
        features = self.encoder(self.backbone(x))
        fused_p3 = features[0]
        dense = self.upsample(fused_p3)
        heatmap = self.heatmap_head(dense)
        offset = self.offset_head(dense)
        arm_raw = self.ray_head(dense)
        rays = safe_normalize(arm_raw.reshape(arm_raw.shape[0], 2, 2, *arm_raw.shape[2:]).permute(0, 1, 3, 4, 2), self.eps)
        rays = rays.permute(0, 1, 4, 2, 3).reshape(arm_raw.shape[0], 4, *arm_raw.shape[2:])
        return {"pred_heatmap": heatmap, "pred_offset": offset, "pred_rays": rays,
                "feature_size": torch.tensor(dense.shape[-2:], device=dense.device)}
