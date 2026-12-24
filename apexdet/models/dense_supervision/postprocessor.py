"""Dense CenterV local-max/top-k decoding and original-size restoration."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...core import register
from ..geometry.geometry import arm_diagnostics, safe_normalize
from .targets import decode_grid_coordinates


@register()
class DenseCenterVPostProcessor(nn.Module):
    def __init__(self, max_predictions=100, num_top_queries=None):
        super().__init__()
        self.max_predictions = int(max_predictions if num_top_queries is None else num_top_queries)

    @staticmethod
    def local_nms(scores, kernel=3):
        pooled = torch.nn.functional.max_pool2d(scores, kernel, stride=1, padding=kernel // 2)
        return scores * (pooled.eq(scores)).to(scores.dtype)

    def forward(self, outputs, original_sizes):
        logits, offsets, rays = outputs["pred_heatmap"], outputs["pred_offset"], outputs["pred_rays"]
        probs = self.local_nms(logits.sigmoid())
        b, _, h, w = probs.shape
        k = min(self.max_predictions, h * w)
        scores, inds = torch.topk(probs.flatten(1), k, dim=1)
        ys, xs = torch.div(inds, w, rounding_mode="floor"), inds % w
        gather_off = offsets.permute(0, 2, 3, 1).reshape(b, -1, 2).gather(1, inds[..., None].expand(-1, -1, 2))
        cell = torch.stack((xs, ys), dim=-1)
        apex_norm = decode_grid_coordinates(cell, gather_off, (h, w))
        gather_arm = rays.permute(0, 2, 3, 1).reshape(b, -1, 4).gather(1, inds[..., None].expand(-1, -1, 4)).reshape(b, k, 2, 2)
        gather_arm = safe_normalize(gather_arm)
        sizes = original_sizes.to(apex_norm.dtype)
        apex_px = apex_norm * sizes[:, None, :]
        diag = arm_diagnostics(gather_arm)
        return [{"scores": s, "labels": torch.zeros_like(s, dtype=torch.int64), "apex": a,
                 "rays": ar, "opening": op, "heading": hd, "heading_valid": hv}
                for s, a, ar, op, hd, hv in zip(scores, apex_px, gather_arm,
                                                 diag["opening"], diag["heading"], diag["heading_valid"])]
