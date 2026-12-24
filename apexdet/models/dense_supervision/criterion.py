"""CenterNet modified focal + masked offset/arm regression losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from ..geometry.geometry import safe_normalize, unordered_ray_distance
from .targets import generate_dense_targets
from ..geometry.supervision import has_regions, inside_ignored


@register()
class DenseCenterVCriterion(nn.Module):
    def __init__(self, heatmap_weight=1.0, offset_weight=1.0, arm_weight=2.0,
                 min_overlap=0.7, image_size=(640, 640), radius_mode="box", r_fixed=None):
        super().__init__()
        self.heatmap_weight, self.offset_weight, self.arm_weight = heatmap_weight, offset_weight, arm_weight
        self.min_overlap, self.image_size = min_overlap, tuple(image_size)
        if radius_mode not in {"box", "fixed"}:
            raise ValueError("radius_mode must be 'box' or 'fixed'")
        if radius_mode == "fixed" and (r_fixed is None or int(r_fixed) < 0):
            raise ValueError("fixed radius_mode requires a non-negative r_fixed")
        self.radius_mode = radius_mode
        self.r_fixed = None if r_fixed is None else int(r_fixed)

    @staticmethod
    def modified_focal(logits, gt, ignore=None):
        # Keep the focal arithmetic in fp32 under CUDA AMP.  In fp16,
        # ``1 - 1e-4`` rounds to exactly 1.0, so a saturated prediction can
        # produce log(0) and then 0 * inf -> NaN.  The full 160x160 negative
        # map can also overflow fp16 during the reduction.  Casting here
        # preserves the loss definition while making the reduction finite.
        logits = logits.float()
        gt = gt.float()
        pred = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
        pos = gt.eq(1).to(pred.dtype)
        neg = (1 - gt).pow(4)
        pos_loss = -(pred.log()) * (1 - pred).pow(2) * pos
        neg_loss = -((1 - pred).log()) * pred.pow(2) * neg * (1 - pos)
        if ignore is not None:
            neg_loss = neg_loss.masked_fill(ignore, 0)
        num_pos = pos.sum().clamp_min(1.0)
        return (pos_loss.sum() + neg_loss.sum()) / num_pos

    def forward(self, outputs, targets, **kwargs):
        size = outputs["pred_heatmap"].shape[-2:]
        dense_targets = generate_dense_targets(
            targets,
            size,
            self.image_size,
            self.min_overlap,
            radius_mode=self.radius_mode,
            r_fixed=self.r_fixed,
        )
        heatmap_gt = dense_targets["heatmap"].to(outputs["pred_heatmap"].dtype)
        ignore = None
        if has_regions(targets):
            h, w = size
            y, x = torch.meshgrid(torch.arange(h, device=heatmap_gt.device),
                                  torch.arange(w, device=heatmap_gt.device), indexing="ij")
            grid = torch.stack(((x + 0.5) / w, (y + 0.5) / h), dim=-1)
            ignore = torch.stack([inside_ignored(grid, t) for t in targets])[:, None]
        hm = self.modified_focal(outputs["pred_heatmap"], heatmap_gt, ignore)
        mask = dense_targets["offset_mask"].to(torch.float32)
        denom = mask.sum().clamp_min(1.0)
        pred_off = outputs["pred_offset"].float()
        off_gt = dense_targets["offset"].float()
        off = (F.l1_loss(pred_off, off_gt, reduction="none") * mask).sum() / denom
        arm_mask = dense_targets["arm_mask"].to(torch.float32)
        pred_arm = outputs["pred_rays"].float().permute(0, 2, 3, 1).reshape(-1, 2, 2)
        gt_arm = dense_targets["rays"].float().permute(0, 2, 3, 1).reshape(-1, 2, 2)
        valid = arm_mask.permute(0, 2, 3, 1).reshape(-1).bool()
        if valid.any():
            arm_dist, _ = unordered_ray_distance(pred_arm[valid], gt_arm[valid])
            arm = arm_dist.sum() / arm_mask.sum().clamp_min(1.0)
        else:
            # Keep the zero branch connected to the prediction graph without
            # reducing a potentially large fp16 tensor.  The latter can
            # overflow to inf even though the final loss is multiplied by 0.
            arm = outputs["pred_rays"].float().sum() * 0.0
        return {"loss_heatmap": hm * self.heatmap_weight,
                "loss_offset": off * self.offset_weight,
                "loss_arms": arm * self.arm_weight}
