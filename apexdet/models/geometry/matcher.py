"""Hungarian matcher with apex and unordered directed arm costs."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ...core import register
from ..dfine.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from .geometry import pairwise_unordered_arm_cost
from .supervision import ray_mask


@register()
class WholeInstanceMatcher(nn.Module):
    __share__ = ["use_focal_loss"]

    def __init__(
        self,
        weight_dict,
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
        fallback_cost_bbox=5.0,
        fallback_cost_giou=2.0,
        apex_ray=False,
    ):
        super().__init__()
        self.cost_class = float(weight_dict.get("cost_class", 2.0))
        self.cost_apex = float(weight_dict.get("cost_apex", 5.0))
        self.cost_ray = float(weight_dict.get("cost_ray", 2.0))
        self.apex_ray = bool(apex_ray)
        self.cost_bbox = 0.0 if self.apex_ray else float(weight_dict.get("cost_bbox", 0.5))
        self.cost_giou = 0.0 if self.apex_ray else float(weight_dict.get("cost_giou", 0.25))
        self.fallback_cost_bbox = fallback_cost_bbox
        self.fallback_cost_giou = fallback_cost_giou
        self.use_focal_loss, self.alpha, self.gamma = use_focal_loss, alpha, gamma

    def _classification_cost(self, logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        if self.use_focal_loss:
            probability = logits.sigmoid()[:, target_ids]
            negative = (1 - self.alpha) * probability.pow(self.gamma) * (
                -(1 - probability + 1e-8).log()
            )
            positive = self.alpha * (1 - probability).pow(self.gamma) * (
                -(probability + 1e-8).log()
            )
            return positive - negative
        return -logits.softmax(-1)[:, target_ids]

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets, return_topk=False):
        if return_topk:
            raise NotImplementedError("WholeInstanceMatcher does not implement one-to-many top-k matching")
        batch_size, num_queries = outputs["pred_logits"].shape[:2]
        sizes = [len(target["labels"]) for target in targets]
        total_targets = sum(sizes)
        if total_targets == 0:
            empty = [
                (
                    torch.zeros(0, dtype=torch.int64),
                    torch.zeros(0, dtype=torch.int64),
                )
                for _ in targets
            ]
            return {"indices": empty}

        logits = outputs["pred_logits"].flatten(0, 1)
        target_ids = torch.cat([target["labels"] for target in targets])
        classification = self._classification_cost(logits, target_ids)
        if "pred_apex" in outputs and "pred_rays" in outputs:
            if self.apex_ray:
                if any("boxes" in target for target in targets):
                    # Native mode is deliberately compatible with extra metadata,
                    # but never reads or scores it.
                    pass
            elif "pred_boxes" not in outputs or any("boxes" not in target for target in targets):
                raise RuntimeError(
                    "WholeInstanceMatcher requires boxes outside apex_ray; no box fallback is allowed"
                )
            target_apex = torch.cat([target["apex"] for target in targets])
            target_arms = torch.cat([target["rays"] for target in targets])
            apex = torch.cdist(outputs["pred_apex"].flatten(0, 1), target_apex, p=1)
            rays = pairwise_unordered_arm_cost(
                outputs["pred_rays"].flatten(0, 1), target_arms
            )
            valid = torch.cat([ray_mask(t) for t in targets]).to(rays.device)
            rays = rays.masked_fill(~valid[None, :], 0)
            cost = self.cost_class * classification + self.cost_apex * apex + self.cost_ray * rays
            if not self.apex_ray:
                boxes = outputs["pred_boxes"].flatten(0, 1)
                target_boxes = torch.cat([target["boxes"] for target in targets])
                bbox = torch.cdist(boxes, target_boxes, p=1)
                giou = -generalized_box_iou(
                    box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target_boxes)
                )
                cost = cost + self.cost_bbox * bbox + self.cost_giou * giou
        else:
            if self.apex_ray:
                raise RuntimeError("apex_ray matcher requires pred_apex and pred_rays")
            if "pred_boxes" not in outputs or any("boxes" not in target for target in targets):
                raise RuntimeError(
                    "WholeInstanceMatcher requires boxes outside apex_ray; no box fallback is allowed"
                )
            boxes = outputs["pred_boxes"].flatten(0, 1)
            target_boxes = torch.cat([target["boxes"] for target in targets])
            bbox = torch.cdist(boxes, target_boxes, p=1)
            giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(target_boxes)
            )
            cost = (
                self.cost_class * classification
                + self.fallback_cost_bbox * bbox
                + self.fallback_cost_giou * giou
            )

        cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6)
        cost = cost.view(batch_size, num_queries, total_targets).cpu()
        indices = []
        for batch_index, image_cost in enumerate(cost.split(sizes, dim=-1)):
            row, column = linear_sum_assignment(image_cost[batch_index])
            indices.append(
                (torch.as_tensor(row, dtype=torch.int64), torch.as_tensor(column, dtype=torch.int64))
            )
        return {"indices": indices}
