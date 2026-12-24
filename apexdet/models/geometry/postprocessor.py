"""Inference postprocessor exposing Apex–Ray geometry rather than HBB results."""

from __future__ import annotations

import torch
import torch.nn as nn

from ...core import register
from .geometry import arm_diagnostics, safe_normalize


@register()
class ApexRayPostProcessor(nn.Module):
    __share__ = ["num_classes", "use_focal_loss", "num_top_queries"]

    def __init__(self, num_classes=1, use_focal_loss=True, num_top_queries=100):
        super().__init__()
        self.num_classes = int(num_classes)
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = int(num_top_queries)

    def forward(self, outputs, original_sizes: torch.Tensor):
        logits = outputs["pred_logits"]
        if self.use_focal_loss:
            probabilities = logits.sigmoid()
            top_count = min(self.num_top_queries, probabilities.shape[1] * probabilities.shape[2])
            scores, flattened = torch.topk(probabilities.flatten(1), top_count, dim=1)
            labels = flattened % self.num_classes
            query_indices = flattened // self.num_classes
        else:
            probabilities = logits.softmax(-1)
            scores, labels = probabilities.max(-1)
            top_count = min(self.num_top_queries, scores.shape[1])
            scores, query_indices = torch.topk(scores, top_count, dim=1)
            labels = labels.gather(1, query_indices)

        apex = outputs["pred_apex"].gather(
            1, query_indices.unsqueeze(-1).expand(-1, -1, 2)
        )
        rays = outputs["pred_rays"].gather(
            1, query_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 2, 2)
        )
        rays = safe_normalize(rays)
        apex_pixels = apex * original_sizes[:, None, :].to(apex.dtype)
        diagnostics = arm_diagnostics(rays)
        return [
            {
                "scores": score,
                "labels": label,
                "apex": image_apex,
                "rays": image_arms,
                "opening": opening,
                "heading": heading,
                "heading_valid": heading_valid,
            }
            for score, label, image_apex, image_arms, opening, heading, heading_valid in zip(
                scores,
                labels,
                apex_pixels,
                rays,
                diagnostics["opening"],
                diagnostics["heading"],
                diagnostics["heading_valid"],
            )
        ]
