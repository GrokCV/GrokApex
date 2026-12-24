"""Apex-Anchored Query Initialization (AQI), Section 3.3 and Figure 3(a)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dense_supervision.model import _Head
from ..geometry.geometry import safe_normalize


class DenseApexRayProposalHead(nn.Module):
    """Predict apex heatmap, sub-cell offset and two initial ray directions at stride four."""

    def __init__(self, channels: int = 256, eps: float = 1e-6):
        super().__init__()
        if int(channels) != 256:
            raise ValueError("DenseApexRayProposalHead expects the 256-channel HybridEncoder P3")
        self.eps = float(eps)
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.heatmap_head = _Head(1)
        self.offset_head = _Head(2)
        self.ray_head = _Head(4)
        nn.init.constant_(self.heatmap_head.out.bias, -2.19)

    def forward(self, feature: torch.Tensor) -> dict[str, torch.Tensor]:
        dense = self.upsample(feature)
        heatmap = self.heatmap_head(dense)
        offset = self.offset_head(dense)
        raw_rays = self.ray_head(dense)
        rays = safe_normalize(
            raw_rays.reshape(raw_rays.shape[0], 2, 2, *raw_rays.shape[2:])
            .permute(0, 1, 3, 4, 2),
            self.eps,
        ).permute(0, 1, 4, 2, 3).reshape(raw_rays.shape[0], 4, *raw_rays.shape[2:])
        return {
            "pred_heatmap": heatmap,
            "pred_offset": offset,
            "pred_rays": rays,
            "feature": dense,
            "feature_size": torch.tensor(dense.shape[-2:], device=dense.device),
        }


def initialize_apex_anchored_queries(
    outputs: dict[str, torch.Tensor],
    query_projection: nn.Module,
    num_queries: int = 300,
    candidate_content_detach: bool = True,
) -> dict[str, torch.Tensor]:
    """Run CenterNet local NMS/top-k and sample query content at each apex."""

    logits = outputs["pred_heatmap"]
    offsets = outputs["pred_offset"]
    rays = outputs["pred_rays"]
    feature = outputs["feature"]
    probabilities = logits.sigmoid()
    pooled = F.max_pool2d(probabilities, 3, stride=1, padding=1)
    scores_map = probabilities * pooled.eq(probabilities).to(probabilities.dtype)
    batch, _, height, width = scores_map.shape
    count = min(int(num_queries), height * width)
    scores, indices = torch.topk(scores_map.flatten(1), count, dim=1)
    ys, xs = torch.div(indices, width, rounding_mode="floor"), indices % width
    cell = torch.stack((xs, ys), dim=-1)
    sampled_offset = offsets.permute(0, 2, 3, 1).reshape(batch, -1, 2).gather(
        1, indices[..., None].expand(-1, -1, 2)
    )
    apex = torch.stack(
        ((cell[..., 0].to(sampled_offset.dtype) + sampled_offset[..., 0]) / max(width, 1),
         (cell[..., 1].to(sampled_offset.dtype) + sampled_offset[..., 1]) / max(height, 1)),
        dim=-1,
    ).clamp(0.0, 1.0)
    sampled_rays = rays.permute(0, 2, 3, 1).reshape(batch, -1, 4).gather(
        1, indices[..., None].expand(-1, -1, 4)
    ).reshape(batch, count, 2, 2)
    sampled_rays = safe_normalize(sampled_rays)

    # grid_sample performs the required bilinear feature lookup.  Native mode
    # follows D-FINE's detached encoder-content convention by default; callers
    # can opt back into candidate-content gradients for diagnostics.
    grid = apex.mul(2.0).sub(1.0).unsqueeze(2)
    sampled_feature = F.grid_sample(
        feature, grid, mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(-1).transpose(1, 2)
    if candidate_content_detach:
        sampled_feature = sampled_feature.detach()
    query = query_projection(sampled_feature)
    return {
        "scores": scores,
        "indices": indices,
        "apex": apex,
        "rays": sampled_rays,
        "query": query,
    }


def select_fixed_candidates(
    outputs: dict[str, torch.Tensor],
    query_projection: nn.Module,
    num_queries: int = 300,
    candidate_content_detach: bool = True,
) -> dict[str, torch.Tensor]:
    """E1: replace predicted candidates by a fixed 20-by-15 V grid.

    Keep the dense feature, projection and auxiliary dense supervision common
    to the baseline. Neither the heatmap, offset nor arm predictions select or
    move these references. Scores are diagnostic placeholders, not rankings.
    """
    if int(num_queries) != 300:
        raise ValueError("fixed V references require 300 queries (20 columns x 15 rows)")
    feature = outputs["feature"]
    batch = feature.shape[0]
    xs = (torch.arange(20, device=feature.device, dtype=feature.dtype) + 0.5) / 20
    ys = (torch.arange(15, device=feature.device, dtype=feature.dtype) + 0.5) / 15
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    apex = torch.stack((xx, yy), dim=-1).reshape(1, 300, 2).expand(batch, -1, -1)
    component = math.sqrt(0.5)
    rays = feature.new_tensor([[-component, component], [component, component]])
    rays = rays.reshape(1, 1, 2, 2).expand(batch, 300, -1, -1)
    sampled_feature = F.grid_sample(
        feature, apex.mul(2.0).sub(1.0).unsqueeze(2),
        mode="bilinear", padding_mode="border", align_corners=False,
    ).squeeze(-1).transpose(1, 2)
    if candidate_content_detach:
        sampled_feature = sampled_feature.detach()
    return {
        "scores": feature.new_ones(batch, 300),
        "indices": torch.full((batch, 300), -1, device=feature.device, dtype=torch.long),
        "apex": apex,
        "rays": rays,
        "query": query_projection(sampled_feature),
    }


def select_proposal_free_candidates(
    query_embedding: nn.Embedding,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    num_queries: int = 300,
) -> dict[str, torch.Tensor]:
    """C3: fixed V references paired with learned, image-independent queries."""
    if int(num_queries) != 300 or query_embedding.num_embeddings != 300:
        raise ValueError("proposal-free references require exactly 300 queries")
    if query_embedding.embedding_dim <= 0:
        raise ValueError("query embedding dimension must be positive")
    xs = (torch.arange(20, device=device, dtype=dtype) + 0.5) / 20
    ys = (torch.arange(15, device=device, dtype=dtype) + 0.5) / 15
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    apex = torch.stack((xx, yy), dim=-1).reshape(1, 300, 2).expand(batch_size, -1, -1)
    component = math.sqrt(0.5)
    rays = torch.tensor(
        [[-component, component], [component, component]], device=device, dtype=dtype
    ).reshape(1, 1, 2, 2).expand(batch_size, 300, -1, -1)
    query = query_embedding.weight.to(dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1)
    return {
        "scores": torch.ones(batch_size, 300, device=device, dtype=dtype),
        "apex": apex,
        "rays": rays,
        "query": query,
    }
