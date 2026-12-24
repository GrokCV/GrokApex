"""Fixed bins, integral decoding, and two-bin labels for Apex-DR v1."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TwoBinTargets:
    clipped: torch.Tensor
    left_index: torch.Tensor
    right_index: torch.Tensor
    left_weight: torch.Tensor
    right_weight: torch.Tensor
    unclipped: int
    left_clipped: int
    right_clipped: int


def make_apex_bin_centers(
    bins: int = 33,
    radius: float = 10.5,
    gamma: float = 2.0,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if bins < 3 or bins % 2 == 0:
        raise ValueError(f"bins must be an odd integer >= 3, got {bins}")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"radius must be finite and positive, got {radius}")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be finite and positive, got {gamma}")
    unit = torch.linspace(-1.0, 1.0, bins, dtype=dtype, device=device)
    centers = radius * torch.sign(unit) * unit.abs().pow(gamma)
    centers[bins // 2] = 0
    centers[0], centers[-1] = -radius, radius
    if not bool(torch.isfinite(centers).all()):
        raise ValueError("non-finite apex bin centers")
    if not bool(torch.all(centers[1:] > centers[:-1])):
        raise ValueError("apex bin centers must be strictly increasing")
    return centers


def distribution_integral(
    logits: torch.Tensor,
    centers: torch.Tensor,
    *,
    return_probabilities: bool = False,
):
    if logits.shape[-1] != centers.numel():
        raise ValueError(
            f"logit bins {logits.shape[-1]} != center count {centers.numel()}"
        )
    probabilities = F.softmax(logits.float(), dim=-1)
    delta = (probabilities * centers.to(probabilities)).sum(dim=-1)
    if return_probabilities:
        return delta, probabilities
    return delta


def two_bin_targets(values: torch.Tensor, centers: torch.Tensor) -> TwoBinTargets:
    if centers.ndim != 1 or centers.numel() < 2:
        raise ValueError("centers must be a one-dimensional tensor with >=2 entries")
    if not bool(torch.all(centers[1:] > centers[:-1])):
        raise ValueError("centers must be strictly increasing")
    centers = centers.to(device=values.device, dtype=values.dtype)
    lower, upper = centers[0], centers[-1]
    left_clipped_mask = values < lower
    right_clipped_mask = values > upper
    clipped = values.clamp(min=lower, max=upper)

    right_index = torch.searchsorted(centers.contiguous(), clipped.contiguous())
    right_index = right_index.clamp(0, centers.numel() - 1)
    exact = centers[right_index] == clipped
    left_index = (right_index - 1).clamp(0, centers.numel() - 1)
    left_index = torch.where(exact, right_index, left_index)
    left_center = centers[left_index]
    right_center = centers[right_index]
    span = right_center - left_center
    interpolated = span > 0
    safe_span = span.clamp_min(torch.finfo(values.dtype).eps)
    right_weight = torch.where(
        interpolated, (clipped - left_center) / safe_span, torch.zeros_like(clipped)
    )
    left_weight = torch.where(
        interpolated, (right_center - clipped) / safe_span, torch.ones_like(clipped)
    )
    left_weight = left_weight.clamp(0, 1)
    right_weight = right_weight.clamp(0, 1)
    return TwoBinTargets(
        clipped=clipped,
        left_index=left_index.long(),
        right_index=right_index.long(),
        left_weight=left_weight,
        right_weight=right_weight,
        unclipped=int((~left_clipped_mask & ~right_clipped_mask).sum().item()),
        left_clipped=int(left_clipped_mask.sum().item()),
        right_clipped=int(right_clipped_mask.sum().item()),
    )


def normalized_two_bin_dfl(
    logits: torch.Tensor,
    target_delta: torch.Tensor,
    centers: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    if logits.shape[:-1] != target_delta.shape:
        raise ValueError(
            f"logits/target shape mismatch: {logits.shape} vs {target_delta.shape}"
        )
    if logits.shape[-1] != centers.numel():
        raise ValueError("distribution logit width does not match centers")
    axis_targets = int(target_delta.numel())
    if axis_targets == 0:
        zero = logits.float().sum() * 0.0
        return zero, {
            "axis_targets": 0,
            "unclipped": 0,
            "left_clipped": 0,
            "right_clipped": 0,
            "clip_rate": 0.0,
            "normalized_entropy": 0.0,
            "top1_mass": 0.0,
            "top2_mass": 0.0,
        }
    labels = two_bin_targets(target_delta.float(), centers.float())
    log_probability = F.log_softmax(logits.float(), dim=-1)
    left = log_probability.gather(-1, labels.left_index.unsqueeze(-1)).squeeze(-1)
    right = log_probability.gather(-1, labels.right_index.unsqueeze(-1)).squeeze(-1)
    dfl = -(labels.left_weight * left + labels.right_weight * right)
    normalization = math.log(centers.numel())
    loss = dfl.mean() / normalization

    with torch.no_grad():
        probability = log_probability.exp()
        entropy = -(probability * log_probability).sum(-1) / normalization
        top2 = probability.topk(k=2, dim=-1).values
        clipped = labels.left_clipped + labels.right_clipped
        diagnostics = {
            "axis_targets": axis_targets,
            "unclipped": labels.unclipped,
            "left_clipped": labels.left_clipped,
            "right_clipped": labels.right_clipped,
            "clip_rate": clipped / axis_targets,
            "normalized_entropy": float(entropy.mean().item()),
            "top1_mass": float(top2[..., 0].mean().item()),
            "top2_mass": float(top2.sum(-1).mean().item()),
        }
    return loss, diagnostics
