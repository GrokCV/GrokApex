"""Wake-region oriented-box geometry and matching for ApexDet experiments.

The wake box is represented as ``(cx, cy, w, h, theta)``.  Coordinates are
expected to be normalized by one common image scale (``max(width, height)``);
the angle is kept in radians and is not normalized.  Geometry is computed from
the covariance of a uniformly oriented rectangle/Gaussian, so the equivalent
representations ``theta + pi`` and ``(h, w, theta + pi/2)`` have zero distance.

This module deliberately keeps the wake task independent of V.  The A matcher
below only reads ``pred_logits`` and ``pred_wake_obb``.  The B helper delegates
to the existing ApexDet matcher and exposes ``matching_basis = "v"`` for
experiment manifests.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from ...core import register
from ..geometry.matcher import WholeInstanceMatcher


def _check_obb(value: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(value) or value.ndim == 0 or value.shape[-1] != 5:
        shape = getattr(value, "shape", None)
        raise ValueError(f"{name} must be a tensor with final dimension 5; got {shape}")


def normalize_wake_obb(obb: torch.Tensor, canvas_size: Sequence[float] | torch.Tensor) -> torch.Tensor:
    """Normalize ``cx,cy,w,h`` by ``max(canvas_width, canvas_height)``.

    ``theta`` is returned unchanged.  This helper is useful at the dataset
    boundary; model outputs and targets passed to the matchers should already
    be in this normalized form.
    """

    _check_obb(obb, "obb")
    canvas = torch.as_tensor(canvas_size, dtype=obb.dtype, device=obb.device).flatten()
    if canvas.numel() != 2 or not torch.isfinite(canvas).all() or bool((canvas <= 0).any()):
        raise ValueError("canvas_size must contain two finite positive values")
    scale = canvas.max()
    result = obb.clone()
    result[..., :4] = result[..., :4] / scale
    return result


def denormalize_wake_obb(obb: torch.Tensor, canvas_size: Sequence[float] | torch.Tensor) -> torch.Tensor:
    """Undo :func:`normalize_wake_obb` using the same common canvas scale."""

    _check_obb(obb, "obb")
    canvas = torch.as_tensor(canvas_size, dtype=obb.dtype, device=obb.device).flatten()
    if canvas.numel() != 2 or not torch.isfinite(canvas).all() or bool((canvas <= 0).any()):
        raise ValueError("canvas_size must contain two finite positive values")
    scale = canvas.max()
    result = obb.clone()
    result[..., :4] = result[..., :4] * scale
    return result


def obb_w2_squared(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared Gaussian-Wasserstein/Bures distance between OBBs.

    Inputs broadcast over all leading dimensions and end in five OBB values.
    Covariance is defined as ``R(theta) diag(w²/4,h²/4) R(theta)^T``.
    The closed-form 2-D Bures expression avoids matrix square roots and is
    rationalized to avoid subtracting nearly equal traces at exact matches.
    Geometry uses FP32 even under autocast (FP64 inputs retain FP64 precision).
    """

    _check_obb(predicted, "predicted")
    _check_obb(target, "target")
    dtype = torch.float64 if torch.float64 in (predicted.dtype, target.dtype) else torch.float32
    predicted, target = predicted.to(dtype), target.to(dtype)
    center_sq = (predicted[..., :2] - target[..., :2]).square().sum(dim=-1)
    # a,b,c,d are covariance axis standard deviations.  This analytical form
    # incorporates sqrt(det(S_p) det(S_t)) directly as a*b*c*d, avoiding
    # determinant cancellation for thin boxes.
    a, b = predicted[..., 2].abs() * 0.5, predicted[..., 3].abs() * 0.5
    c, d = target[..., 2].abs() * 0.5, target[..., 3].abs() * 0.5
    delta = predicted[..., 4] - target[..., 4]
    cosine_sq, sine_sq = torch.cos(delta).square(), torch.sin(delta).square()
    aligned_product = a * c + b * d
    swapped_product = a * d + b * c
    inner = aligned_product.square() * cosine_sq + swapped_product.square() * sine_sq
    trace_sum = a.square() + b.square() + c.square() + d.square()
    aligned_difference = (a - c).square() + (b - d).square()
    aligned_sum = (a + c).square() + (b + d).square()
    swapped_difference = (a - d).square() + (b - c).square()
    swapped_sum = (a + d).square() + (b + c).square()
    numerator = (
        aligned_difference * aligned_sum * cosine_sq
        + swapped_difference * swapped_sum * sine_sq
    )
    tiny = torch.finfo(dtype).tiny
    denominator = (trace_sum + 2.0 * torch.sqrt(inner.clamp_min(tiny))).clamp_min(tiny)
    bures_sq = numerator / denominator
    return (center_sq + bures_sq).clamp_min(0.0)


def obb_w2_distance(
    predicted: torch.Tensor, target: torch.Tensor, *, eps: float | None = None
) -> torch.Tensor:
    """Stable Gaussian-Wasserstein distance between OBBs.

    A tiny shifted square root makes the exact-equality path differentiable and
    finite while preserving a zero value at equality:
    ``sqrt(d2 + eps) - sqrt(eps)``.  Set ``eps=0`` to obtain the exact distance
    when gradients at a zero distance are not needed.
    """

    d2 = obb_w2_squared(predicted, target)
    if eps is None:
        eps = 1e-8 if d2.dtype in (torch.float16, torch.float32, torch.bfloat16) else 1e-12
    if eps <= 0:
        return torch.sqrt(d2)
    stabilizer = torch.as_tensor(float(eps), dtype=d2.dtype, device=d2.device)
    return torch.sqrt(d2 + stabilizer) - torch.sqrt(stabilizer)


def pairwise_obb_w2_distance(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return pairwise distances for ``(N,5)`` and ``(M,5)`` OBB tensors."""

    _check_obb(predicted, "predicted")
    _check_obb(target, "target")
    if predicted.ndim != 2 or target.ndim != 2:
        raise ValueError("pairwise OBB distance expects tensors shaped (N, 5) and (M, 5)")
    return obb_w2_distance(predicted[:, None, :], target[None, :, :])


def wake_obb_regression_loss(
    predicted: torch.Tensor, target: torch.Tensor, *, reduction: str = "mean"
) -> torch.Tensor:
    """Regress matched wake OBBs with the same W2 distance used by A.

    ``reduction='sum'`` is the intended criterion interface: the caller can
    divide by its existing matched-instance normalizer.  Empty matches return
    a graph-connected zero for ``sum``/``mean`` and an empty tensor for
    ``none``.
    """

    _check_obb(predicted, "predicted")
    _check_obb(target, "target")
    if predicted.shape != target.shape:
        raise ValueError(f"predicted and target shapes must match; got {predicted.shape} and {target.shape}")
    if reduction not in {"none", "sum", "mean"}:
        raise ValueError(f"unsupported reduction {reduction!r}")
    if predicted.numel() == 0:
        distances = predicted[..., 0]
        if reduction == "none":
            return distances
        zero = predicted.sum() * 0.0
        return zero
    distances = obb_w2_distance(predicted, target)
    if reduction == "none":
        return distances
    if reduction == "sum":
        return distances.sum()
    return distances.mean()


def _classification_cost(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    use_focal_loss: bool,
    alpha: float,
    gamma: float,
) -> torch.Tensor:
    if use_focal_loss:
        probability = logits.sigmoid()[:, target_ids]
        negative = (1.0 - alpha) * probability.pow(gamma) * (
            -(1.0 - probability + 1e-8).log()
        )
        positive = alpha * (1.0 - probability).pow(gamma) * (
            -(probability + 1e-8).log()
        )
        return positive - negative
    return -logits.softmax(-1)[:, target_ids]


@register()
class WakeOBBMatcher(nn.Module):
    """Switch only Hungarian matching between wake geometry (A) and V (B)."""

    __share__ = ["use_focal_loss"]
    matching_basis = "wake_obb"

    def __init__(
        self,
        weight_dict: Dict[str, float] | None = None,
        use_focal_loss: bool = True,
        alpha: float = 0.25,
        gamma: float = 2.0,
        matching_basis: str = "wake_obb",
        apex_ray: bool | None = None,
        cost_class: float | None = None,
        cost_wake_obb: float | None = None,
    ):
        super().__init__()
        # ``apex_ray`` is accepted for YAML include compatibility with the C
        # matcher. The explicit matching_basis remains the experiment switch.
        del apex_ray
        if matching_basis not in {"wake_obb", "v"}:
            raise ValueError("matching_basis must be 'wake_obb' (A) or 'v' (B)")
        self.matching_basis = matching_basis
        weights = weight_dict or {}
        self.cost_class = float(weights.get("cost_class", 2.0) if cost_class is None else cost_class)
        self.cost_wake_obb = float(
            weights.get("cost_wake_obb", weights.get("cost_obb", 5.0))
            if cost_wake_obb is None
            else cost_wake_obb
        )
        self.use_focal_loss = bool(use_focal_loss)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        v_weights = dict(weights)
        v_weights["cost_class"] = self.cost_class
        self.v_matcher = (
            WholeInstanceMatcher(
                v_weights,
                use_focal_loss=self.use_focal_loss,
                alpha=self.alpha,
                gamma=self.gamma,
                apex_ray=True,
            )
            if matching_basis == "v"
            else None
        )

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets, return_topk: bool = False):
        if self.matching_basis == "v":
            result = self.v_matcher(outputs, targets, return_topk=return_topk)
            result["matching_basis"] = self.matching_basis
            return result
        if return_topk:
            raise NotImplementedError("WakeOBBMatcher does not implement top-k matching")
        if "pred_logits" not in outputs or "pred_wake_obb" not in outputs:
            raise RuntimeError("A wake-OBB matcher requires pred_logits and pred_wake_obb")
        logits = outputs["pred_logits"]
        predicted = outputs["pred_wake_obb"]
        if logits.ndim != 3 or predicted.ndim != 3 or predicted.shape[:2] != logits.shape[:2]:
            raise ValueError("pred_logits must be (B,Q,C) and pred_wake_obb must be (B,Q,5)")
        _check_obb(predicted, "pred_wake_obb")
        batch_size, num_queries = logits.shape[:2]
        if len(targets) != batch_size:
            raise ValueError("targets length must equal the prediction batch size")
        sizes = [len(target["labels"]) for target in targets]
        total_targets = sum(sizes)
        empty = (torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64))
        if total_targets == 0:
            return {"indices": [empty for _ in targets], "matching_basis": self.matching_basis}

        flat_logits = logits.flatten(0, 1).float()
        target_ids = torch.cat([target["labels"] for target in targets]).to(flat_logits.device)
        classification = _classification_cost(
            flat_logits,
            target_ids,
            use_focal_loss=self.use_focal_loss,
            alpha=self.alpha,
            gamma=self.gamma,
        )
        target_obbs = []
        for target in targets:
            if "wake_obb" not in target:
                raise RuntimeError("A wake-OBB matcher requires wake_obb in every target")
            _check_obb(target["wake_obb"], "target wake_obb")
            if target["wake_obb"].ndim != 2 or len(target["wake_obb"]) != len(target["labels"]):
                raise ValueError("target wake_obb must be (N,5) with one OBB per label")
            target_obbs.append(target["wake_obb"])
        target_obbs = torch.cat(target_obbs).to(predicted.device)
        geometry = pairwise_obb_w2_distance(predicted.flatten(0, 1), target_obbs)
        cost = self.cost_class * classification + self.cost_wake_obb * geometry
        cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6)
        cost = cost.view(batch_size, num_queries, total_targets).cpu()
        indices = []
        for batch_index, image_cost in enumerate(cost.split(sizes, dim=-1)):
            row, column = linear_sum_assignment(image_cost[batch_index])
            indices.append(
                (
                    torch.as_tensor(row, dtype=torch.int64),
                    torch.as_tensor(column, dtype=torch.int64),
                )
            )
        return {"indices": indices, "matching_basis": self.matching_basis}


__all__ = [
    "WakeOBBMatcher",
    "normalize_wake_obb",
    "denormalize_wake_obb",
    "obb_w2_squared",
    "obb_w2_distance",
    "pairwise_obb_w2_distance",
    "wake_obb_regression_loss",
]
