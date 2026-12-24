"""Geometry utilities for unordered directed V rays."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def safe_normalize(vectors: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(eps)


def inverse_sigmoid(values: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    values = values.clamp(min=eps, max=1 - eps)
    return torch.log(values / (1 - values))


def unordered_ray_distance(
    predicted: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return swap-invariant directed cosine distance and chosen swap mask.

    Inputs end with [2, 2]: two rays and xy components. Reversing an arm is
    not equivalent because cosine distance uses the signed dot product.
    """
    predicted = safe_normalize(predicted)
    target = safe_normalize(target)
    identity = 0.5 * (
        (1 - (predicted[..., 0, :] * target[..., 0, :]).sum(-1))
        + (1 - (predicted[..., 1, :] * target[..., 1, :]).sum(-1))
    )
    swapped = 0.5 * (
        (1 - (predicted[..., 0, :] * target[..., 1, :]).sum(-1))
        + (1 - (predicted[..., 1, :] * target[..., 0, :]).sum(-1))
    )
    swap_mask = swapped < identity
    return torch.minimum(identity, swapped), swap_mask


def pairwise_unordered_arm_cost(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Pairwise [num_predictions, num_targets] unordered directed arm cost."""
    predicted = safe_normalize(predicted)
    target = safe_normalize(target)
    dots = torch.einsum("qac,tbc->qtab", predicted, target)
    identity = 0.5 * ((1 - dots[:, :, 0, 0]) + (1 - dots[:, :, 1, 1]))
    swapped = 0.5 * ((1 - dots[:, :, 0, 1]) + (1 - dots[:, :, 1, 0]))
    return torch.minimum(identity, swapped)


def directed_angle_error(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Ray angle error in radians on [0, pi], preserving 180-degree reversal."""
    left, right = safe_normalize(left), safe_normalize(right)
    dot = (left * right).sum(-1).clamp(-1, 1)
    cross = left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]
    return torch.atan2(cross.abs(), dot)


def arm_diagnostics(rays: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    rays = safe_normalize(rays, eps)
    opening = directed_angle_error(rays[..., 0, :], rays[..., 1, :])
    heading_raw = rays[..., 0, :] + rays[..., 1, :]
    heading_norm = heading_raw.norm(dim=-1)
    heading_valid = heading_norm > eps
    heading = heading_raw / heading_norm.unsqueeze(-1).clamp_min(eps)
    return {"opening": opening, "heading": heading, "heading_valid": heading_valid}


def _direct_angle_matrix(
    predicted_arms: torch.Tensor, target_arms: torch.Tensor, *, invalid_angle: float | None = None
) -> torch.Tensor:
    """Return pairwise directed arm angles with shape ``[P, T, 2, 2]``.

    ``directed_angle_error`` intentionally keeps the historical v2 behavior for
    zero vectors.  The joint v3 score uses an explicit finite penalty for an
    invalid arm so that a zero-length arm cannot receive a perfect score.
    """
    predicted_arms = safe_normalize(predicted_arms)
    target_arms = safe_normalize(target_arms)
    angles = torch.empty(
        predicted_arms.shape[0], target_arms.shape[0], 2, 2,
        device=predicted_arms.device,
        dtype=predicted_arms.dtype,
    )
    predicted_valid = predicted_arms.norm(dim=-1) > 1e-6
    target_valid = target_arms.norm(dim=-1) > 1e-6
    for predicted_index in range(2):
        for target_index in range(2):
            value = directed_angle_error(
                predicted_arms[:, None, predicted_index, :],
                target_arms[None, :, target_index, :],
            )
            if invalid_angle is not None:
                valid = predicted_valid[:, None, predicted_index] & target_valid[None, :, target_index]
                value = torch.where(valid, value, torch.full_like(value, invalid_angle))
            angles[..., predicted_index, target_index] = value
    return angles


def direct_v3_joint_energy(
    predicted_apex: torch.Tensor,
    predicted_arms: torch.Tensor,
    target_apex: torch.Tensor,
    target_arms: torch.Tensor,
    image_size: torch.Tensor,
    tau_apex: float,
    tau_theta_radians: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return v3 identity and arm-swap joint Gaussian energies.

    Energies are computed in at least FP32 for stable exponentiation.  The
    output dtype follows the promoted floating input dtype.
    """
    input_dtype = torch.promote_types(predicted_apex.dtype, target_apex.dtype)
    if not input_dtype.is_floating_point:
        input_dtype = torch.float32
    compute_dtype = torch.float64 if input_dtype == torch.float64 else torch.float32
    predicted_apex = predicted_apex.to(dtype=compute_dtype)
    target_apex = target_apex.to(dtype=compute_dtype)
    predicted_arms = predicted_arms.to(dtype=compute_dtype)
    target_arms = target_arms.to(dtype=compute_dtype)
    image_size = image_size.to(device=predicted_apex.device, dtype=compute_dtype)
    tau_apex = torch.as_tensor(tau_apex, device=predicted_apex.device, dtype=compute_dtype).clamp_min(torch.finfo(compute_dtype).eps)
    tau_theta = torch.as_tensor(tau_theta_radians, device=predicted_apex.device, dtype=compute_dtype).clamp_min(torch.finfo(compute_dtype).eps)
    scale = torch.sqrt((image_size[0] * image_size[1]).clamp_min(1.0))
    apex_error = torch.cdist(predicted_apex, target_apex, p=2) / (tau_apex * scale)
    apex_energy = apex_error.square()
    angles = _direct_angle_matrix(predicted_arms, target_arms, invalid_angle=math.pi / 2)
    theta_energy = (angles / tau_theta).square()
    identity = apex_energy + theta_energy[..., 0, 0] + theta_energy[..., 1, 1]
    swapped = apex_energy + theta_energy[..., 0, 1] + theta_energy[..., 1, 0]
    return identity, swapped


def direct_similarity_v2(
    predicted_apex: torch.Tensor,
    predicted_arms: torch.Tensor,
    target_apex: torch.Tensor,
    target_arms: torch.Tensor,
    image_size: torch.Tensor,
    tau_apex: float,
    tau_theta_radians: float,
) -> torch.Tensor:
    """Direct V-score v2 similarity matrix for one image.

    Apex bandwidth is relative to sqrt(W*H); direction bandwidth is radians.
    Both similarities use the Gaussian form referenced by the design document.
    """
    predicted_arms, target_arms = safe_normalize(predicted_arms), safe_normalize(target_arms)
    scale = torch.sqrt(image_size[0] * image_size[1]).clamp_min(1.0)
    apex_distance = torch.cdist(predicted_apex, target_apex, p=2) / scale
    apex_similarity = torch.exp(-0.5 * (apex_distance / tau_apex) ** 2)
    arm_errors = torch.empty(
        predicted_arms.shape[0], target_arms.shape[0], 2, 2,
        device=predicted_arms.device,
        dtype=predicted_arms.dtype,
    )
    for predicted_index in range(2):
        for target_index in range(2):
            arm_errors[..., predicted_index, target_index] = directed_angle_error(
                predicted_arms[:, None, predicted_index, :],
                target_arms[None, :, target_index, :],
            )
    arm_similarity = torch.exp(-0.5 * (arm_errors / tau_theta_radians) ** 2)
    identity = (
        apex_similarity + arm_similarity[..., 0, 0] + arm_similarity[..., 1, 1]
    ) / 3
    swapped = (
        apex_similarity + arm_similarity[..., 0, 1] + arm_similarity[..., 1, 0]
    ) / 3
    return torch.maximum(identity, swapped)


def direct_similarity_v3(
    predicted_apex: torch.Tensor,
    predicted_arms: torch.Tensor,
    target_apex: torch.Tensor,
    target_arms: torch.Tensor,
    image_size: torch.Tensor,
    tau_apex: float,
    tau_theta_radians: float,
) -> torch.Tensor:
    """Direct V-score v3: one joint Gaussian over apex and both directed rays."""
    identity, swapped = direct_v3_joint_energy(
        predicted_apex,
        predicted_arms,
        target_apex,
        target_arms,
        image_size,
        tau_apex,
        tau_theta_radians,
    )
    value = torch.exp(-torch.minimum(identity, swapped) / 6.0)
    output_dtype = torch.promote_types(predicted_apex.dtype, target_apex.dtype)
    if not output_dtype.is_floating_point:
        output_dtype = torch.float32
    return value.to(dtype=output_dtype)


def direct_similarity(
    predicted_apex: torch.Tensor,
    predicted_arms: torch.Tensor,
    target_apex: torch.Tensor,
    target_arms: torch.Tensor,
    image_size: torch.Tensor,
    tau_apex: float,
    tau_theta_radians: float,
) -> torch.Tensor:
    """Backward-compatible alias for the historical v2 score."""
    return direct_similarity_v2(
        predicted_apex,
        predicted_arms,
        target_apex,
        target_arms,
        image_size,
        tau_apex,
        tau_theta_radians,
    )
