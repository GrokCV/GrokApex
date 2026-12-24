"""Small external adapter for the canonical v3 V-score implementation.

The adapter only converts NumPy or tensor-like inputs to CPU FP32 tensors and
delegates all scoring to :func:`geometry.direct_similarity_v3` and
:func:`geometry.direct_v3_joint_energy`. It intentionally contains no second
formula.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .geometry import direct_similarity_v3, direct_v3_joint_energy


TAU_APEX = 0.02
TAU_THETA_DEGREES = 10.0
TAU_THETA_RADIANS = float(np.deg2rad(TAU_THETA_DEGREES))


def _cpu_float32(value: Any) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32, device="cpu")


def direct_similarity_v3_numpy(
    predicted_apex: Any,
    predicted_arms: Any,
    target_apex: Any,
    target_arms: Any,
    image_size: Any,
    *,
    tau_apex: float = TAU_APEX,
    tau_theta_degrees: float = TAU_THETA_DEGREES,
) -> np.ndarray:
    """NumPy/CPU FP32 adapter returning a ``[num_predictions, num_targets]`` array."""
    value = direct_similarity_v3(
        _cpu_float32(predicted_apex),
        _cpu_float32(predicted_arms),
        _cpu_float32(target_apex),
        _cpu_float32(target_arms),
        _cpu_float32(image_size),
        float(tau_apex),
        float(np.deg2rad(tau_theta_degrees)),
    )
    return value.detach().cpu().numpy()


def direct_v3_joint_energy_numpy(
    predicted_apex: Any,
    predicted_arms: Any,
    target_apex: Any,
    target_arms: Any,
    image_size: Any,
    *,
    tau_apex: float = TAU_APEX,
    tau_theta_degrees: float = TAU_THETA_DEGREES,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy/CPU FP32 adapter returning identity and swap energy matrices."""
    identity, swapped = direct_v3_joint_energy(
        _cpu_float32(predicted_apex),
        _cpu_float32(predicted_arms),
        _cpu_float32(target_apex),
        _cpu_float32(target_arms),
        _cpu_float32(image_size),
        float(tau_apex),
        float(np.deg2rad(tau_theta_degrees)),
    )
    return identity.detach().cpu().numpy(), swapped.detach().cpu().numpy()


def v3_provenance() -> dict[str, Any]:
    geometry_path = Path(__file__).with_name("geometry.py")
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    return {
        "direct_vscore_version": "v3_joint_gaussian",
        "tau_apex": TAU_APEX,
        "tau_theta_degrees": TAU_THETA_DEGREES,
        "thresholds": [round(0.50 + 0.05 * index, 2) for index in range(10)],
        "matching": "confidence_descending_greedy_one_to_one",
        "formula": {
            "q_id": "(d/(tau_apex*sqrt(W*H)))^2 + (theta00/tau_theta)^2 + (theta11/tau_theta)^2",
            "q_swap": "(d/(tau_apex*sqrt(W*H)))^2 + (theta01/tau_theta)^2 + (theta10/tau_theta)^2",
            "score": "exp(-min(q_id, q_swap)/6)",
        },
        "source_file": str(geometry_path.resolve()),
        "source_sha256": digest,
    }


__all__ = [
    "TAU_APEX",
    "TAU_THETA_DEGREES",
    "TAU_THETA_RADIANS",
    "direct_similarity_v3_numpy",
    "direct_v3_joint_energy_numpy",
    "v3_provenance",
]
