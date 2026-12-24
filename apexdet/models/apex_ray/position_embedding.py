"""Geometry-based query position encoding for Apex–Ray decoding."""

from __future__ import annotations

import torch
from torch import nn


def apex_ray_descriptor(
    apex: torch.Tensor, rays: torch.Tensor
) -> torch.Tensor:
    """Build the fixed seven-dimensional Apex–Ray description.

    ``apex`` contains ``[p_x, p_y]`` and ``rays`` contains two signed unit
    directions ``[u1, u2]``.  Averaging the per-arm polynomial features makes
    the result invariant to swapping the two rays while retaining the signed
    first-order direction terms.
    """

    if apex.shape[-1] != 2:
        raise ValueError("apex must have final dimension 2")
    if rays.shape[-2:] != (2, 2):
        raise ValueError("rays must have shape [..., 2, 2]")
    if apex.shape[:-1] != rays.shape[:-2]:
        raise ValueError("apex and rays batch/query shapes must match")

    ux = rays[..., 0]
    uy = rays[..., 1]
    per_ray = torch.stack((ux, uy, ux.square(), ux * uy, uy.square()), dim=-1)
    geometry = per_ray.mean(dim=-2)
    return torch.cat((apex, geometry), dim=-1)


# Descriptive alias for callers that prefer an explicit builder name.
build_apex_ray_descriptor = apex_ray_descriptor


class ApexRayPositionEmbedding(nn.Module):
    """Map the seven-dimensional Apex–Ray geometry description to query positions.

    The default dimensions are intentionally fixed to ``7 -> 512 -> 256`` so
    the output has the same width as the stock D-FINE query position head.
    """

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 512,
        output_dim: int = 256,
    ) -> None:
        super().__init__()
        if (int(input_dim), int(hidden_dim), int(output_dim)) != (7, 512, 256):
            raise ValueError("ApexRayPositionEmbedding dimensions must be 7 -> 512 -> 256")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.layers = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim),
        )

    def forward(self, descriptor: torch.Tensor) -> torch.Tensor:
        if descriptor.shape[-1] != self.input_dim:
            raise ValueError("Apex–Ray geometry descriptor must have final dimension 7")
        return self.layers(descriptor)

    def forward_from_geometry(
        self, apex: torch.Tensor, rays: torch.Tensor
    ) -> torch.Tensor:
        return self(apex_ray_descriptor(apex, rays))


__all__ = [
    "ApexRayPositionEmbedding",
    "apex_ray_descriptor",
    "build_apex_ray_descriptor",
]
