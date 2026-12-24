"""Directed-Apex–Ray geometry sampling for standalone checks and decoder integration.

Integrated instances receive the stock attention projections from their
owning cross-attention module and return locations and logits for its core.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import init


@dataclass(frozen=True)
class GeometricAttentionOutput:
    """Outputs of :class:`RayConditionedGeometricAttention`.

    ``locations`` and ``logits`` are the alpha-selected tensors.  The optional
    branch tensors are retained for tests and diagnostics; they are ``None``
    when that branch was intentionally skipped. ``weights`` is ``None`` when
    the owning attention module computes the shared softmax itself.
    """

    locations: torch.Tensor
    logits: torch.Tensor
    weights: torch.Tensor | None
    stock_locations: torch.Tensor | None
    geo_locations: torch.Tensor | None
    stock_logits: torch.Tensor
    geo_logits: torch.Tensor | None
    directions: torch.Tensor


class RayConditionedGeometricAttention(nn.Module):
    """Independent stock/HBB, Apex–Ray, and apex-point geometry sampler.

    Standalone instances own projections with the same shapes and initialization
    as the stock multiscale deformable attention projections.  Integrated
    instances can instead receive precomputed stock projections from the
    owning attention module.  Its new direction conditioner is a shared
    ``Linear(embed_dim + 2, heads * 4 * 3)``.  The
    three output channels per head and geometry slot are radial scale,
    perpendicular displacement, and a direction-conditioned logit.

    ``forward`` returns normalized locations in full-canvas coordinates and
    pre-softmax logits.  The caller can use ``weights`` directly or rerun the
    unchanged deformable-attention core with these locations and weights.
    """

    LOCAL_SLOTS = (0, 3, 4, 9)
    RAY1_SLOTS = (1, 5, 6, 10)
    RAY2_SLOTS = (2, 7, 8, 11)
    SLOT_LEVELS = (0, 1, 1, 2)

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: Sequence[int] = (3, 6, 3),
        feat_strides: Sequence[int] = (8, 16, 32),
        offset_scale: float = 0.5,
        direction_eps: float = 1e-6,
        own_legacy_projections: bool = True,
        ray_extent: str = "fixed",
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_levels = int(num_levels)
        self.num_points_list = tuple(int(value) for value in num_points)
        self.feat_strides = tuple(int(value) for value in feat_strides)
        self.offset_scale = float(offset_scale)
        self.direction_eps = float(direction_eps)
        if ray_extent not in {"fixed", "learned"}:
            raise ValueError("ray_extent must be 'fixed' or 'learned'")
        self.ray_extent = ray_extent

        if self.num_levels != 3 or self.num_points_list != (3, 6, 3):
            raise ValueError("RayConditionedGeometricAttention requires num_points=[3, 6, 3]")
        if self.num_heads != 8:
            raise ValueError("RayConditionedGeometricAttention requires 8 heads")
        if len(self.feat_strides) != self.num_levels:
            raise ValueError("feat_strides must have one entry per feature level")

        self.total_points = sum(self.num_points_list)
        self.own_legacy_projections = bool(own_legacy_projections)
        if self.own_legacy_projections:
            self.sampling_offsets = nn.Linear(
                self.embed_dim, self.num_heads * self.total_points * 2
            )
            self.attention_weights = nn.Linear(
                self.embed_dim, self.num_heads * self.total_points
            )
        self.ray_conditioner = nn.Linear(
            self.embed_dim + 2, self.num_heads * 4 * 3
        )
        if self.ray_extent == "learned":
            self.extent_head = nn.Linear(self.embed_dim, 1)

        # Stock 4-D HBB reference scaling, flattened in level-major order.
        num_points_scale = [
            1.0 / count for count in self.num_points_list for _ in range(count)
        ]
        self.register_buffer(
            "num_points_scale",
            torch.tensor(num_points_scale, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "local_radius_multiplier",
            torch.tensor((0.0, 0.5, 1.0, 0.0), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "arm_radius_multiplier",
            torch.tensor((1.0, 1.0, 2.0, 1.0), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "slot_levels",
            torch.tensor(self.SLOT_LEVELS, dtype=torch.long),
            persistent=False,
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Match stock offset/logit initialization and zero-init new g."""
        if self.own_legacy_projections:
            init.constant_(self.sampling_offsets.weight, 0)
            thetas = torch.arange(self.num_heads, dtype=torch.float32) * (
                2.0 * math.pi / self.num_heads
            )
            grid_init = torch.stack([thetas.cos(), thetas.sin()], dim=-1)
            grid_init = grid_init / grid_init.abs().max(dim=-1, keepdim=True).values
            grid_init = grid_init.reshape(self.num_heads, 1, 2).tile(
                [1, self.total_points, 1]
            )
            scaling = torch.cat(
                [torch.arange(1, count + 1) for count in self.num_points_list]
            ).reshape(1, -1, 1)
            grid_init = grid_init * scaling
            with torch.no_grad():
                self.sampling_offsets.bias.copy_(grid_init.flatten())

            init.constant_(self.attention_weights.weight, 0)
            init.constant_(self.attention_weights.bias, 0)
        init.constant_(self.ray_conditioner.weight, 0)
        init.constant_(self.ray_conditioner.bias, 0)
        if self.ray_extent == "learned":
            init.constant_(self.extent_head.weight, 0)
            init.constant_(self.extent_head.bias, 0)

    @property
    def new_parameter_count(self) -> int:
        """Number of parameters introduced by the direction conditioner."""
        return sum(parameter.numel() for parameter in self.ray_conditioner.parameters())

    @property
    def parameter_count(self) -> int:
        """All trainable parameters owned by this standalone sampler."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def load_legacy_attention_state_dict(self, state_dict: dict) -> None:
        """Load one stock MSDeformableAttention state with an exact g allowlist.

        The two new direction-condition parameters are absent from old
        checkpoints and are reset to zero.  Every other key must match exactly.
        This method accepts the attention module's state dict, not a whole
        model checkpoint.
        """
        allowed_missing = {
            "ray_conditioner.weight",
            "ray_conditioner.bias",
        }
        if not self.own_legacy_projections:
            raise RuntimeError("legacy state loading requires owned projections")
        expected_legacy = set(self.state_dict()) - allowed_missing
        # Stock attention persists this derived buffer; integrated samplers do
        # not persist it so old checkpoints do not gain a new buffer key.
        filtered_state = {
            key: value for key, value in state_dict.items() if key != "num_points_scale"
        }
        supplied = set(filtered_state)
        if supplied != expected_legacy:
            missing = sorted(expected_legacy - supplied)
            unexpected = sorted(supplied - expected_legacy)
            raise RuntimeError(
                f"legacy attention state mismatch: missing={missing}, unexpected={unexpected}"
            )
        result = self.load_state_dict(filtered_state, strict=False)
        if set(result.missing_keys) != allowed_missing or result.unexpected_keys:
            raise RuntimeError("legacy attention load violated the direction-condition allowlist")
        init.constant_(self.ray_conditioner.weight, 0)
        init.constant_(self.ray_conditioner.bias, 0)

    @staticmethod
    def _as_float_pair(
        value: Sequence[float] | torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> torch.Tensor:
        pair = torch.as_tensor(value, device=device, dtype=dtype)
        if pair.numel() != 2:
            raise ValueError(f"{name} must contain [width, height]")
        pair = pair.reshape(2)
        if not bool(torch.isfinite(pair).all()) or bool((pair <= 0).any()):
            raise ValueError(f"{name} must be finite and positive")
        return pair

    def _canvas_size(
        self,
        canvas_size: Sequence[float] | torch.Tensor | None,
        spatial_shapes: Sequence[Sequence[int]] | torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if canvas_size is not None:
            return self._as_float_pair(
                canvas_size, device=device, dtype=dtype, name="canvas_size"
            )
        if spatial_shapes is None:
            raise ValueError("canvas_size is required when spatial_shapes is omitted")
        shapes = torch.as_tensor(spatial_shapes, device=device)
        if shapes.shape != (self.num_levels, 2):
            raise ValueError("spatial_shapes must have shape [3, 2] as [height, width]")
        if not bool(torch.isfinite(shapes).all()):
            raise ValueError("spatial_shapes must be finite")
        shapes = shapes.to(torch.int64)
        if bool((shapes <= 0).any()):
            raise ValueError("spatial_shapes must be positive")
        strides = torch.as_tensor(self.feat_strides, device=device, dtype=torch.int64)
        inferred_wh = torch.stack((shapes[:, 1] * strides, shapes[:, 0] * strides), dim=-1)
        if not bool((inferred_wh == inferred_wh[0]).all()):
            raise ValueError(
                "cannot infer one canvas_size: level shapes times feat_strides disagree"
            )
        return inferred_wh[0].to(dtype=dtype)

    @staticmethod
    def _finite_query(query: torch.Tensor) -> torch.Tensor:
        # Non-finite query values have no defined stock behavior.  Sanitizing
        # them keeps this standalone diagnostic component deterministic.
        return torch.nan_to_num(query, nan=0.0, posinf=0.0, neginf=0.0)

    def _normalize_reference(
        self, reference_points: torch.Tensor, batch: int, queries: int
    ) -> torch.Tensor:
        if reference_points.ndim == 3 and reference_points.shape[-1] == 4:
            reference_points = reference_points.unsqueeze(2)
        if reference_points.ndim != 4 or reference_points.shape[-1] != 4:
            raise ValueError("reference_points must have shape [B, N, 4] or [B, N, L, 4]")
        if reference_points.shape[:2] != (batch, queries):
            raise ValueError("reference_points batch/query shape must match query")
        levels = reference_points.shape[2]
        if levels == 1:
            reference_points = reference_points.expand(
                batch, queries, self.num_levels, 4
            )
        elif levels != self.num_levels:
            raise ValueError("reference_points level dimension must be 1 or 3")
        # Keep normal finite inputs unchanged; replace only invalid coordinates.
        fallback = torch.full_like(reference_points, 0.5)
        return torch.where(torch.isfinite(reference_points), reference_points, fallback)

    def _stock_locations(
        self,
        offsets: torch.Tensor,
        reference_points: torch.Tensor,
    ) -> torch.Tensor:
        batch, queries = offsets.shape[:2]
        references = self._normalize_reference(reference_points, batch, queries)
        locations = []
        start = 0
        scales = self.num_points_scale.to(device=offsets.device, dtype=offsets.dtype)
        for level, count in enumerate(self.num_points_list):
            stop = start + count
            level_offsets = offsets[..., start:stop, :]
            level_scale = scales[start:stop].reshape(1, 1, 1, count, 1)
            level_xy = references[:, :, None, level, None, :2]
            level_wh = references[:, :, None, level, None, 2:]
            locations.append(
                level_xy + level_offsets * level_scale * level_wh * self.offset_scale
            )
            start = stop
        return torch.cat(locations, dim=-2)

    def _apex_point_locations(
        self,
        offsets: torch.Tensor,
        apex: torch.Tensor,
        canvas: torch.Tensor,
    ) -> torch.Tensor:
        """Use the apex as a 2-D deformable-attention reference point.

        Each projected offset is expressed in pixels of its assigned feature
        level.  Unlike the stock 4-D branch, its support does not depend on a
        box width or height; unlike the V branch, it has no arm template or
        direction conditioning.  Keep the stock offsets unbounded and retain
        their level-major order (3, 6, 3).
        """
        batch, queries = offsets.shape[:2]
        if apex.shape != (batch, queries, 2):
            raise ValueError("apex must have shape [B, N, 2]")
        apex = apex.to(device=offsets.device, dtype=offsets.dtype)
        apex = torch.where(torch.isfinite(apex), apex, torch.full_like(apex, 0.5))
        canvas = canvas.to(device=offsets.device, dtype=offsets.dtype)
        point_strides = offsets.new_tensor([
            stride
            for stride, count in zip(self.feat_strides, self.num_points_list)
            for _ in range(count)
        ])
        return (
            apex[:, :, None, None, :]
            + offsets * point_strides.reshape(1, 1, 1, self.total_points, 1)
            / canvas.reshape(1, 1, 1, 1, 2)
        )

    def _sanitize_directions(self, directions: torch.Tensor) -> torch.Tensor:
        if directions.shape[-1] != 2:
            raise ValueError("directions must end with two xy components")
        safe = torch.nan_to_num(directions, nan=0.0, posinf=0.0, neginf=0.0)
        norm = torch.linalg.vector_norm(safe, dim=-1, keepdim=True)
        valid = torch.isfinite(directions).all(dim=-1, keepdim=True) & (
            norm > self.direction_eps
        )
        unit = safe / norm.clamp_min(self.direction_eps)
        fallback = torch.zeros_like(unit)
        fallback[..., 0] = 1.0
        return torch.where(valid, unit, fallback)

    def _point_directions(
        self, batch: int, queries: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        head = torch.arange(self.num_heads, device=device, dtype=dtype).reshape(-1, 1)
        arm = torch.arange(2, device=device, dtype=dtype).reshape(1, -1)
        theta = 2.0 * math.pi * (2.0 * head + arm) / (2.0 * self.num_heads)
        directions = torch.stack((theta.cos(), theta.sin()), dim=-1)
        return directions.reshape(1, 1, self.num_heads, 2, 2).expand(
            batch, queries, self.num_heads, 2, 2
        )

    def _direction_condition(
        self, query: torch.Tensor, directions: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate shared g and select each head's own output slice.

        Splitting the linear projection into its q and d terms avoids
        materializing 16 copies of each query while preserving the exact
        ``Linear(258, 96)`` parameterization.  The same head slice is used for
        arm 1 and arm 2, so exchanging rays only exchanges their outputs.
        """
        weight = self.ray_conditioner.weight.to(
            device=query.device, dtype=query.dtype
        ).reshape(
            self.num_heads, 4, 3, self.embed_dim + 2
        )
        bias = self.ray_conditioner.bias.to(
            device=query.device, dtype=query.dtype
        ).reshape(self.num_heads, 4, 3)
        query_term = torch.einsum(
            "bnd,hjkd->bnhjk", query, weight[..., : self.embed_dim]
        )
        direction_term = torch.einsum(
            "bnhac,hjkc->bnhajk", directions, weight[..., self.embed_dim :]
        )
        return query_term.unsqueeze(3) + direction_term + bias[None, None, :, None, :, :]

    def _geometry_locations_and_logits(
        self,
        query: torch.Tensor,
        offsets: torch.Tensor,
        stock_logits: torch.Tensor,
        apex: torch.Tensor,
        directions: torch.Tensor,
        canvas: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, queries = query.shape[:2]
        # The stock offset projection determines the attention location dtype.
        # Decoder references and V-head predictions are often float32 under
        # CUDA autocast, so normalize every geometry operand before indexed
        # assembly.  This preserves gradients while making the sampler output
        # safe to merge into the stock attention tensors.
        geometry_dtype = offsets.dtype
        query = query.to(dtype=geometry_dtype)
        apex = apex.to(dtype=geometry_dtype)
        directions = directions.to(dtype=geometry_dtype)
        canvas = canvas.to(dtype=geometry_dtype)
        if apex.shape != (batch, queries, 2):
            raise ValueError("apex must have shape [B, N, 2]")
        apex = torch.where(torch.isfinite(apex), apex, torch.full_like(apex, 0.5))
        pixel_apex = apex * canvas

        offsets_local = offsets[..., list(self.LOCAL_SLOTS), :]
        offsets_arm1 = offsets[..., list(self.RAY1_SLOTS), :]
        offsets_arm2 = offsets[..., list(self.RAY2_SLOTS), :]
        shared_arm_offsets = 0.5 * (offsets_arm1 + offsets_arm2)

        stride = torch.as_tensor(self.feat_strides, device=query.device, dtype=geometry_dtype)
        slot_stride = stride[self.slot_levels].reshape(1, 1, 1, 4, 1)
        local_residual = slot_stride * torch.tanh(offsets_local)
        arm_residual = slot_stride * torch.tanh(shared_arm_offsets)

        head = torch.arange(self.num_heads, device=query.device, dtype=geometry_dtype)
        head_theta = 2.0 * math.pi * head / self.num_heads
        head_direction = torch.stack((head_theta.cos(), head_theta.sin()), dim=-1)
        local_radius = self.local_radius_multiplier.to(
            device=query.device, dtype=geometry_dtype
        ).reshape(1, 1, 1, 4, 1)
        local_template = local_radius * slot_stride * head_direction.reshape(
            1, 1, self.num_heads, 1, 2
        )
        local_locations = pixel_apex[:, :, None, None, :] + local_template + local_residual

        conditioned = self._direction_condition(query, directions)
        radius = self.arm_radius_multiplier.to(query).reshape(1, 1, 1, 4)
        radius = radius * slot_stride[..., 0]
        if self.ray_extent == "learned":
            extent = self.extent_head(query).squeeze(-1).clamp(
                min=math.log(0.5), max=math.log(8.0)
            ).exp().reshape(batch, queries, 1, 1)
            radius = radius * extent
        along_ray_offset = radius.unsqueeze(3) * torch.exp(
            math.log(2.0) * torch.tanh(conditioned[..., 0])
        )
        across_ray_offset = (
            0.25 * radius.unsqueeze(3) * torch.tanh(conditioned[..., 1])
        )
        ray1_direction = directions[:, :, :, 0, :]
        ray2_direction = directions[:, :, :, 1, :]
        ray1_normal = torch.stack((-ray1_direction[..., 1], ray1_direction[..., 0]), dim=-1)
        ray2_normal = torch.stack((-ray2_direction[..., 1], ray2_direction[..., 0]), dim=-1)
        arm1_locations = (
            pixel_apex[:, :, None, None, :]
            + along_ray_offset[:, :, :, 0, :, None] * ray1_direction[:, :, :, None, :]
            + across_ray_offset[:, :, :, 0, :, None] * ray1_normal[:, :, :, None, :]
            + arm_residual
        )
        arm2_locations = (
            pixel_apex[:, :, None, None, :]
            + along_ray_offset[:, :, :, 1, :, None] * ray2_direction[:, :, :, None, :]
            + across_ray_offset[:, :, :, 1, :, None] * ray2_normal[:, :, :, None, :]
            + arm_residual
        )

        geo_locations = torch.empty_like(offsets)
        geo_locations[..., list(self.LOCAL_SLOTS), :] = local_locations.to(dtype=geometry_dtype)
        geo_locations[..., list(self.RAY1_SLOTS), :] = arm1_locations.to(dtype=geometry_dtype)
        geo_locations[..., list(self.RAY2_SLOTS), :] = arm2_locations.to(dtype=geometry_dtype)
        geo_locations = geo_locations / canvas.reshape(1, 1, 1, 1, 2)

        geo_logits = torch.empty_like(stock_logits)
        conditioned_logits = conditioned[:, :, :, :, :, 2].to(dtype=stock_logits.dtype)
        geo_logits[..., list(self.LOCAL_SLOTS)] = stock_logits[..., list(self.LOCAL_SLOTS)]
        arm_base = 0.5 * (
            stock_logits[..., list(self.RAY1_SLOTS)]
            + stock_logits[..., list(self.RAY2_SLOTS)]
        )
        geo_logits[..., list(self.RAY1_SLOTS)] = arm_base + conditioned_logits[:, :, :, 0, :]
        geo_logits[..., list(self.RAY2_SLOTS)] = arm_base + conditioned_logits[:, :, :, 1, :]
        return geo_locations, geo_logits

    def forward(
        self,
        query: torch.Tensor,
        *,
        apex: torch.Tensor | None = None,
        rays: torch.Tensor | None = None,
        reference_points: torch.Tensor | None = None,
        canvas_size: Sequence[float] | torch.Tensor | None = None,
        spatial_shapes: Sequence[Sequence[int]] | torch.Tensor | None = None,
        mode: str = "v",
        alpha: float = 1.0,
        legacy_offsets: torch.Tensor | None = None,
        legacy_logits: torch.Tensor | None = None,
        compute_weights: bool = True,
    ) -> GeometricAttentionOutput:
        """Return alpha-selected locations/logits and their softmax weights.

        Args:
            query: ``[B, N, 256]``.
            apex: normalized canvas coordinates ``[B, N, 2]`` for geometry mode.
            rays: pixel-space unit directions ``[B, N, 2, 2]`` for ``mode='v'``.
            reference_points: stock HBB refs ``[B, N, 4]`` or ``[B, N, L, 4]``.
            canvas_size: explicit ``[W_canvas, H_canvas]``.
            spatial_shapes: fallback ``[L, 2]`` as ``[height, width]``.
            mode: ``'point'`` for fixed head/arm directions, ``'v'`` for V
                geometry, or ``'apex_point'`` for box-free 2-D reference
                sampling with unmodified projected offsets and logits.
            alpha: logit/location interpolation coefficient in ``[0, 1]``.
                ``apex_point`` requires 1 and never uses HBB references.
            compute_weights: false when the owning attention module performs
                the shared softmax over the returned logits.
        """
        if query.ndim != 3 or query.shape[-1] != self.embed_dim:
            raise ValueError("query must have shape [B, N, embed_dim]")
        if mode not in {"point", "v", "apex_point"}:
            raise ValueError("mode must be 'point', 'v', or 'apex_point'")
        alpha_value = float(alpha)
        if not math.isfinite(alpha_value) or not 0.0 <= alpha_value <= 1.0:
            raise ValueError("alpha must be finite and in [0, 1]")
        if mode == "apex_point" and alpha_value != 1.0:
            raise ValueError("apex_point mode requires alpha=1")

        batch, queries = query.shape[:2]
        query = self._finite_query(query)
        if (legacy_offsets is None) != (legacy_logits is None):
            raise ValueError("legacy_offsets and legacy_logits must be supplied together")
        if legacy_offsets is None:
            if not self.own_legacy_projections:
                raise ValueError("integrated sampler requires precomputed legacy projections")
            offsets = self.sampling_offsets(query).reshape(
                batch, queries, self.num_heads, self.total_points, 2
            )
            stock_logits = self.attention_weights(query).reshape(
                batch, queries, self.num_heads, self.total_points
            )
        else:
            offsets = legacy_offsets
            stock_logits = legacy_logits
            if offsets.shape != (batch, queries, self.num_heads, self.total_points, 2):
                raise ValueError("legacy_offsets has an invalid shape")
            if stock_logits.shape != (batch, queries, self.num_heads, self.total_points):
                raise ValueError("legacy_logits has an invalid shape")

        needs_geometry = alpha_value > 0.0
        needs_stock_locations = alpha_value < 1.0
        canvas = None
        if needs_geometry:
            canvas = self._canvas_size(
                canvas_size,
                spatial_shapes,
                device=query.device,
                dtype=query.dtype,
            )

        stock_locations = None
        if needs_stock_locations:
            if reference_points is None:
                raise ValueError("reference_points is required when alpha < 1")
            stock_locations = self._stock_locations(offsets, reference_points)

        geo_locations = None
        geo_logits = None
        if needs_geometry:
            if apex is None:
                raise ValueError("apex is required when alpha > 0")
            if mode == "apex_point":
                geo_locations = self._apex_point_locations(offsets, apex, canvas)
                # No arm-base averaging, direction conditioning, or HBB path.
                geo_logits = stock_logits
                directions = torch.zeros(
                    batch, queries, self.num_heads, 2, 2,
                    device=query.device,
                    dtype=query.dtype,
                )
            elif mode == "point":
                directions = self._point_directions(
                    batch, queries, device=query.device, dtype=query.dtype
                )
            else:
                if rays is None or rays.shape != (batch, queries, 2, 2):
                    raise ValueError("rays must have shape [B, N, 2, 2] in v mode")
                directions = self._sanitize_directions(rays).unsqueeze(2).expand(
                    batch, queries, self.num_heads, 2, 2
                )
            if mode != "apex_point":
                geo_locations, geo_logits = self._geometry_locations_and_logits(
                    query, offsets, stock_logits, apex, directions, canvas
                )
        else:
            directions = self._point_directions(
                batch, queries, device=query.device, dtype=query.dtype
            ) if mode == "point" else (
                self._sanitize_directions(rays)
                .unsqueeze(2)
                .expand(batch, queries, self.num_heads, 2, 2)
                if rays is not None
                else torch.zeros(
                    batch, queries, self.num_heads, 2, 2,
                    device=query.device,
                    dtype=query.dtype,
                )
            )

        if alpha_value == 0.0:
            locations = stock_locations
            logits = stock_logits
        elif alpha_value == 1.0:
            locations = geo_locations
            logits = geo_logits
        else:
            locations = (1.0 - alpha_value) * stock_locations + alpha_value * geo_locations
            logits = (1.0 - alpha_value) * stock_logits + alpha_value * geo_logits

        if locations is None or logits is None:
            raise RuntimeError("sampler branch did not produce locations/logits")
        # The integrated attention module owns the sole softmax and core call.
        # Standalone callers retain the first-stage weights output by default.
        weights = F.softmax(logits, dim=-1) if compute_weights else None
        return GeometricAttentionOutput(
            locations=locations,
            logits=logits,
            weights=weights,
            stock_locations=stock_locations,
            geo_locations=geo_locations,
            stock_logits=stock_logits,
            geo_logits=geo_logits,
            directions=directions,
        )
