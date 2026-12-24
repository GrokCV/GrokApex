"""ApexDet: apex-anchored queries and iterative Apex–Ray refinement."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from ...core import register
from ..apex_regression.model import DistributionalApexRegressor
from ..geometry.model import PredictionMLP
from .decoder import ApexRayDecoder
from .query_initialization import (
    DenseApexRayProposalHead, initialize_apex_anchored_queries, select_fixed_candidates,
    select_proposal_free_candidates,
)
from .position_embedding import ApexRayPositionEmbedding
from .rcga import RayConditionedGeometricAttention


NATIVE_GEOMETRY_CONTRACT_SCHEMA = "apexdet_geometry_contract.v1"


def native_geometry_contract(model: nn.Module, criterion: nn.Module | None = None) -> dict:
    """Extract the effective native geometry from constructed runtime objects.

    ``alpha`` and ``beta`` are ordinary Python attributes, so a checkpoint
    cannot recover them from ``state_dict``.  This function deliberately reads
    the live model/criterion instead of copying values from YAML.
    """
    if not bool(getattr(model, "apex_ray", False)):
        raise ValueError("native geometry contract requires a apex_ray model")
    decoder = model.base_model.decoder
    radii = tuple(float(value) for value in model._apex_support_radii)
    stored_radii = tuple(float(value) for value in model.apex_support_radii.detach().cpu())
    if not torch.allclose(torch.tensor(radii), torch.tensor(stored_radii), atol=1e-3, rtol=1e-6):
        raise RuntimeError(f"native geometry attribute/buffer radii mismatch: {radii} != {stored_radii}")
    dense_criterion = getattr(criterion, "dense_criterion", None)
    r_fixed = getattr(dense_criterion, "r_fixed", None)
    if r_fixed is None:
        r_fixed = getattr(criterion, "r_fixed", None)
    if r_fixed is None:
        raise ValueError("native geometry contract requires criterion.r_fixed")
    contract = {
        "schema": NATIVE_GEOMETRY_CONTRACT_SCHEMA,
        "mode": str(model.mode),
        "alpha": float(model.alpha),
        "beta": float(model.beta),
        "query_pos_mode": str(model.query_pos_mode),
        "apex_ref_mode": str(model.apex_ref_mode),
        "apex_support_radii": list(radii),
        "criterion_apex_support_radii": [
            float(value) for value in getattr(criterion, "apex_support_radii", radii)
        ],
        "ray_extent": str(model.ray_extent),
        "r_fixed": int(r_fixed),
        "dense_radius_mode": str(getattr(dense_criterion, "radius_mode", "disabled")),
        "num_denoising": int(decoder.num_denoising),
        "num_queries": int(model.num_queries),
        "num_decoder_layers": int(len(decoder.layers)),
        "candidate_content_detach": bool(
            model.candidate_content_detach and model.ablation != "proposal_free"
        ),
    }
    # Default models retain their historical contract exactly. Non-default
    # behavior must be recorded even though all four variants share weights.
    ablation = str(model.ablation)
    if ablation != "none":
        proposal_free = ablation == "proposal_free"
        if criterion is not None and bool(
            getattr(criterion, "dense_auxiliary_supervision", True)
        ) != (not proposal_free):
            raise RuntimeError("native proposal/dense auxiliary supervision mismatch")
        contract["ablation"] = {
            "schema": "apexdet_ablation.v1",
            "variant": ablation,
            "candidate_source": (
                "learned_queries_fixed_grid" if proposal_free else
                "fixed_grid" if ablation == "fixed_reference" else "dense_v"
            ),
            "initial_arm_conditioning": ablation != "apex_only",
            "sampler": "apex_point" if ablation == "apex_point" else "rcga",
            "first_layer_sampler": "apex_point" if ablation in {"apex_only", "apex_point"} else "rcga",
            "conditioning_feedback": "initial_v" if ablation == "static_feedback" else "previous_v",
            "apex_regression_reference": "previous_apex",
            "dense_auxiliary_supervision": not proposal_free,
        }
        if proposal_free:
            contract["ablation"]["query_content_source"] = "learned_embedding"
        if ablation == "fixed_direction_point":
            contract["ablation"]["sampler_direction_source"] = "fixed_per_head_point_directions"
        if ablation in {"canonical_initial_arms", "proposal_free"}:
            contract["ablation"]["initial_arms_source"] = "fixed_canonical_downward_v"
        if ablation in {"fixed_reference", "proposal_free"}:
            contract["ablation"]["fixed_reference"] = {
                "columns": 20, "rows": 15, "order": "row_major", "positions": "cell_centers",
                "rays": [[-math.sqrt(0.5), math.sqrt(0.5)], [math.sqrt(0.5), math.sqrt(0.5)]],
                "scores": "constant_one_placeholder",
            }
    # Preserve the historical C contract, while preventing resume across
    # A/B (same state-dict shapes but different supervision assignments).
    wake_obb_enabled = bool(getattr(model, "wake_obb_enabled", False))
    wake_obb_weight = float(getattr(criterion, "wake_obb_weight", 0.0))
    if wake_obb_enabled or wake_obb_weight > 0:
        matcher = getattr(criterion, "matcher", None)
        basis = str(getattr(matcher, "matching_basis", "v"))
        active_matcher = getattr(matcher, "v_matcher", None) if basis == "v" else matcher
        if active_matcher is None:
            active_matcher = matcher
        cost_fields = ("cost_class", "cost_apex", "cost_ray") if basis == "v" else ("cost_class", "cost_wake_obb")
        contract["wake_obb_task"] = {
            "enabled": wake_obb_enabled,
            "loss_weight": wake_obb_weight,
            "matching_basis": basis,
            "matching_weights": {name: float(getattr(active_matcher, name)) for name in cost_fields},
            "normalization": "max_canvas_dimension",
            "geometry": "gaussian_w2_covariance_half_side_squared",
            "feedback": False,
            "inference_filtering": False,
        }
    return contract


def native_geometry_contract_differences(expected, actual, path="contract") -> list[dict]:
    """Return concrete field differences between two runtime contracts."""
    differences = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected:
                differences.append({"field": f"{path}.{key}", "expected": "<missing>", "actual": actual[key]})
            elif key not in actual:
                differences.append({"field": f"{path}.{key}", "expected": expected[key], "actual": "<missing>"})
            else:
                differences.extend(native_geometry_contract_differences(expected[key], actual[key], f"{path}.{key}"))
        return differences
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return [{"field": path, "expected": list(expected), "actual": list(actual)}]
        for index, (left, right) in enumerate(zip(expected, actual)):
            differences.extend(native_geometry_contract_differences(left, right, f"{path}[{index}]"))
        return differences
    if isinstance(expected, (int, float)) and not isinstance(expected, bool) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        expected_float = float(expected)
        actual_float = float(actual)
        if not math.isfinite(expected_float) or not math.isfinite(actual_float):
            differences.append({
                "field": path,
                "expected": expected,
                "actual": actual,
                "reason": "nonfinite_numeric_contract_value",
            })
        elif abs(expected_float - actual_float) > 1e-7:
            differences.append({"field": path, "expected": expected, "actual": actual})
    elif expected != actual:
        differences.append({"field": path, "expected": expected, "actual": actual})
    return differences


def assert_native_geometry_contract(model: nn.Module, criterion: nn.Module, expected: dict, *, context="runtime") -> dict:
    """Validate one constructed model/criterion against a saved contract."""
    actual = native_geometry_contract(model, criterion)
    differences = native_geometry_contract_differences(expected, actual)
    if differences:
        raise RuntimeError(f"{context} native geometry contract mismatch: {differences}")
    return actual


class _DirectedVFeedback:
    """Forward-local decoder feedback; it is never stored on a module."""

    def __init__(self, owner: "ApexDet") -> None:
        self.owner = owner
        self.layer_outputs: list[dict[str, torch.Tensor]] = []
        self.previous_apex: torch.Tensor | None = None
        self.previous_rays: torch.Tensor | None = None

    @property
    def geometry_enabled(self) -> bool:
        return self.owner.mode != "hbb" and self.owner.alpha > 0.0

    def query_position(
        self, *, layer_index: int, hbb_position: torch.Tensor, dn_meta
    ) -> torch.Tensor:
        if (
            layer_index == 0
            or self.owner.query_pos_mode == "hbb"
            or self.owner.beta == 0.0
        ):
            return hbb_position
        if self.previous_apex is None or self.previous_rays is None:
            raise RuntimeError("V position feedback was read before the previous prediction")

        query_count = hbb_position.shape[1]
        dn_count = self._dn_count(dn_meta, query_count)
        regular_position = hbb_position[:, dn_count:]
        if regular_position.shape[1] == 0:
            return hbb_position
        if self.previous_apex.shape[:2] != regular_position.shape[:2]:
            raise RuntimeError("previous Apex position feedback does not match regular queries")
        if self.previous_rays.shape[:2] != regular_position.shape[:2]:
            raise RuntimeError("previous arm position feedback does not match regular queries")

        v_position = self.owner.apex_ray_position_embedding.forward_from_geometry(
            self.previous_apex.detach(), self.previous_rays.detach()
        ).clamp(min=-10, max=10)
        v_position = v_position.to(dtype=regular_position.dtype)
        mixed_position = (1.0 - self.owner.beta) * regular_position + self.owner.beta * v_position
        if dn_count == 0:
            return mixed_position
        return torch.cat((hbb_position[:, :dn_count], mixed_position), dim=1)

    def skip_regular_hbb_locations(self, layer_index: int, query_count: int, dn_meta) -> bool:
        return (
            self.geometry_enabled
            and self.owner.alpha == 1.0
            and layer_index > 0
            and self._dn_count(dn_meta, query_count) < query_count
        )

    @staticmethod
    def _dn_count(dn_meta, query_count: int) -> int:
        if dn_meta is None:
            return 0
        split = dn_meta.get("dn_num_split")
        if split is None or len(split) != 2:
            raise RuntimeError("Apex–Ray requires dn_num_split=[dn, regular]")
        dn_count, regular_count = (int(split[0]), int(split[1]))
        if dn_count < 0 or regular_count < 0 or dn_count + regular_count != query_count:
            raise RuntimeError("dn_num_split does not match decoder query count")
        return dn_count

    def geometry_for_layer(
        self,
        *,
        layer_index: int,
        query: torch.Tensor,
        sampling_offsets: torch.Tensor,
        attention_logits: torch.Tensor,
        reference_points: torch.Tensor,
        canvas_size,
        spatial_shapes,
        dn_meta,
        sampler: RayConditionedGeometricAttention,
    ):
        if not self.geometry_enabled or layer_index == 0:
            return None
        if sampler is None:
            raise RuntimeError("Apex–Ray layer has no bound geometry sampler")
        if self.previous_apex is None or self.previous_rays is None:
            raise RuntimeError("layer feedback was read before the previous V prediction")

        query_count = query.shape[1]
        dn_count = self._dn_count(dn_meta, query_count)
        regular_count = query_count - dn_count
        if regular_count <= 0:
            return None
        if self.previous_apex.shape[:2] != (query.shape[0], regular_count):
            raise RuntimeError("previous Apex feedback does not match regular queries")
        if self.previous_rays.shape[:2] != (query.shape[0], regular_count):
            raise RuntimeError("previous arm feedback does not match regular queries")

        regular_slice = slice(dn_count, query_count)
        result = sampler(
            query[:, regular_slice],
            apex=self.previous_apex.detach(),
            rays=self.previous_rays.detach(),
            reference_points=reference_points[:, regular_slice],
            canvas_size=canvas_size,
            spatial_shapes=spatial_shapes,
            mode=self.owner.mode,
            alpha=self.owner.alpha,
            legacy_offsets=sampling_offsets[:, regular_slice],
            legacy_logits=attention_logits[:, regular_slice],
            compute_weights=False,
        )
        return dn_count, query_count, result.locations, result.logits

    def after_decoder_layer(self, *, layer_index: int, state, reference, dn_meta) -> None:
        query_count = state.shape[1]
        dn_count = self._dn_count(dn_meta, query_count)
        regular_state = state[:, dn_count:]
        regular_reference = reference[:, dn_count:]
        apex_reference = None
        if self.owner.apex_ref_mode == "prev_apex" and layer_index > 0:
            if self.previous_apex is None:
                raise RuntimeError("prev_apex reference was requested before layer zero")
            apex_reference = self.previous_apex.detach()
        if apex_reference is None:
            decoded = self.owner._decode_apex_ray(layer_index, regular_state, regular_reference)
        else:
            decoded = self.owner._decode_apex_ray(
                layer_index,
                regular_state,
                regular_reference,
                apex_reference=apex_reference,
            )
        self.layer_outputs.append(decoded)
        # The next layer must see a detached prediction from this layer.
        self.previous_apex = decoded["pred_apex"].detach()
        self.previous_rays = decoded["pred_rays"].detach()


@register()
class ApexDet(DistributionalApexRegressor):
    """ApexDet with apex-anchored queries and ray-conditioned geometric attention."""

    __inject__ = ["base_model"]

    def __init__(
        self,
        base_model: nn.Module,
        hidden_dim: int = 256,
        eps: float = 1e-6,
        apex_bins: int = 33,
        apex_support_radius: float | list[float] | tuple[float, ...] = 10.5,
        apex_bin_gamma: float = 2.0,
        apex_ref_mode: str = "hbb_center",
        mode: str = "apex_ray",
        alpha: float = 1.0,
        query_pos_mode: str = "hbb",
        beta: float = 0.0,
        ray_extent: str = "fixed",
        candidate_content_detach: bool = True,
        wake_obb_enabled: bool = False,
        ablation: str = "none",
    ) -> None:
        if mode == "apex_ray" and not isinstance(apex_support_radius, (list, tuple)):
            apex_support_radius = (float(apex_support_radius), 1.25, 1.25)
        super().__init__(
            base_model=base_model,
            hidden_dim=hidden_dim,
            eps=eps,
            apex_bins=apex_bins,
            apex_support_radius=apex_support_radius,
            apex_bin_gamma=apex_bin_gamma,
            apex_ref_mode=apex_ref_mode,
        )
        if mode not in {"hbb", "point", "v", "apex_ray"}:
            raise ValueError("mode must be hbb, point, v, or apex_ray")
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if query_pos_mode not in {"hbb", "apex_ray_geometry"}:
            raise ValueError("query_pos_mode must be hbb or apex_ray_geometry")
        if not 0.0 <= float(beta) <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        if ray_extent not in {"fixed", "learned"}:
            raise ValueError("ray_extent must be 'fixed' or 'learned'")
        if wake_obb_enabled and mode != "apex_ray":
            raise ValueError("wake_obb_enabled requires mode='apex_ray'")
        if ablation not in {
            "none", "fixed_reference", "apex_only", "apex_point", "static_feedback",
            "canonical_initial_arms", "proposal_free", "fixed_direction_point",
        }:
            raise ValueError(
                "ablation must be one of none, fixed_reference, apex_only, "
                "apex_point, static_feedback, canonical_initial_arms, proposal_free, fixed_direction_point"
            )
        if ablation != "none" and mode != "apex_ray":
            raise ValueError("ablation requires mode='apex_ray'")
        if ablation != "none" and wake_obb_enabled:
            raise ValueError("native ablations require wake_obb_enabled=False")
        self.mode = mode
        self.alpha = float(alpha)
        self.query_pos_mode = query_pos_mode
        self.beta = float(beta)
        self.ray_extent = ray_extent
        self.candidate_content_detach = bool(candidate_content_detach)
        self.wake_obb_enabled = bool(wake_obb_enabled)
        self.ablation = str(ablation)
        self._debug_gt_geometry = False
        self._debug_geometry_noise_px = 4.0
        self._debug_geometry_noise_deg = 5.0
        self.apex_ray_position_embedding = ApexRayPositionEmbedding()
        self._install_geometry_samplers()
        self.num_queries = 300
        self.radius_mode = "fixed" if mode == "apex_ray" else "box"
        self.apex_ray = mode == "apex_ray"
        if self.apex_ray:
            # Native decoding has no HBB reference or interpolation between
            # position encodings: every layer receives the full V descriptor.
            self.query_pos_mode = "apex_ray_geometry"
            self.beta = 1.0
            self.apex_ref_mode = "prev_apex"
            if int(getattr(base_model.decoder, "num_queries", 300)) != 300:
                raise ValueError("apex_ray requires num_queries=300")
            if float(apex_support_radius[0]) <= 0:
                raise ValueError("apex_ray requires a positive first-layer bin radius")
            if self.ablation == "proposal_free":
                # No stride-4 feature branch, dense prediction heads or image
                # feature lookup survives in this complete proposal removal.
                # Keep the new embedding's initialization from changing the
                # RNG sequence of the surrounding model construction.
                with torch.random.fork_rng(devices=[]):
                    self.learned_query_embed = nn.Embedding(self.num_queries, hidden_dim)
                    nn.init.normal_(self.learned_query_embed.weight, mean=0.0, std=0.02)
            else:
                self.apex_proposal_head = DenseApexRayProposalHead(channels=hidden_dim, eps=eps)
                self.query_projection = nn.Linear(hidden_dim, hidden_dim)
            # Keep one registered decoder.  Registering the wrapper a second
            # time under ``native_decoder`` duplicates every decoder tensor in
            # state_dict() and makes checkpoint migration ambiguous.
            self.base_model.decoder = ApexRayDecoder(base_model.decoder, self)
            if self.wake_obb_enabled:
                layer_dims = [
                    int(layer.norm3.normalized_shape[0])
                    for layer in self.base_model.decoder.layers
                ]
                # Keep every shared parameter and the subsequent data/dropout
                # RNG sequence identical when enabling the auxiliary task.
                # The head consumes this same seed without advancing CPU RNG.
                with torch.random.fork_rng(devices=[]):
                    self.wake_obb_heads = nn.ModuleList(
                        [PredictionMLP(dim, dim, 5, 3) for dim in layer_dims]
                    )
                    for head in self.wake_obb_heads:
                        nn.init.normal_(head.final.weight, mean=0.0, std=0.01)
                        nn.init.zeros_(head.final.bias)
                        # Initial extents cover one quarter of the canvas;
                        # softplus keeps their range open above one.
                        with torch.no_grad():
                            head.final.bias[2:4].fill_(math.log(math.expm1(0.25)))

    def _decode_wake_obb(self, layer_index: int, state: torch.Tensor) -> dict:
        """Predict a sidecar OBB directly from this layer's query feature.

        The first four coordinates use one common max(canvas_width,
        canvas_height) normalization scale, and theta is
        in radians modulo pi.  Extents are strictly positive and unbounded so
        a rotated wake may extend outside the image.  These tensors are output
        readouts only: V references, query positions, and RCGA never read them.
        """
        if not self.wake_obb_enabled:
            return {}
        raw = self.wake_obb_heads[layer_index](state).float()
        center = raw[..., :2].sigmoid()
        size = F.softplus(raw[..., 2:4]) + self.eps
        theta = raw[..., 4:5].tanh() * (math.pi / 2.0)
        return {"pred_wake_obb": torch.cat((center, size, theta), dim=-1)}

    def _install_geometry_samplers(self) -> None:
        transformer = self.base_model.decoder
        layers = transformer.decoder.layers
        for layer in layers:
            cross_attn = layer.cross_attn
            if hasattr(cross_attn, "rcga"):
                sampler = cross_attn.rcga
                if sampler.embed_dim != cross_attn.embed_dim:
                    raise RuntimeError("existing directed sampler has the wrong dimension")
                continue
            cross_attn.rcga = RayConditionedGeometricAttention(
                embed_dim=int(cross_attn.embed_dim),
                num_heads=int(cross_attn.num_heads),
                num_levels=int(cross_attn.num_levels),
                num_points=tuple(cross_attn.num_points_list),
                feat_strides=tuple(transformer.feat_strides[: cross_attn.num_levels]),
                offset_scale=float(cross_attn.offset_scale),
                own_legacy_projections=False,
                ray_extent=self.ray_extent,
            )

    def forward(self, inputs: torch.Tensor, targets=None) -> dict:
        if self.apex_ray:
            features = self.base_model.encoder(self.base_model.backbone(inputs))
            dense = None
            if self.ablation == "proposal_free":
                candidates = select_proposal_free_candidates(
                    self.learned_query_embed, inputs.shape[0],
                    device=features[0].device, dtype=features[0].dtype,
                    num_queries=self.num_queries,
                )
            else:
                dense = self.apex_proposal_head(features[0])
                candidate_selector = (
                    select_fixed_candidates if self.ablation == "fixed_reference"
                    else initialize_apex_anchored_queries
                )
                candidates = candidate_selector(
                    dense,
                    self.query_projection,
                    num_queries=self.num_queries,
                    candidate_content_detach=self.candidate_content_detach,
                )
                if self.ablation == "canonical_initial_arms":
                    component = math.sqrt(0.5)
                    candidates["rays"] = candidates["apex"].new_tensor(
                        [[-component, component], [component, component]]
                    ).reshape(1, 1, 2, 2).expand(inputs.shape[0], self.num_queries, -1, -1)
            if self._debug_gt_geometry and targets is not None:
                candidates = self._replace_candidates_with_noisy_gt(candidates, targets)
            outputs = self.base_model.decoder(
                features,
                candidates,
                canvas_size=(inputs.shape[-1], inputs.shape[-2]),
            )
            outputs.update(
                {
                    "candidate_scores": candidates["scores"],
                    "candidate_apex": candidates["apex"],
                    "candidate_rays": candidates["rays"],
                    "candidate_query": candidates["query"],
                    "apex_support_radii": list(self._apex_support_radii),
                }
            )
            if dense is not None:
                outputs.update({
                    "pred_heatmap": dense["pred_heatmap"],
                    "pred_offset": dense["pred_offset"],
                    "pred_dense_rays": dense["pred_rays"],
                    "feature_size": dense["feature_size"],
                })
            return outputs
        feedback = _DirectedVFeedback(self)
        outputs = self.base_model(
            inputs,
            targets,
            apex_ray_context=feedback,
        )
        decoded = feedback.layer_outputs
        if not decoded:
            raise RuntimeError("Apex–Ray decoder produced no layer V outputs")
        if decoded[-1]["pred_apex"].shape[:2] != outputs["pred_logits"].shape[:2]:
            raise RuntimeError("Apex–Ray query count does not match stock outputs")
        outputs.update(decoded[-1])
        if self.training and "aux_outputs" in outputs:
            if len(outputs["aux_outputs"]) != len(decoded) - 1:
                raise RuntimeError("Apex–Ray auxiliary layer count mismatch")
            for auxiliary, v_output in zip(outputs["aux_outputs"], decoded[:-1]):
                auxiliary.update(v_output)
        return outputs

    def _replace_candidates_with_noisy_gt(self, candidates, targets):
        """Diagnostic-only candidate geometry override used by overfit tests."""
        apex = candidates["apex"].clone()
        rays = candidates["rays"].clone()
        scores = candidates["scores"].clone()
        noise_px = float(self._debug_geometry_noise_px)
        noise_degrees = float(self._debug_geometry_noise_deg)
        for batch_index, target in enumerate(targets):
            count = min(int(len(target["labels"])), apex.shape[1])
            if count == 0:
                continue
            size = target["orig_size"].to(device=apex.device, dtype=apex.dtype)
            target_apex = target["apex"].to(device=apex.device, dtype=apex.dtype)
            if target.get("apex_normalized", False):
                normalized_apex = target_apex
            else:
                normalized_apex = target_apex / size
            normalized_apex = normalized_apex[:count]
            noise = torch.randn_like(normalized_apex)
            noise = noise * (noise_px / size.clamp_min(1.0))
            apex[batch_index, :count] = (normalized_apex + noise).clamp(0.0, 1.0)
            target_arms = target["rays"].to(device=rays.device, dtype=rays.dtype)[:count]
            angles = torch.randn(count, 2, device=rays.device, dtype=rays.dtype)
            angles = angles * (noise_degrees * torch.pi / 180.0)
            cosines, sines = angles.cos(), angles.sin()
            x = target_arms[..., 0]
            y = target_arms[..., 1]
            rotated = torch.stack(
                (x * cosines - y * sines, x * sines + y * cosines), dim=-1
            )
            rays[batch_index, :count] = rotated
            scores[batch_index, :count] = 1.0
        candidates["apex"] = apex.detach()
        candidates["rays"] = rays.detach()
        candidates["scores"] = scores.detach()
        return candidates

    _NATIVE_ALLOWED_MISSING_PREFIXES = (
        "apex_proposal_head.",
        "query_projection.",
        "learned_query_embed.",
        "apex_ray_position_embedding.",
        "wake_obb_heads.",
    )
    _NATIVE_ALLOWED_MISSING_SUFFIXES = (
        ".cross_attn.rcga.ray_conditioner.weight",
        ".cross_attn.rcga.ray_conditioner.bias",
        ".cross_attn.rcga.extent_head.weight",
        ".cross_attn.rcga.extent_head.bias",
    )
    _NATIVE_DROPPED_PREFIXES = (
        "base_model.decoder.up",
        "base_model.decoder.reg_scale",
        "base_model.decoder.anchors",
        "base_model.decoder.valid_mask",
        "base_model.decoder.decoder.up",
        "base_model.decoder.decoder.reg_scale",
        "base_model.decoder.decoder.lqe_layers.",
        "base_model.decoder.denoising_",
        "base_model.decoder.dn_",
        "base_model.decoder.query_pos_head.",
        "base_model.decoder.enc_score_head.",
        "base_model.decoder.enc_bbox_head.",
        "base_model.decoder.pre_bbox_head.",
        "base_model.decoder.dec_bbox_head.",
        "base_model.decoder.integral.",
        "base_model.decoder.tgt_embed.",
    )

    @staticmethod
    def _native_key_is_allowed_missing(key: str) -> bool:
        if key.startswith(
            ApexDet._NATIVE_ALLOWED_MISSING_PREFIXES
        ):
            return True
        if key in {"apex_support_radii", "apex_bin_centers_by_layer"}:
            return True
        return key.endswith(ApexDet._NATIVE_ALLOWED_MISSING_SUFFIXES)

    @classmethod
    def _native_key_is_dropped(cls, key: str) -> bool:
        return key.startswith(cls._NATIVE_DROPPED_PREFIXES)

    def _load_native_compatible_state_dict(self, state_dict: dict, source: str):
        """Migrate one old decoder namespace into the native decoder.

        The migration is deliberately explicit: old HBB branches are recorded
        as dropped, fresh native modules are recorded as missing, and every
        other mismatch is an error.
        """
        if source == "stock" and not any(
            key.startswith("base_model.") for key in state_dict
        ):
            state_dict = {f"base_model.{key}": value for key, value in state_dict.items()}

        expected = self.state_dict()
        migrated = {}
        dropped = []
        shape_mismatch_skips = []
        unexpected = []
        for source_key, value in state_dict.items():
            target_key = source_key
            old_layer_prefix = "base_model.decoder.decoder.layers."
            if target_key.startswith(old_layer_prefix):
                target_key = "base_model.decoder.layers." + target_key[len(old_layer_prefix):]
            if target_key in expected:
                if tuple(value.shape) != tuple(expected[target_key].shape):
                    if (
                        source == "stock"
                        and target_key in {
                            f"base_model.decoder.dec_score_head.{index}.{suffix}"
                            for index in range(3)
                            for suffix in ("weight", "bias")
                        }
                        and value.ndim == expected[target_key].ndim
                        and value.shape[0] == 80
                        and expected[target_key].shape[0] == 1
                        and tuple(value.shape[1:]) == tuple(expected[target_key].shape[1:])
                    ):
                        shape_mismatch_skips.append(
                            {
                                "source_key": source_key,
                                "target_key": target_key,
                                "source_shape": list(value.shape),
                                "target_shape": list(expected[target_key].shape),
                            }
                        )
                        dropped.append(source_key)
                        continue
                    raise RuntimeError(
                        "apex_ray checkpoint shape mismatch for "
                        f"{source_key} -> {target_key}: source={tuple(value.shape)} "
                        f"destination={tuple(expected[target_key].shape)}"
                    )
                if target_key in migrated:
                    raise RuntimeError(
                        f"apex_ray checkpoint maps multiple keys to {target_key}"
                    )
                migrated[target_key] = value
            elif self._native_key_is_dropped(target_key):
                dropped.append(source_key)
            else:
                unexpected.append(source_key)

        missing = sorted(set(expected) - set(migrated))
        allowed_missing = {
            key for key in missing if self._native_key_is_allowed_missing(key)
        }
        if source == "stock":
            allowed_missing.update(
                key
                for key in missing
                if key.startswith(("apex_dist_heads.", "ray_heads."))
                or key in {"apex_support_radius", "apex_bin_centers"}
            )
            allowed_missing.update(row["target_key"] for row in shape_mismatch_skips)
        disallowed_missing = [key for key in missing if key not in allowed_missing]
        if disallowed_missing or unexpected:
            raise RuntimeError(
                "apex_ray checkpoint mismatch: "
                f"missing={disallowed_missing}, unexpected={sorted(unexpected)}"
            )

        result = self.load_state_dict(migrated, strict=False)
        if not set(result.missing_keys).issubset(set(missing)) or result.unexpected_keys:
            raise RuntimeError(
                "apex_ray checkpoint load returned keys outside the explicit allowlist: "
                f"missing={result.missing_keys}, unexpected={result.unexpected_keys}, "
                f"planned_missing={missing}, "
                f"missing_only={sorted(set(result.missing_keys) - set(missing))}, "
                f"planned_only={sorted(set(missing) - set(result.missing_keys))}"
            )
        # New direction conditioners are intentionally zero initialized.  Keep
        # this true when loading into a model that has already been used.
        with torch.no_grad():
            for layer in self.base_model.decoder.layers:
                conditioner = layer.cross_attn.rcga.ray_conditioner
                conditioner.weight.zero_()
                conditioner.bias.zero_()
        self.last_checkpoint_load_report = {
            "source": source,
            "missing_keys": missing,
            "unexpected_keys": sorted(unexpected),
            "dropped_keys": sorted(dropped),
            "shape_mismatch_skips": shape_mismatch_skips,
            "mapped_keys": len(migrated),
        }
        return result

    def load_compatible_state_dict(self, state_dict: dict, source: str = "apex_dr"):
        """Load an old Apex-DR or stock model with an explicit allowlist.

        The normal ``load_state_dict`` behavior remains strict.  This helper is
        the only opt-in compatibility path and reports every missing/unexpected
        key through the returned ``IncompatibleKeys`` object.
        """
        if source not in {"apex_dr", "stock", "directed"}:
            raise ValueError("source must be 'apex_dr', 'stock', or 'directed'")
        if self.apex_ray and source in {"apex_dr", "stock"}:
            return self._load_native_compatible_state_dict(state_dict, source)
        if source == "directed":
            # A Apex–Ray checkpoint is already complete.  Keep this path
            # strict so a resumed short run cannot silently lose a parameter
            # or accept a stale tensor with a changed shape.
            return self.load_state_dict(state_dict, strict=True)
        # A stock DFINE checkpoint is rooted at its own module; Apex-DR and
        # Apex–Ray wrappers store that same module under ``base_model``.
        if source == "stock" and not any(
            key.startswith("base_model.") for key in state_dict
        ):
            state_dict = {f"base_model.{key}": value for key, value in state_dict.items()}
        expected = set(self.state_dict())
        supplied = set(state_dict)
        direction_missing = {
            key
            for key in expected
            if ".rcga.ray_conditioner." in key
        }
        allowed_missing = set(direction_missing)
        # The geometry position head is intentionally fresh when loading an
        # older Apex-DR or stock checkpoint; no weight migration is performed.
        allowed_missing.update(
            key for key in expected if key.startswith("apex_ray_position_embedding.")
        )
        if source == "stock":
            allowed_missing.update(
                key for key in expected if key.startswith("apex_dist_heads.")
            )
            allowed_missing.update(key for key in expected if key.startswith("ray_heads."))
            allowed_missing.update(
                key for key in ("apex_bin_centers", "apex_support_radius") if key in expected
            )
        missing = expected - supplied
        unexpected = supplied - expected
        disallowed_missing = missing - allowed_missing
        if disallowed_missing or unexpected:
            raise RuntimeError(
                "Apex–Ray checkpoint mismatch: "
                f"missing={sorted(disallowed_missing)}, unexpected={sorted(unexpected)}"
            )
        result = self.load_state_dict(state_dict, strict=False)
        if set(result.missing_keys) != missing or result.unexpected_keys:
            raise RuntimeError(
                "Apex–Ray checkpoint load returned keys outside the explicit allowlist"
            )
        # Loading into a reused model must give absent new parameters the same
        # deterministic initialization as a newly constructed model.
        with torch.no_grad():
            for layer_index, layer in enumerate(self.base_model.decoder.decoder.layers):
                conditioner = layer.cross_attn.rcga.ray_conditioner
                prefix = (
                    f"base_model.decoder.decoder.layers.{layer_index}."
                    "cross_attn.rcga.ray_conditioner"
                )
                if f"{prefix}.weight" in missing:
                    conditioner.weight.zero_()
                if f"{prefix}.bias" in missing:
                    conditioner.bias.zero_()
        self.last_checkpoint_load_report = {
            "source": source,
            "missing_keys": sorted(missing),
            "unexpected_keys": list(result.unexpected_keys),
            "dropped_keys": [],
            "mapped_keys": len(state_dict),
        }
        return result

    def deploy(self):
        self.eval()
        self.base_model.deploy()
        return self
