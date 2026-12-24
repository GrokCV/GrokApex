"""Losses for the HBB-free ``apex_ray`` path."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import re

from ...core import register
from ..geometry.supervision import has_regions, inside_ignored, ray_mask
from ..geometry.geometry import inverse_sigmoid, unordered_ray_distance
from ..dense_supervision.criterion import DenseCenterVCriterion
from ..apex_regression.distribution import (
    make_apex_bin_centers,
    normalized_two_bin_dfl,
    two_bin_targets,
)


@register()
class ApexRayCriterion(nn.Module):
    """Native V losses with optional query-level wake OBB supervision."""

    __inject__ = ["matcher"]

    def __init__(
        self,
        matcher,
        num_classes: int = 1,
        heatmap_weight: float = 1.0,
        offset_weight: float = 1.0,
        dense_arm_weight: float = 2.0,
        apex_weight: float = 5.0,
        arm_weight: float = 2.0,
        apex_dist_weight: float = 0.25,
        apex_bins: int = 33,
        apex_support_radius: float | list[float] | tuple[float, ...] = (10.5, 1.25, 1.25),
        apex_bin_gamma: float = 2.0,
        r_fixed: int = 5,
        wake_obb_weight: float = 0.0,
        dense_auxiliary_supervision: bool = True,
    ):
        super().__init__()
        self.matcher = matcher
        self.num_classes = int(num_classes)
        self.apex_weight = float(apex_weight)
        self.arm_weight = float(arm_weight)
        self.apex_dist_weight = float(apex_dist_weight)
        self.wake_obb_weight = float(wake_obb_weight)
        self.dense_auxiliary_supervision = bool(dense_auxiliary_supervision)
        self.r_fixed = int(r_fixed)
        if not torch.isfinite(torch.tensor(self.wake_obb_weight)) or self.wake_obb_weight < 0:
            raise ValueError("wake_obb_weight must be finite and nonnegative")
        if getattr(matcher, "matching_basis", "v") == "wake_obb" and self.wake_obb_weight == 0:
            raise ValueError("wake OBB matching requires wake OBB supervision")
        self.apex_bins = int(apex_bins)
        if isinstance(apex_support_radius, (list, tuple)):
            self.apex_support_radii = tuple(float(value) for value in apex_support_radius)
        else:
            self.apex_support_radii = (float(apex_support_radius),)
        if any(value <= 0 or not torch.isfinite(torch.tensor(value)) for value in self.apex_support_radii):
            raise ValueError("apex_support_radius values must be finite and positive")
        self.apex_support_radius = self.apex_support_radii[0]
        self.apex_bin_gamma = float(apex_bin_gamma)
        self.dense_criterion = (
            DenseCenterVCriterion(
                heatmap_weight=heatmap_weight,
                offset_weight=offset_weight,
                arm_weight=dense_arm_weight,
                radius_mode="fixed",
                r_fixed=r_fixed,
            ) if self.dense_auxiliary_supervision else None
        )
        from ..apex_regression.distribution import make_apex_bin_centers

        self.register_buffer(
            "apex_bin_centers",
            make_apex_bin_centers(
                bins=self.apex_bins,
                radius=self.apex_support_radius,
                gamma=self.apex_bin_gamma,
            ),
        )
        if len(self.apex_support_radii) > 1:
            self.register_buffer(
                "apex_bin_centers_by_layer",
                torch.stack(
                    [
                        make_apex_bin_centers(
                            bins=self.apex_bins,
                            radius=radius,
                            gamma=self.apex_bin_gamma,
                        )
                        for radius in self.apex_support_radii
                    ]
                ),
            )
        self.last_distribution_diagnostics: dict[str, dict] = {}
        self.last_match_indices: dict[str, list] = {}

    @staticmethod
    def _src_indices(indices, device):
        if not indices or sum(len(source) for source, _ in indices) == 0:
            empty = torch.zeros(0, dtype=torch.int64, device=device)
            return empty, empty
        batch = torch.cat(
            [torch.full_like(source, index, device=device) for index, (source, _) in enumerate(indices)]
        )
        source = torch.cat([source.to(device) for source, _ in indices])
        return batch, source

    @staticmethod
    def _target_values(targets, indices, key, device):
        values = [
            target[key][target_index.to(target[key].device)]
            for target, (_, target_index) in zip(targets, indices)
        ]
        if not values or sum(len(value) for value in values) == 0:
            trailing = targets[0][key].shape[1:]
            return torch.empty((0, *trailing), dtype=targets[0][key].dtype, device=device)
        return torch.cat(values).to(device)

    @staticmethod
    def _num_targets(targets):
        return max(1, sum(len(target["labels"]) for target in targets))

    def _classification_loss(self, outputs, targets, indices):
        # Keep the focal reduction in FP32 under CUDA AMP.  The native path
        # sums 300 query losses and can overflow FP16 on mostly negative
        # batches even when each per-query loss is finite.
        logits = outputs["pred_logits"].float()
        target_classes = torch.full(
            logits.shape[:2], self.num_classes, dtype=torch.int64, device=logits.device
        )
        for batch, (_, target_index) in enumerate(indices):
            if len(target_index):
                target_classes[batch, indices[batch][0].to(logits.device)] = targets[batch]["labels"][target_index].to(logits.device)
        one_hot = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1].float()
        loss = torchvision.ops.sigmoid_focal_loss(
            logits, one_hot, alpha=0.25, gamma=2.0, reduction="none"
        )
        if has_regions(targets):
            for batch, target in enumerate(targets):
                ignore = inside_ignored(outputs["pred_apex"][batch], target)
                ignore[indices[batch][0].to(logits.device)] = False
                loss[batch, ignore] = 0
        return loss.mean(1).sum() * logits.shape[1] / self._num_targets(targets)

    def _v_losses(self, outputs, targets, suffix="", indices=None):
        if indices is None:
            indices = self.matcher(outputs, targets)["indices"]
        batch_index, source_index = self._src_indices(indices, outputs["pred_apex"].device)
        if len(source_index) == 0:
            zero = outputs["pred_apex"].float().sum() * 0 + outputs["pred_rays"].float().sum() * 0
            return {f"loss_apex{suffix}": zero, f"loss_arm{suffix}": zero}
        predicted_apex = outputs["pred_apex"][batch_index, source_index]
        predicted_arms = outputs["pred_rays"][batch_index, source_index]
        target_apex = self._target_values(targets, indices, "apex", predicted_apex.device)
        target_arms = self._target_values(targets, indices, "rays", predicted_arms.device)
        normalizer = self._num_targets(targets)
        apex_loss = F.smooth_l1_loss(predicted_apex, target_apex, reduction="none").sum() / normalizer
        valid = torch.cat([ray_mask(t)[idx] for t, (_, idx) in zip(targets, indices)])
        valid = valid.to(predicted_arms.device)
        if valid.any():
            distance, _ = unordered_ray_distance(predicted_arms[valid], target_arms[valid])
            arm_loss = distance.sum() / valid.sum()
        else:
            arm_loss = predicted_arms.float().sum() * 0.0
        return {
            f"loss_apex{suffix}": apex_loss * self.apex_weight,
            f"loss_arm{suffix}": arm_loss * self.arm_weight,
        }

    def _wake_obb_loss(self, outputs, targets, indices):
        from .wake_obb import wake_obb_regression_loss

        if "pred_wake_obb" not in outputs:
            raise RuntimeError("wake OBB supervision requires the native wake OBB head")
        if any("wake_obb" not in target or not target.get("wake_obb_normalized", False) for target in targets):
            raise ValueError("wake OBB supervision requires normalized wake_obb targets")
        predicted = outputs["pred_wake_obb"]
        batch, source = self._src_indices(indices, predicted.device)
        target = self._target_values(targets, indices, "wake_obb", predicted.device)
        return (
            wake_obb_regression_loss(predicted[batch, source], target, reduction="sum")
            / self._num_targets(targets) * self.wake_obb_weight
        )

    def _distribution_loss(self, outputs, targets, indices, suffix=""):
        logits = outputs["pred_apex_dist_logits"]
        layer_index = len(self.apex_support_radii) - 1
        match = re.search(r"_aux_(\d+)$", suffix)
        if match:
            layer_index = int(match.group(1))
        if layer_index >= len(self.apex_support_radii):
            raise RuntimeError(f"unknown decoder layer index for DFL suffix {suffix!r}")
        centers = (
            self.apex_bin_centers_by_layer[layer_index]
            if hasattr(self, "apex_bin_centers_by_layer")
            else self.apex_bin_centers
        )
        batch_index, source_index = self._src_indices(indices, logits.device)
        if len(source_index) == 0:
            zero = logits.float().sum() * 0.0
            self.last_distribution_diagnostics[suffix or "main"] = {
                "axis_targets": 0,
                "layer_index": layer_index,
                "support_radius": self.apex_support_radii[layer_index],
                "clip_rate": 0.0,
            }
            return zero
        matched_logits = logits[batch_index, source_index]
        reference = outputs["v_ref_centers"][batch_index, source_index].float()
        target_apex = self._target_values(targets, indices, "apex", logits.device).float()
        target_delta = inverse_sigmoid(target_apex) - inverse_sigmoid(reference)
        loss, diagnostics = normalized_two_bin_dfl(matched_logits, target_delta, centers)
        per_axis = {}
        for axis in range(2):
            labels = two_bin_targets(target_delta[..., axis], centers)
            per_axis[f"axis_{axis}"] = {
                "targets": int(target_delta[..., axis].numel()),
                "left_clipped": labels.left_clipped,
                "right_clipped": labels.right_clipped,
                "clip_rate": (labels.left_clipped + labels.right_clipped) / max(1, target_delta[..., axis].numel()),
            }
        self.last_distribution_diagnostics[suffix or "main"] = {
            **diagnostics,
            "per_axis": per_axis,
            "reference_mode": "prev_apex",
            "layer_index": layer_index,
            "support_radius": self.apex_support_radii[layer_index],
        }
        return loss * self.apex_dist_weight

    def forward(self, outputs, targets, **kwargs):
        del kwargs
        output_radii = outputs.get("apex_support_radii")
        if output_radii is not None:
            actual = tuple(float(value) for value in output_radii)
            configured = self.apex_support_radii
            mismatch = (
                len(configured) not in {1, len(actual)}
                or abs(configured[0] - actual[0]) > 1e-7
                or (len(configured) > 1 and any(
                    abs(left - right) > 1e-7
                    for left, right in zip(actual, configured)
                ))
            )
            if mismatch:
                raise RuntimeError(
                    "apex_ray model/criterion apex_support_radius mismatch: "
                    f"model={actual}, criterion={configured}"
                )
            if len(configured) == 1 and len(actual) > 1:
                self.apex_support_radii = actual
                if not hasattr(self, "apex_bin_centers_by_layer"):
                    self.register_buffer(
                        "apex_bin_centers_by_layer",
                        torch.stack(
                            [
                                make_apex_bin_centers(
                                    bins=self.apex_bins,
                                    radius=radius,
                                    gamma=self.apex_bin_gamma,
                                    device=self.apex_bin_centers.device,
                                )
                                for radius in actual
                            ]
                        ),
                    )
        dense_keys = {"pred_heatmap", "pred_offset", "pred_dense_rays"}
        present_dense_keys = dense_keys.intersection(outputs)
        if self.dense_auxiliary_supervision:
            if present_dense_keys != dense_keys:
                raise RuntimeError("dense auxiliary supervision requires all dense proposal outputs")
            dense_losses = self.dense_criterion({
                "pred_heatmap": outputs["pred_heatmap"],
                "pred_offset": outputs["pred_offset"],
                "pred_rays": outputs["pred_dense_rays"],
            }, targets)
        else:
            if present_dense_keys:
                raise RuntimeError("disabled dense auxiliary supervision cannot receive dense proposal outputs")
            dense_losses = {}
        indices = self.matcher(outputs, targets)["indices"]
        self.last_match_indices = {"main": indices}
        losses = {"loss_focal": self._classification_loss(outputs, targets, indices)}
        losses.update(dense_losses)
        losses.update(self._v_losses(outputs, targets, indices=indices))
        losses["loss_apex_dist"] = self._distribution_loss(outputs, targets, indices)
        if self.wake_obb_weight > 0:
            losses["loss_wake_obb"] = self._wake_obb_loss(outputs, targets, indices)
        for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
            aux_indices = self.matcher(auxiliary, targets)["indices"]
            self.last_match_indices[f"aux_{index}"] = aux_indices
            losses[f"loss_focal_aux_{index}"] = self._classification_loss(
                auxiliary, targets, aux_indices
            )
            losses.update(self._v_losses(auxiliary, targets, suffix=f"_aux_{index}", indices=aux_indices))
            losses[f"loss_apex_dist_aux_{index}"] = self._distribution_loss(
                auxiliary, targets, aux_indices, suffix=f"_aux_{index}"
            )
            if self.wake_obb_weight > 0:
                losses[f"loss_wake_obb_aux_{index}"] = self._wake_obb_loss(auxiliary, targets, aux_indices)
        return losses


__all__ = ["ApexRayCriterion"]
