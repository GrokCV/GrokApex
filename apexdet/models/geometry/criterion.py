"""V-head v0 criterion composed with the stock D-FINE criterion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from ...misc.dist_utils import get_world_size, is_dist_available_and_initialized
from .geometry import unordered_ray_distance


@register()
class AuxiliaryGeometryCriterion(nn.Module):
    __inject__ = ["base_criterion"]

    def __init__(
        self,
        base_criterion: nn.Module,
        apex_weight: float = 5.0,
        arm_weight: float = 2.0,
        hbb_aux_multiplier: float = 0.25,
        auxiliary_v_losses: bool = True,
    ):
        super().__init__()
        self.base_criterion = base_criterion
        self.matcher = base_criterion.matcher
        self.apex_weight = apex_weight
        self.arm_weight = arm_weight
        self.hbb_aux_multiplier = hbb_aux_multiplier
        self.auxiliary_v_losses = auxiliary_v_losses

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
        values = [target[key][target_index.to(target[key].device)] for target, (_, target_index) in zip(targets, indices)]
        if not values or sum(len(value) for value in values) == 0:
            trailing = targets[0][key].shape[1:]
            return torch.empty((0, *trailing), dtype=targets[0][key].dtype, device=device)
        return torch.cat(values).to(device)

    @staticmethod
    def _num_boxes(targets, device) -> float:
        count = torch.as_tensor(
            [sum(len(target["labels"]) for target in targets)], dtype=torch.float32, device=device
        )
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(count)
        return torch.clamp(count / get_world_size(), min=1).item()

    def _v_losses(self, outputs, targets, suffix=""):
        indices = self.matcher(outputs, targets)["indices"]
        device = outputs["pred_apex"].device
        batch_index, source_index = self._src_indices(indices, device)
        if len(source_index) == 0:
            zero = outputs["pred_apex"].sum() * 0 + outputs["pred_rays"].sum() * 0
            return {f"loss_apex{suffix}": zero, f"loss_arm{suffix}": zero}
        predicted_apex = outputs["pred_apex"][batch_index, source_index]
        predicted_arms = outputs["pred_rays"][batch_index, source_index]
        target_apex = self._target_values(targets, indices, "apex", device)
        target_arms = self._target_values(targets, indices, "rays", device)
        normalizer = self._num_boxes(targets, device)
        apex_loss = F.smooth_l1_loss(predicted_apex, target_apex, reduction="none").sum() / normalizer
        arm_distance, _ = unordered_ray_distance(predicted_arms, target_arms)
        arm_loss = arm_distance.sum() / normalizer
        return {
            f"loss_apex{suffix}": apex_loss * self.apex_weight,
            f"loss_arm{suffix}": arm_loss * self.arm_weight,
        }

    def forward(self, outputs, targets, **kwargs):
        losses = self.base_criterion(outputs, targets, **kwargs)
        hbb_tokens = ("loss_bbox", "loss_giou", "loss_fgl", "loss_ddf")
        losses = {
            key: value * self.hbb_aux_multiplier if key.startswith(hbb_tokens) else value
            for key, value in losses.items()
        }
        losses.update(self._v_losses(outputs, targets))
        if self.auxiliary_v_losses:
            for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
                if "pred_apex" in auxiliary:
                    losses.update(self._v_losses(auxiliary, targets, suffix=f"_aux_{index}"))
        return losses
