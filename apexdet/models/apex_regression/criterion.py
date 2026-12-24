"""V-Head v0 criterion plus the frozen Apex-DR v1 distribution loss."""

from __future__ import annotations

import copy

import torch

from ...core import register
from ..geometry.criterion import AuxiliaryGeometryCriterion
from ..geometry.geometry import inverse_sigmoid
from .distribution import make_apex_bin_centers, normalized_two_bin_dfl


@register()
class DistributionalApexCriterion(AuxiliaryGeometryCriterion):
    __inject__ = ["base_criterion"]

    def __init__(
        self,
        base_criterion,
        apex_weight: float = 5.0,
        arm_weight: float = 2.0,
        hbb_aux_multiplier: float = 0.25,
        auxiliary_v_losses: bool = True,
        apex_dist_weight: float = 0.25,
        apex_bins: int = 33,
        apex_support_radius: float = 10.5,
        apex_bin_gamma: float = 2.0,
    ):
        super().__init__(
            base_criterion=base_criterion,
            apex_weight=apex_weight,
            arm_weight=arm_weight,
            hbb_aux_multiplier=hbb_aux_multiplier,
            auxiliary_v_losses=auxiliary_v_losses,
        )
        self.apex_dist_weight = float(apex_dist_weight)
        self.apex_bins = int(apex_bins)
        self.apex_support_radius = float(apex_support_radius)
        self.apex_bin_gamma = float(apex_bin_gamma)
        self.register_buffer(
            "apex_bin_centers",
            make_apex_bin_centers(
                bins=self.apex_bins,
                radius=self.apex_support_radius,
                gamma=self.apex_bin_gamma,
            ),
        )
        self._last_distribution_diagnostics: dict = {}
        self.reset_distribution_diagnostics()
        self.last_distribution_match_indices = None

    def _distribution_loss(self, outputs, targets, indices, suffix=""):
        logits = outputs["pred_apex_dist_logits"]
        device = logits.device
        batch_index, source_index = self._src_indices(indices, device)
        if len(source_index) == 0:
            # Accumulate in FP32: a large, fully finite FP16 logits tensor can
            # overflow its reduction before multiplication by zero.
            zero = logits.float().sum() * 0.0
            diagnostics = {
                "axis_targets": 0,
                "unclipped": 0,
                "left_clipped": 0,
                "right_clipped": 0,
                "clip_rate": 0.0,
                "normalized_entropy": 0.0,
                "top1_mass": 0.0,
                "top2_mass": 0.0,
            }
        else:
            matched_logits = logits[batch_index, source_index]
            reference = outputs["v_ref_centers"][batch_index, source_index].float()
            target_apex = self._target_values(targets, indices, "apex", device).float()
            target_delta = inverse_sigmoid(target_apex) - inverse_sigmoid(reference)
            zero, diagnostics = normalized_two_bin_dfl(
                matched_logits, target_delta, self.apex_bin_centers
            )
        self._last_distribution_diagnostics[suffix or "main"] = diagnostics
        return {f"loss_apex_dist{suffix}": zero * self.apex_dist_weight}

    @staticmethod
    def _summarize_diagnostics(layers: dict) -> dict:
        total_axis_targets = sum(row["axis_targets"] for row in layers.values())
        total_left = sum(row["left_clipped"] for row in layers.values())
        total_right = sum(row["right_clipped"] for row in layers.values())
        weighted = {}
        for key in ("normalized_entropy", "top1_mass", "top2_mass"):
            weighted[key] = (
                sum(row[key] * row["axis_targets"] for row in layers.values())
                / total_axis_targets
                if total_axis_targets else 0.0
            )
        return {
            "layers": layers,
            "axis_targets": total_axis_targets,
            "left_clipped": total_left,
            "right_clipped": total_right,
            "clip_rate": (
                (total_left + total_right) / total_axis_targets
                if total_axis_targets else 0.0
            ),
            **weighted,
        }

    def reset_distribution_diagnostics(self) -> None:
        self._distribution_cumulative = {
            "forwards": 0,
            "axis_targets": 0,
            "left_clipped": 0,
            "right_clipped": 0,
            "entropy_axis_sum": 0.0,
            "top1_axis_sum": 0.0,
            "top2_axis_sum": 0.0,
        }

    def distribution_diagnostics(self, cumulative: bool = False) -> dict:
        if not cumulative:
            return self._summarize_diagnostics(
                copy.deepcopy(self._last_distribution_diagnostics)
            )
        totals = copy.deepcopy(self._distribution_cumulative)
        count = totals["axis_targets"]
        return {
            "forwards": totals["forwards"],
            "axis_targets": count,
            "left_clipped": totals["left_clipped"],
            "right_clipped": totals["right_clipped"],
            "clip_rate": (
                (totals["left_clipped"] + totals["right_clipped"]) / count
                if count else 0.0
            ),
            "normalized_entropy": totals["entropy_axis_sum"] / count if count else 0.0,
            "top1_mass": totals["top1_axis_sum"] / count if count else 0.0,
            "top2_mass": totals["top2_axis_sum"] / count if count else 0.0,
        }

    def forward(self, outputs, targets, **kwargs):
        losses = super().forward(outputs, targets, **kwargs)
        final_indices = self.matcher(outputs, targets)["indices"]
        self.last_distribution_match_indices = [
            (source.detach().cpu().clone(), target.detach().cpu().clone())
            for source, target in final_indices
        ]
        self._last_distribution_diagnostics = {}
        losses.update(self._distribution_loss(outputs, targets, final_indices))
        for index, auxiliary in enumerate(outputs.get("aux_outputs", [])):
            if "pred_apex_dist_logits" in auxiliary:
                losses.update(
                    self._distribution_loss(
                        auxiliary, targets, final_indices, suffix=f"_aux_{index}"
                    )
                )
        summary = self._summarize_diagnostics(self._last_distribution_diagnostics)
        count = summary["axis_targets"]
        cumulative = self._distribution_cumulative
        cumulative["forwards"] += 1
        cumulative["axis_targets"] += count
        cumulative["left_clipped"] += summary["left_clipped"]
        cumulative["right_clipped"] += summary["right_clipped"]
        cumulative["entropy_axis_sum"] += summary["normalized_entropy"] * count
        cumulative["top1_axis_sum"] += summary["top1_mass"] * count
        cumulative["top2_axis_sum"] += summary["top2_mass"] * count
        return losses
