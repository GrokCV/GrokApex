"""Runtime adapters that keep stock V-head evaluation semantics unchanged."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..geometry.evaluator import DirectVScoreV2Evaluator, DirectVScoreV3Evaluator
from ..geometry.runtime import (
    move_targets,
    prediction_from_ground_truth,
    validation_loss_forward,
)


def grouped_loss_values(loss_dict) -> dict[str, float]:
    values = {key: float(value.detach()) for key, value in loss_dict.items()}
    decoded_apex = sum(
        value
        for key, value in values.items()
        if key.startswith("loss_apex") and not key.startswith("loss_apex_dist")
    )
    distribution = sum(
        value for key, value in values.items() if key.startswith("loss_apex_dist")
    )
    return {
        "total": sum(values.values()),
        "classification": sum(
            value
            for key, value in values.items()
            if key.startswith(("loss_vfl", "loss_focal"))
        ),
        "apex": decoded_apex,
        "apex_distribution": distribution,
        "arm": sum(
            value for key, value in values.items() if key.startswith("loss_arm")
        ),
        "hbb_auxiliary": sum(
            value
            for key, value in values.items()
            if key.startswith(("loss_bbox", "loss_giou", "loss_fgl", "loss_ddf"))
        ),
    }


def evaluate_vhead_apex_dr(
    model,
    postprocessor,
    data_loader,
    device,
    evaluator_config=None,
    gt_as_prediction=False,
    max_batches=None,
    amp=False,
    criterion=None,
    loss_context=None,
):
    preceding_train = None
    if criterion is not None and hasattr(criterion, "distribution_diagnostics"):
        preceding_train = criterion.distribution_diagnostics(cumulative=True)
        criterion.reset_distribution_diagnostics()
    metrics = _evaluate_with_apex_diagnostics(
        model, postprocessor, data_loader, device, evaluator_config,
        gt_as_prediction=gt_as_prediction, max_batches=max_batches, amp=amp,
        criterion=criterion, loss_context=loss_context,
    )
    if criterion is not None and hasattr(criterion, "distribution_diagnostics"):
        metrics["distribution_diagnostics"] = criterion.distribution_diagnostics(
            cumulative=True
        )
        if preceding_train and preceding_train.get("forwards", 0):
            metrics["preceding_train_distribution_diagnostics"] = preceding_train
        criterion.reset_distribution_diagnostics()
    return metrics


class ApexDRDirectVScoreEvaluator(DirectVScoreV2Evaluator):
    """Stock VAP plus the frozen fixed-pair apex CDF diagnostics."""

    @staticmethod
    def _statistics(values):
        if not values:
            return {"count": 0, "mean": None, "median": None, "p90": None, "p95": None}
        array = np.asarray(values, dtype=np.float64)
        return {
            "count": int(array.size),
            "mean": float(array.mean()),
            "median": float(np.median(array)),
            "p90": float(np.percentile(array, 90)),
            "p95": float(np.percentile(array, 95)),
        }

    def fixed_pair_apex_diagnostics(self) -> dict:
        self._prepare_similarities()
        errors_px, errors_norm = [], []
        matched = 0
        for record in self.records:
            if len(record["target_labels"]) == 0:
                continue
            used = set()
            size = record["image_size"]
            scale = torch.sqrt(size.prod()).clamp_min(1.0)
            for prediction_index in torch.argsort(record["scores"], descending=True).tolist():
                scores = record["_similarity"][prediction_index].clone()
                for target_index in used:
                    scores[target_index] = -1
                best_score, target_index = scores.max(0)
                if float(best_score) < 0.5:
                    continue
                target_index = int(target_index)
                used.add(target_index)
                if float(record["scores"][prediction_index]) < self.confidence_threshold:
                    continue
                pixel_error = (record["apex"][prediction_index] - record["target_apex"][target_index]).norm()
                errors_px.append(float(pixel_error))
                errors_norm.append(float(pixel_error / scale))
                matched += 1
        normalized = np.asarray(errors_norm, dtype=np.float64)
        return {
            "association": "official VAP50 greedy fixed pair, score-descending, maxDets=100",
            "matched_instances": matched,
            "apex_pixels": self._statistics(errors_px),
            "apex_normalized": self._statistics(errors_norm),
            "normalized_pass_rates": {
                f"{threshold:.3f}": float((normalized <= threshold).mean()) if matched else 0.0
                for threshold in (0.01, 0.015, 0.02, 0.025, 0.03)
            },
        }


class ApexDRDirectVScoreV3Evaluator(DirectVScoreV3Evaluator):
    """Apex-DR diagnostics using the canonical joint-Gaussian V3 score."""

    _statistics = staticmethod(ApexDRDirectVScoreEvaluator._statistics)
    fixed_pair_apex_diagnostics = ApexDRDirectVScoreEvaluator.fixed_pair_apex_diagnostics


@torch.no_grad()
def _evaluate_with_apex_diagnostics(
    model,
    postprocessor,
    data_loader,
    device,
    evaluator_config=None,
    gt_as_prediction=False,
    max_batches=None,
    amp=False,
    criterion=None,
    loss_context=None,
):
    evaluator_kwargs = dict(evaluator_config or {})
    version = evaluator_kwargs.pop("direct_vscore_version", "v2")
    if version == "v2":
        evaluator_type = ApexDRDirectVScoreEvaluator
    elif version == "v3_joint_gaussian":
        evaluator_type = ApexDRDirectVScoreV3Evaluator
    else:
        raise ValueError(f"unsupported direct_vscore_version: {version!r}")
    evaluator = evaluator_type(**evaluator_kwargs)
    grouped_loss_sums = defaultdict(float)
    component_loss_sums = defaultdict(float)
    loss_batches = 0
    if model is not None:
        model.eval()
    if criterion is not None:
        criterion.eval()
    for batch_index, (samples, targets) in enumerate(data_loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        targets_device = move_targets(targets, device)
        if gt_as_prediction:
            predictions = [prediction_from_ground_truth(target) for target in targets_device]
        else:
            samples_device = samples.to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp and device.type == "cuda",
            ):
                outputs = model(samples_device)
            if criterion is not None:
                context = {
                    "epoch": 0,
                    "step": 0,
                    "global_step": 0,
                    "epoch_step": max(len(data_loader), 1),
                    **(loss_context or {}),
                }
                loss_outputs = validation_loss_forward(model, samples_device, device, amp)
                with torch.autocast(device_type=device.type, enabled=False):
                    loss_dict = criterion(loss_outputs, targets_device, **context)
                grouped = grouped_loss_values(loss_dict)
                for key, value in grouped.items():
                    grouped_loss_sums[key] += value
                for key, value in loss_dict.items():
                    component_loss_sums[key] += float(value.detach())
                loss_batches += 1
            original_sizes = torch.stack([target["orig_size"] for target in targets_device])
            predictions = postprocessor(outputs, original_sizes)
        evaluator.update(predictions, targets_device)
    result = evaluator.summarize()
    if result.get("direct_vscore_version") != evaluator.direct_vscore_version:
        raise RuntimeError("evaluator version marker changed during summarization")
    result["fixed_pair_apex_diagnostics"] = evaluator.fixed_pair_apex_diagnostics()
    if criterion is not None:
        denominator = max(loss_batches, 1)
        result["validation_loss"] = {
            "batches": loss_batches,
            **{key: value / denominator for key, value in grouped_loss_sums.items()},
            "components": {
                key: value / denominator for key, value in component_loss_sums.items()
            },
        }
    return result
