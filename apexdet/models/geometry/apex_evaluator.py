"""Confidence-ranked point AP for apex localization in original-image pixels."""

from __future__ import annotations

import math

import numpy as np
import torch


def _array(value, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _labels(value, count: int, name: str) -> np.ndarray:
    result = _array(value, name)
    if result.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},)")
    if not np.equal(result, np.floor(result)).all():
        raise ValueError(f"{name} must contain integer class labels")
    return result


def _prepare_records(records):
    prepared = []
    seen_image_ids = set()
    for record_index, record in enumerate(records):
        prefix = f"record {record_index}"
        image_id = _array(record["image_id"], f"{prefix} image_id")
        if image_id.size != 1 or float(image_id.reshape(-1)[0]) != math.floor(float(image_id.reshape(-1)[0])):
            raise ValueError(f"{prefix} image_id must be a scalar integer")
        image_id = int(image_id.reshape(-1)[0])
        if image_id in seen_image_ids:
            raise ValueError(f"duplicate image_id: {image_id}")
        seen_image_ids.add(image_id)

        scores = _array(record["scores"], f"{prefix} scores")
        if scores.ndim != 1 or ((scores < 0) | (scores > 1)).any():
            raise ValueError(f"{prefix} scores must be a vector of probabilities in [0, 1]")
        apex = _array(record["apex"], f"{prefix} apex")
        target_apex = _array(record["target_apex"], f"{prefix} target_apex")
        if apex.shape != (len(scores), 2):
            raise ValueError(f"{prefix} apex must have shape ({len(scores)}, 2)")
        if target_apex.ndim != 2 or target_apex.shape[1] != 2:
            raise ValueError(f"{prefix} target_apex must have shape (N, 2)")
        image_size = _array(record["image_size"], f"{prefix} image_size")
        if image_size.shape != (2,) or (image_size <= 0).any():
            raise ValueError(f"{prefix} image_size must be positive [width, height]")
        labels = _labels(record["labels"], len(scores), f"{prefix} labels")
        target_labels = _labels(record["target_labels"], len(target_apex), f"{prefix} target_labels")
        with np.errstate(over="ignore", invalid="ignore"):
            delta = apex[:, None, :] - target_apex[None, :, :]
            distances = np.hypot(delta[..., 0], delta[..., 1])
        if not np.isfinite(distances).all():
            raise ValueError(f"{prefix} pairwise apex distances must be finite")
        prepared.append({
            "scores": scores,
            "labels": labels,
            "target_labels": target_labels,
            "distances": distances,
        })
    return prepared


def _ap101(true_positives: np.ndarray | list[bool], total_gt: int) -> float:
    if total_gt == 0 or len(true_positives) == 0:
        return 0.0
    # Keep this reduction in Python. The equivalent NumPy cumsum/searchsorted
    # path intermittently segfaults in long WSL validation runs, while this
    # implementation preserves the same monotone recall and 101-point AP.
    cumulative_tp = 0
    recall = []
    precision = []
    flags = true_positives.tolist() if isinstance(true_positives, np.ndarray) else true_positives
    for rank, flag in enumerate(flags, start=1):
        cumulative_tp += int(bool(flag))
        recall.append(cumulative_tp / total_gt)
        precision.append(cumulative_tp / rank)
    envelope = [0.0] * len(precision)
    running_max = 0.0
    for index in range(len(precision) - 1, -1, -1):
        running_max = max(running_max, precision[index])
        envelope[index] = running_max
    values = []
    recall_index = 0
    for sample_index in range(101):
        target_recall = sample_index / 100.0
        while recall_index < len(recall) and recall[recall_index] < target_recall:
            recall_index += 1
        values.append(envelope[recall_index] if recall_index < len(envelope) else 0.0)
    return float(sum(values) / len(values))


def evaluate_apex_records(records, radii_px=(8.0, 16.0), confidence_threshold=0.3) -> dict:
    """Evaluate pure apex localization from ``DirectVScoreV2Evaluator.records``.

    Records already contain the postprocessor/evaluator prediction limit (normally
    top 100), original-image pixel coordinates, labels, and confidence scores.
    This function applies no extra truncation and never reads arm or box fields.
    AP and AR use every retained score; precision/recall/F1 use score >= the
    supplied threshold. All values are fractions in [0, 1].
    """
    try:
        radii = tuple(float(radius) for radius in radii_px)
        confidence_threshold = float(confidence_threshold)
    except (TypeError, ValueError) as error:
        raise ValueError("radii_px and confidence_threshold must be numeric") from error
    if not radii or any(not math.isfinite(radius) or radius <= 0 for radius in radii):
        raise ValueError("radii_px must contain positive finite pixel radii")
    if len(set(radii)) != len(radii):
        raise ValueError("radii_px must not contain duplicates")
    if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be finite and in [0, 1]")

    # Keep the confidence-ranked matching loop in Python too: repeated tiny
    # NumPy boolean ufuncs have also segfaulted during long WSL evaluations.
    # Distances are unchanged float64 values; list conversion does no rounding.
    prepared = [
        {key: value.tolist() for key, value in record.items()}
        for record in _prepare_records(records)
    ]
    ranked = [
        (float(score), record_index, prediction_index)
        for record_index, record in enumerate(prepared)
        for prediction_index, score in enumerate(record["scores"])
    ]
    # Python's sort is stable: ties retain record order, then prediction order.
    ranked.sort(key=lambda row: row[0], reverse=True)
    total_gt = sum(len(record["target_labels"]) for record in prepared)
    fixed_count = sum(score >= confidence_threshold for score, _, _ in ranked)
    by_radius = {}
    for radius in radii:
        used = [[False] * len(record["target_labels"]) for record in prepared]
        true_positives = [False] * len(ranked)
        for rank, (_, record_index, prediction_index) in enumerate(ranked):
            record = prepared[record_index]
            distances = record["distances"][prediction_index]
            label = record["labels"][prediction_index]
            target_index = None
            nearest_distance = math.inf
            for candidate, distance in enumerate(distances):
                if (not used[record_index][candidate]
                        and label == record["target_labels"][candidate]
                        and distance <= radius and distance < nearest_distance):
                    target_index = candidate
                    nearest_distance = distance
            if target_index is not None:
                # Strict '<' above preserves original-GT-index ties.
                used[record_index][target_index] = True
                true_positives[rank] = True
        tp = sum(true_positives)
        fixed_tp = sum(true_positives[:fixed_count])
        fixed_fp = fixed_count - fixed_tp
        fixed_fn = total_gt - fixed_tp
        by_radius[f"{radius:g}"] = {
            "radius_px": radius,
            "AP": _ap101(true_positives, total_gt),
            "AR": tp / total_gt if total_gt else 0.0,
            "all_scores": {"TP": tp, "FP": len(ranked) - tp, "FN": total_gt - tp},
            "at_confidence": {
                "threshold": confidence_threshold,
                "precision": fixed_tp / fixed_count if fixed_count else 0.0,
                "recall": fixed_tp / total_gt if total_gt else 0.0,
                "F1": 2 * fixed_tp / (2 * fixed_tp + fixed_fp + fixed_fn) if (2 * fixed_tp + fixed_fp + fixed_fn) else 0.0,
                "TP": fixed_tp,
                "FP": fixed_fp,
                "FN": fixed_fn,
            },
        }
    return {
        "schema": "apex_point_eval.v1",
        "version": 1,
        "protocol": {
            "coordinates": "original_image_pixels",
            "threshold_type": "fixed_pixel_radius; not image-normalized",
            "matching": "class_aware_confidence_descending_greedy_nearest_unmatched_within_radius",
            "distance_boundary": "distance <= radius_px",
            "prediction_limit": "inherited_from_records; no_additional_truncation",
            "prediction_ties": "stable_record_order_then_prediction_index",
            "target_distance_ties": "target_index_ascending",
            "AP": "101_point_interpolated_precision; all_retained_scores",
            "AR": "recall_at_all_retained_scores_and_inherited_prediction_limit",
            "fixed_confidence": "score >= confidence_threshold",
            "arms_used": False,
            "boxes_used": False,
        },
        "radii_px": list(radii),
        "confidence_threshold": confidence_threshold,
        "counts": {
            "images": len(prepared),
            "ground_truth_instances": total_gt,
            "negative_images": sum(len(record["target_labels"]) == 0 for record in prepared),
            "predictions": len(ranked),
            "predictions_at_confidence": fixed_count,
        },
        "by_radius_px": by_radius,
    }
