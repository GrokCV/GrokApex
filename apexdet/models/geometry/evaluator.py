"""Direct V-score v2 and confidence-ranked VAP evaluation."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .geometry import (
    arm_diagnostics,
    direct_similarity_v2,
    direct_similarity_v3,
    directed_angle_error,
)


def rectangular_assignment(cost: torch.Tensor) -> tuple[list[int], list[int]]:
    """Exact rectangular assignment, including crowded extended SWIM images.

    Keep the historical dynamic program for small matrices. Its state count
    is exponential, so use the polynomial Hungarian solver when the smaller
    dimension exceeds the old dataset's limit of 12 instances.
    """
    rows, columns = cost.shape
    if rows == 0 or columns == 0:
        return [], []
    if min(rows, columns) > 12:
        from scipy.optimize import linear_sum_assignment

        row_indices, column_indices = linear_sum_assignment(cost.detach().cpu().double().numpy())
        return row_indices.tolist(), column_indices.tolist()
    transposed = rows < columns
    values = cost.t().tolist() if transposed else cost.tolist()
    row_count, column_count = len(values), len(values[0])
    full_mask = (1 << column_count) - 1
    states: dict[int, tuple[float, tuple[tuple[int, int], ...]]] = {0: (0.0, ())}
    for row_index in range(row_count):
        next_states = dict(states)
        for mask, (current_cost, pairs) in states.items():
            for column_index in range(column_count):
                bit = 1 << column_index
                if mask & bit:
                    continue
                next_mask = mask | bit
                candidate = current_cost + float(values[row_index][column_index])
                previous = next_states.get(next_mask)
                if previous is None or candidate < previous[0]:
                    next_states[next_mask] = (
                        candidate,
                        pairs + ((row_index, column_index),),
                    )
        states = next_states
    pairs = states[full_mask][1]
    if transposed:
        return [column for row, column in pairs], [row for row, column in pairs]
    return [row for row, column in pairs], [column for row, column in pairs]


class DirectVScoreV2Evaluator:
    def __init__(
        self,
        tau_apex: float = 0.02,
        tau_theta_degrees: float = 10.0,
        match_thresholds=None,
        max_predictions: int = 100,
        confidence_threshold: float = 0.5,
        confidence_thresholds=None,
    ):
        self.tau_apex = float(tau_apex)
        self.tau_theta_radians = math.radians(tau_theta_degrees)
        self.match_thresholds = (
            np.arange(0.50, 0.96, 0.05) if match_thresholds is None else np.asarray(match_thresholds)
        )
        self.max_predictions = max_predictions
        self.confidence_threshold = float(confidence_threshold)
        self.confidence_thresholds = (
            np.arange(0.1, 1.0, 0.1)
            if confidence_thresholds is None
            else np.asarray(confidence_thresholds, dtype=np.float64)
        )
        self.records = []
        self._prediction_rows = None

    direct_vscore_version = "v2"

    def _similarity(self, predicted_apex, predicted_arms, target_apex, target_arms, image_size):
        return direct_similarity_v2(
            predicted_apex,
            predicted_arms,
            target_apex,
            target_arms,
            image_size,
            self.tau_apex,
            self.tau_theta_radians,
        )

    def _choose_arm_pairing(self, angle_matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return paired error and target swap for v2-compatible diagnostics."""
        identity = angle_matrix[0, 0] + angle_matrix[1, 1]
        swapped = angle_matrix[0, 1] + angle_matrix[1, 0]
        use_swap = swapped < identity
        return torch.minimum(identity, swapped), use_swap

    def _arm_pairing_cost(self, angle_matrix: torch.Tensor) -> torch.Tensor:
        """Cost used by diagnostic rectangular assignment for this score version."""
        identity = angle_matrix[0, 0] + angle_matrix[1, 1]
        swapped = angle_matrix[0, 1] + angle_matrix[1, 0]
        return torch.minimum(identity, swapped) / (2 * math.pi)

    def reset(self):
        self.records.clear()
        self._prediction_rows = None

    def _prepare_similarities(self):
        """Cache geometry/class similarity once for all VAP thresholds."""
        for record in self.records:
            if "_similarity" in record:
                continue
            if len(record["target_labels"]) == 0:
                record["_similarity"] = torch.empty(len(record["scores"]), 0)
                continue
            similarity = self._similarity(
                record["apex"],
                record["rays"],
                record["target_apex"],
                record["target_arms"],
                record["image_size"],
            )
            label_mask = record["labels"][:, None] == record["target_labels"][None, :]
            record["_similarity"] = torch.where(
                label_mask, similarity, torch.full_like(similarity, -1)
            )
            record["_max_similarity"] = record["_similarity"].max(dim=1).values
        if self._prediction_rows is None:
            prediction_rows = []
            for record_index, record in enumerate(self.records):
                # Convert in bulk instead of allocating a scalar Tensor for
                # every retained prediction during full-set CPU ranking.
                for local_index, confidence in enumerate(record["scores"].tolist()):
                    prediction_rows.append((confidence, record_index, local_index))
            prediction_rows.sort(reverse=True, key=lambda row: row[0])
            self._prediction_rows = prediction_rows

    def update(self, predictions, targets):
        self._prediction_rows = None
        for prediction, target in zip(predictions, targets):
            width_height = target["orig_size"].detach().cpu().float()
            target_apex = target["apex"].detach().cpu().float()
            if target.get("apex_normalized", False):
                target_apex = target_apex * width_height
            order = prediction["scores"].detach().cpu().argsort(descending=True)[: self.max_predictions]
            self.records.append(
                {
                    "image_id": int(target["image_id"]),
                    "image_size": width_height,
                    "target_apex": target_apex,
                    "target_arms": target["rays"].detach().cpu().float(),
                    "target_labels": target["labels"].detach().cpu().long(),
                    "scores": prediction["scores"].detach().cpu().float()[order],
                    "labels": prediction["labels"].detach().cpu().long()[order],
                    "apex": prediction["apex"].detach().cpu().float()[order],
                    "rays": prediction["rays"].detach().cpu().float()[order],
                }
            )

    @staticmethod
    def _interpolated_ap(recall: np.ndarray, precision: np.ndarray) -> float:
        samples = np.linspace(0, 1, 101)
        values = []
        for threshold in samples:
            candidates = precision[recall >= threshold]
            values.append(float(candidates.max()) if candidates.size else 0.0)
        return float(np.mean(values))

    def _evaluate_threshold(self, threshold: float) -> dict:
        total_gt = sum(len(record["target_labels"]) for record in self.records)
        matched = {record["image_id"]: set() for record in self.records}
        prediction_rows = self._prediction_rows or []
        true_positive_ranks = []
        similarities = []
        apex_errors, arm_errors_degrees = [], []
        opening_errors_degrees, heading_errors_degrees = [], []
        for global_rank, (_, record_index, prediction_index) in enumerate(prediction_rows):
            record = self.records[record_index]
            if len(record["target_labels"]) == 0:
                continue
            if float(record["_max_similarity"][prediction_index]) < threshold:
                continue
            scores = record["_similarity"][prediction_index].clone()
            for used_index in matched[record["image_id"]]:
                scores[used_index] = -1
            best_score, best_index = scores.max(0)
            if float(best_score) >= threshold:
                matched[record["image_id"]].add(int(best_index))
                true_positive_ranks.append(global_rank)
                similarities.append(float(best_score))
                predicted_apex = record["apex"][prediction_index]
                target_apex = record["target_apex"][best_index]
                image_scale = torch.sqrt(record["image_size"].prod()).clamp_min(1)
                apex_errors.append(float((predicted_apex - target_apex).norm() / image_scale))
                predicted_arms = record["rays"][prediction_index]
                target_arms = record["target_arms"][best_index]
                angle_matrix = torch.stack(
                    [
                        directed_angle_error(predicted_arms[i], target_arms[j])
                        for i in range(2) for j in range(2)
                    ]
                ).reshape(2, 2)
                paired_error, use_swap = self._choose_arm_pairing(angle_matrix)
                if not bool(use_swap):
                    paired_target = target_arms
                else:
                    paired_target = target_arms.flip(0)
                arm_errors_degrees.append(float(torch.rad2deg(paired_error / 2)))
                predicted_diag = arm_diagnostics(predicted_arms.unsqueeze(0))
                target_diag = arm_diagnostics(paired_target.unsqueeze(0))
                opening_errors_degrees.append(
                    float(torch.rad2deg((predicted_diag["opening"] - target_diag["opening"]).abs())[0])
                )
                if bool(predicted_diag["heading_valid"][0] and target_diag["heading_valid"][0]):
                    heading_errors_degrees.append(
                        float(torch.rad2deg(directed_angle_error(predicted_diag["heading"][0], target_diag["heading"][0])))
                    )
        if not prediction_rows or total_gt == 0:
            return {
                "ap": 0.0,
                "recall": 0.0,
                "mean_matched_vscore": 0.0,
                "mean_apex_error_normalized": 0.0,
                "mean_arm_error_degrees": 0.0,
                "mean_opening_error_degrees": 0.0,
                "mean_heading_error_degrees": 0.0,
            }
        if true_positive_ranks:
            tp = np.arange(1, len(true_positive_ranks) + 1, dtype=np.float64)
            recall = tp / total_gt
            precision = tp / (np.asarray(true_positive_ranks, dtype=np.float64) + 1)
        else:
            recall = np.zeros(0, dtype=np.float64)
            precision = np.zeros(0, dtype=np.float64)
        return {
            "ap": self._interpolated_ap(recall, precision),
            "recall": float(recall[-1]) if recall.size else 0.0,
            "mean_matched_vscore": float(np.mean(similarities)) if similarities else 0.0,
            "mean_apex_error_normalized": float(np.mean(apex_errors)) if apex_errors else 0.0,
            "mean_arm_error_degrees": float(np.mean(arm_errors_degrees)) if arm_errors_degrees else 0.0,
            "mean_opening_error_degrees": float(np.mean(opening_errors_degrees)) if opening_errors_degrees else 0.0,
            "mean_heading_error_degrees": float(np.mean(heading_errors_degrees)) if heading_errors_degrees else 0.0,
        }

    def _raw_diagnostics(self) -> dict:
        """Report confidence-filtered errors without a V-score acceptance gate."""
        total_gt = sum(len(record["target_labels"]) for record in self.records)
        total_predictions = 0
        classification_hits = 0
        matched_count = 0
        apex_pixels, apex_normalized = [], []
        arm_degrees, opening_degrees, heading_degrees = [], [], []

        for record in self.records:
            prediction_indices = torch.where(record["scores"] >= self.confidence_threshold)[0]
            total_predictions += len(prediction_indices)
            if len(prediction_indices) == 0 or len(record["target_labels"]) == 0:
                continue

            predicted_apex = record["apex"][prediction_indices]
            predicted_arms = record["rays"][prediction_indices]
            predicted_labels = record["labels"][prediction_indices]
            classification_hits += min(
                int((predicted_labels[:, None] == record["target_labels"][None, :]).any(dim=1).sum()),
                len(record["target_labels"]),
            )
            target_apex = record["target_apex"]
            target_arms = record["target_arms"]
            image_scale = torch.sqrt(record["image_size"].prod()).clamp_min(1)
            apex_cost = torch.cdist(predicted_apex, target_apex) / image_scale
            arm_cost = torch.empty(len(predicted_arms), len(target_arms))
            for prediction_index in range(len(predicted_arms)):
                for target_index in range(len(target_arms)):
                    angles = torch.stack(
                        [
                            directed_angle_error(predicted_arms[prediction_index, i], target_arms[target_index, j])
                            for i in range(2) for j in range(2)
                        ]
                    ).reshape(2, 2)
                    arm_cost[prediction_index, target_index] = self._arm_pairing_cost(angles)
            label_ok = predicted_labels[:, None] == record["target_labels"][None, :]
            combined_cost = apex_cost + arm_cost
            combined_cost = torch.where(label_ok, combined_cost, torch.full_like(combined_cost, 1e6))
            rows, columns = rectangular_assignment(combined_cost)

            for prediction_index, target_index in zip(rows, columns):
                if not bool(label_ok[prediction_index, target_index]):
                    continue
                matched_count += 1
                pixel_error = (predicted_apex[prediction_index] - target_apex[target_index]).norm()
                apex_pixels.append(float(pixel_error))
                apex_normalized.append(float(pixel_error / image_scale))
                prediction = predicted_arms[prediction_index]
                target = target_arms[target_index]
                angles = torch.stack(
                    [directed_angle_error(prediction[i], target[j]) for i in range(2) for j in range(2)]
                ).reshape(2, 2)
                paired_error, use_swap = self._choose_arm_pairing(angles)
                if not bool(use_swap):
                    paired_target = target
                else:
                    paired_target = target.flip(0)
                arm_degrees.append(float(torch.rad2deg(paired_error / 2)))
                predicted_diag = arm_diagnostics(prediction.unsqueeze(0))
                target_diag = arm_diagnostics(paired_target.unsqueeze(0))
                opening_degrees.append(
                    float(torch.rad2deg((predicted_diag["opening"] - target_diag["opening"]).abs())[0])
                )
                if bool(predicted_diag["heading_valid"][0] and target_diag["heading_valid"][0]):
                    heading_degrees.append(
                        float(torch.rad2deg(directed_angle_error(predicted_diag["heading"][0], target_diag["heading"][0])))
                    )

        def statistics(values):
            if not values:
                return {"mean": None, "median": None, "p90": None}
            array = np.asarray(values, dtype=np.float64)
            return {
                "mean": float(np.mean(array)),
                "median": float(np.median(array)),
                "p90": float(np.percentile(array, 90)),
            }

        apex_pixels_stats = statistics(apex_pixels)
        apex_normalized_stats = statistics(apex_normalized)

        def mean_or_none(values):
            return float(np.mean(values)) if values else None

        return {
            "confidence_threshold": self.confidence_threshold,
            "classification_recall": classification_hits / total_gt if total_gt else 0.0,
            "classification_precision": classification_hits / total_predictions if total_predictions else 0.0,
            "matched_instances": matched_count,
            "predictions_above_threshold": total_predictions,
            "mean_apex_error_pixels": apex_pixels_stats["mean"],
            "median_apex_error_pixels": apex_pixels_stats["median"],
            "p90_apex_error_pixels": apex_pixels_stats["p90"],
            "mean_apex_error_normalized": apex_normalized_stats["mean"],
            "median_apex_error_normalized": apex_normalized_stats["median"],
            "p90_apex_error_normalized": apex_normalized_stats["p90"],
            "mean_arm_error_degrees": mean_or_none(arm_degrees),
            "mean_opening_error_degrees": mean_or_none(opening_degrees),
            "mean_heading_error_degrees": mean_or_none(heading_degrees),
        }

    def _confidence_sweep(self) -> list[dict]:
        """Confidence-only diagnostics; thresholds are reported, never selected."""
        total_gt = sum(len(record["target_labels"]) for record in self.records)
        negative_records = [record for record in self.records if len(record["target_labels"]) == 0]
        rows = []
        for threshold in self.confidence_thresholds:
            threshold = float(threshold)
            total_predictions = 0
            classification_hits = 0
            false_v_predictions = 0
            negative_images_with_false_v = 0
            for record in self.records:
                indices = torch.where(record["scores"] >= threshold)[0]
                prediction_count = int(len(indices))
                total_predictions += prediction_count
                if len(record["target_labels"]) == 0:
                    false_v_predictions += prediction_count
                    negative_images_with_false_v += int(prediction_count > 0)
                    continue
                if prediction_count == 0:
                    continue
                predicted_labels = record["labels"][indices]
                classification_hits += min(
                    int(
                        (predicted_labels[:, None] == record["target_labels"][None, :])
                        .any(dim=1)
                        .sum()
                    ),
                    len(record["target_labels"]),
                )
            rows.append(
                {
                    "confidence_threshold": threshold,
                    "classification_precision": (
                        classification_hits / total_predictions if total_predictions else 0.0
                    ),
                    "classification_recall": (
                        classification_hits / total_gt if total_gt else 0.0
                    ),
                    "predictions_above_threshold": total_predictions,
                    "classification_hits": classification_hits,
                    "false_v_predictions_on_negatives": false_v_predictions,
                    "negative_images_with_false_v": negative_images_with_false_v,
                    "negative_false_v_image_rate": (
                        negative_images_with_false_v / len(negative_records)
                        if negative_records else 0.0
                    ),
                }
            )
        return rows

    def summarize(self) -> dict:
        self._prepare_similarities()
        per_threshold = {
            f"{threshold:.2f}": self._evaluate_threshold(float(threshold))
            for threshold in self.match_thresholds
        }
        aps = [values["ap"] for values in per_threshold.values()]
        negative_records = [record for record in self.records if len(record["target_labels"]) == 0]
        false_v_counts = [
            int((record["scores"] >= self.confidence_threshold).sum())
            for record in negative_records
        ]
        result = {
            "direct_vscore_version": self.direct_vscore_version,
            "tau_apex": self.tau_apex,
            "tau_theta_degrees": math.degrees(self.tau_theta_radians),
            "threshold_values": [round(float(value), 2) for value in self.match_thresholds],
            "matching": "confidence_descending_greedy_one_to_one",
            "VAP": float(np.mean(aps)) if aps else 0.0,
            "VAP50": per_threshold.get("0.50", {}).get("ap", 0.0),
            "VAP75": per_threshold.get("0.75", {}).get("ap", 0.0),
            "thresholds": per_threshold,
            "images": len(self.records),
            "ground_truth_instances": sum(len(record["target_labels"]) for record in self.records),
            "negative_images": len(negative_records),
            "false_v_confidence_threshold": self.confidence_threshold,
            "false_v_predictions_on_negatives": int(sum(false_v_counts)),
            "negative_images_with_false_v": int(sum(count > 0 for count in false_v_counts)),
            "negative_false_v_image_rate": (
                float(sum(count > 0 for count in false_v_counts) / len(negative_records))
                if negative_records else 0.0
            ),
            "confidence_sweep": self._confidence_sweep(),
            "raw_diagnostics": self._raw_diagnostics(),
        }
        return result

    def save(self, path: Path) -> dict:
        result = self.summarize()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result


class DirectVScoreV3Evaluator(DirectVScoreV2Evaluator):
    """Canonical evaluator for the joint Gaussian ``v3_joint_gaussian`` score."""

    direct_vscore_version = "v3_joint_gaussian"

    def _similarity(self, predicted_apex, predicted_arms, target_apex, target_arms, image_size):
        return direct_similarity_v3(
            predicted_apex,
            predicted_arms,
            target_apex,
            target_arms,
            image_size,
            self.tau_apex,
            self.tau_theta_radians,
        )

    def _choose_arm_pairing(self, angle_matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tau = self.tau_theta_radians
        identity_energy = (angle_matrix[0, 0] / tau).square() + (angle_matrix[1, 1] / tau).square()
        swapped_energy = (angle_matrix[0, 1] / tau).square() + (angle_matrix[1, 0] / tau).square()
        use_swap = swapped_energy < identity_energy
        identity_angle = angle_matrix[0, 0] + angle_matrix[1, 1]
        swapped_angle = angle_matrix[0, 1] + angle_matrix[1, 0]
        return torch.where(use_swap, swapped_angle, identity_angle), use_swap

    def _arm_pairing_cost(self, angle_matrix: torch.Tensor) -> torch.Tensor:
        tau = self.tau_theta_radians
        identity = (angle_matrix[0, 0] / tau).square() + (angle_matrix[1, 1] / tau).square()
        swapped = (angle_matrix[0, 1] / tau).square() + (angle_matrix[1, 0] / tau).square()
        return torch.minimum(identity, swapped)


def make_direct_vscore_evaluator(version: str = "v2", **kwargs):
    """Build an evaluator by explicit version without changing v2 defaults."""
    if version == "v2":
        return DirectVScoreV2Evaluator(**kwargs)
    if version == "v3_joint_gaussian":
        return DirectVScoreV3Evaluator(**kwargs)
    raise ValueError(f"unsupported direct_vscore_version: {version!r}")
