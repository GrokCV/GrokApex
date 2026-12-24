"""Isolated distributional apex regression sidecar for V-Head v0."""

from .criterion import DistributionalApexCriterion
from .distribution import (
    TwoBinTargets,
    distribution_integral,
    make_apex_bin_centers,
    normalized_two_bin_dfl,
    two_bin_targets,
)
from .model import DistributionalApexRegressor
from .runtime import evaluate_vhead_apex_dr, grouped_loss_values

__all__ = [
    "DistributionalApexRegressor",
    "TwoBinTargets",
    "DistributionalApexCriterion",
    "distribution_integral",
    "evaluate_vhead_apex_dr",
    "grouped_loss_values",
    "make_apex_bin_centers",
    "normalized_two_bin_dfl",
    "two_bin_targets",
]
