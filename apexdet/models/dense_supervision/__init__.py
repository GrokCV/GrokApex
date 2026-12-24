"""CenterNet-style dense moving-V detector (Dense CenterV).

This package deliberately contains no D-FINE decoder, object queries or
Hungarian matching.  It consumes the HGNetv2 + HybridEncoder feature pyramid
and predicts a dense apex heatmap, sub-pixel offset and two directed rays.
"""

from .criterion import DenseCenterVCriterion
from .model import DenseCenterV
from .postprocessor import DenseCenterVPostProcessor
from .targets import (
    compute_gaussian_radius,
    decode_grid_coordinates,
    generate_dense_targets,
    normalized_apex_to_grid,
)

__all__ = [
    "DenseCenterV",
    "DenseCenterVCriterion",
    "DenseCenterVPostProcessor",
    "compute_gaussian_radius",
    "decode_grid_coordinates",
    "generate_dense_targets",
    "normalized_apex_to_grid",
]
