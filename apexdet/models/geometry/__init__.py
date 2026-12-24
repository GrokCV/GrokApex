"""Minimum sidecar V-head v0 for D-FINE."""

from .criterion import AuxiliaryGeometryCriterion
from .dataset import (
    WakeShipDetection,
    VCompose,
    VConvertBoxes,
    VConvertPILImage,
    VCrop,
    VPad,
    VRandomHorizontalFlip,
    VRandomPhotometricDistort,
    VRandomVerticalFlip,
    VResize,
    VRotate,
    restore_v_geometry,
)
from .evaluator import DirectVScoreV2Evaluator, DirectVScoreV3Evaluator, make_direct_vscore_evaluator
from .vscore_v3_adapter import (
    direct_similarity_v3_numpy,
    direct_v3_joint_energy_numpy,
    v3_provenance,
)
from .matcher import WholeInstanceMatcher
from .model import AuxiliaryGeometryHead
from .postprocessor import ApexRayPostProcessor

__all__ = [
    "WakeShipDetection",
    "AuxiliaryGeometryHead",
    "DirectVScoreV2Evaluator",
    "DirectVScoreV3Evaluator",
    "make_direct_vscore_evaluator",
    "direct_similarity_v3_numpy",
    "direct_v3_joint_energy_numpy",
    "v3_provenance",
    "AuxiliaryGeometryCriterion",
    "WholeInstanceMatcher",
    "ApexRayPostProcessor",
    "restore_v_geometry",
]
