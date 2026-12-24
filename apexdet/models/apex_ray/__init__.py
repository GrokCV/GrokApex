"""Opt-in decoder-integrated Apex–Ray model and sampler."""

from .model import ApexDet
from .criterion import ApexRayCriterion
from .decoder import ApexRayDecoderState, ApexRayDecoder
from .query_initialization import DenseApexRayProposalHead, initialize_apex_anchored_queries
from .position_embedding import (
    ApexRayPositionEmbedding,
    build_apex_ray_descriptor,
    apex_ray_descriptor,
)
from .rcga import RayConditionedGeometricAttention, GeometricAttentionOutput
from .wake_obb import WakeOBBMatcher, wake_obb_regression_loss

__all__ = [
    "ApexDet",
    "ApexRayCriterion",
    "DenseApexRayProposalHead",
    "ApexRayDecoderState",
    "ApexRayDecoder",
    "initialize_apex_anchored_queries",
    "RayConditionedGeometricAttention",
    "GeometricAttentionOutput",
    "ApexRayPositionEmbedding",
    "apex_ray_descriptor",
    "build_apex_ray_descriptor",
    "WakeOBBMatcher",
    "wake_obb_regression_loss",
]
