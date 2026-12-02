"""Sampling feature extractors."""

from .motion import (
    CURVATURE_BIN_EDGES,
    CURVATURE_BIN_NAMES,
    CURVATURE_MAGNITUDE_EDGES,
    CURVATURE_MIN_ARC_M,
    MOTION_FEATURE_VERSION,
    SPEED_STATISTIC_NAMES,
    extract_motion_features,
)

__all__ = [
    "CURVATURE_BIN_EDGES",
    "CURVATURE_BIN_NAMES",
    "CURVATURE_MAGNITUDE_EDGES",
    "CURVATURE_MIN_ARC_M",
    "MOTION_FEATURE_VERSION",
    "SPEED_STATISTIC_NAMES",
    "extract_motion_features",
]
