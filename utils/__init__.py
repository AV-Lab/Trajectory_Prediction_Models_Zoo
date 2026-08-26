#!/usr/bin/env python3
"""Shared utilities used across TrajZoo datasets and models."""

from .categories import CANONICAL_CLASSES, UNKNOWN, to_canonical
from .conversion import (
    first_non_null,
    optional_float,
    optional_int,
    parse_float,
    parse_int,
)
from .map_geometry import finite_xy, polygon_exterior_xy, resample_polyline
from .neural import build_mlp
from .sequence_lengths import (
    resolve_minimum_sequence_length,
    resolve_sequence_length,
)
from .transformation import (
    homogeneous_transform,
    rotation_matrix_from_quaternion,
    yaw_from_quaternion,
)

from .dynamics import (
    single_integrator_step,
    unicycle_control_jacobian,
    unicycle_state_jacobian,
    unicycle_step,
)

__all__ = [
    "CANONICAL_CLASSES",
    "UNKNOWN",
    "build_mlp",
    "first_non_null",
    "finite_xy",
    "homogeneous_transform",
    "optional_float",
    "optional_int",
    "parse_float",
    "parse_int",
    "polygon_exterior_xy",
    "resample_polyline",
    "resolve_minimum_sequence_length",
    "resolve_sequence_length",
    "rotation_matrix_from_quaternion",
    "single_integrator_step",
    "to_canonical",
    "unicycle_control_jacobian",
    "unicycle_state_jacobian",
    "unicycle_step",
    "yaw_from_quaternion",
]
