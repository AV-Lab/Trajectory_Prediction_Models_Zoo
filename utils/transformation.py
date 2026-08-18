#!/usr/bin/env python3
"""Shared coordinate-frame and quaternion transformations."""

import math

import numpy as np


def yaw_from_quaternion(rotation):
    """Extract yaw from a quaternion ordered as ``[w, x, y, z]``.

    Args:
        rotation: Quaternion values, or ``None``.

    Returns:
        Yaw in radians, or ``0.0`` when the quaternion is unavailable.
    """
    if rotation is None or len(rotation) < 4:
        return 0.0
    w, x, y, z = [float(value) for value in rotation[:4]]
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def rotation_matrix_from_quaternion(rotation):
    """Convert a ``[w, x, y, z]`` quaternion to a rotation matrix.

    Args:
        rotation: Quaternion values, or ``None``.

    Returns:
        NumPy array with shape ``[3, 3]``, or ``None`` for invalid input.
    """
    if rotation is None or len(rotation) < 4:
        return None
    try:
        w, x, y, z = [float(value) for value in rotation[:4]]
    except (TypeError, ValueError):
        return None

    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return None
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    return np.asarray(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=float,
    )


def homogeneous_transform(translation, rotation):
    """Build a homogeneous transform from translation and quaternion.

    Args:
        translation: Three-coordinate translation vector.
        rotation: Quaternion ordered as ``[w, x, y, z]``.

    Returns:
        Finite NumPy array with shape ``[4, 4]``, or ``None`` for invalid input.
    """
    rotation_matrix = rotation_matrix_from_quaternion(rotation)
    if rotation_matrix is None:
        return None
    try:
        translation = np.asarray(translation, dtype=float).reshape(3)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(translation).all():
        return None

    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = rotation_matrix
    matrix[:3, 3] = translation
    return matrix
