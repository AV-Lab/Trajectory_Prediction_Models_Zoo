#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

from data.sensors.lidar_io import read_lidar_file

from .image import path_exists


MAX_LIDAR_POINTS = 60000


def load_lidar_points(sensors_data):
    """
    Load and transform LiDAR points from a canonical sensor payload.

    Args:
        sensors_data (dict): Sensor payload whose `lidar` field contains a
            path or materialized points and whose optional calibration contains
            `lidar_to_world`.

    Returns:
        np.ndarray or None: Finite world-frame XYZ points, or None when no
            usable LiDAR data exists. Points remain in their source frame when
            `lidar_to_world` is unavailable.
    """
    lidar = sensors_data.get("lidar")
    if lidar is None:
        return None

    points = read_lidar_file(lidar) if path_exists(lidar) else lidar
    points = _finite_xyz(points)
    if points.size == 0:
        return None

    points = _limit_points(points, max_points=MAX_LIDAR_POINTS)
    calibration = sensors_data.get("calibration") or {}
    lidar_to_world = calibration.get("lidar_to_world")
    if lidar_to_world is not None:
        points = _transform_points(points, lidar_to_world)
    return points


def _finite_xyz(points):
    """
    Normalize point data to finite float32 XYZ coordinates.

    Args:
        points: Array-like point records.

    Returns:
        np.ndarray: Finite float32 points with shape [N, 3], or an empty array
            when the input shape is invalid.
    """
    try:
        points = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return np.empty((0, 3), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float32)
    points = points[:, :3]
    return points[np.isfinite(points).all(axis=1)]


def _limit_points(points, max_points):
    """
    Deterministically subsample a point cloud to a maximum size.

    Args:
        points (np.ndarray): XYZ points with shape [N, 3].
        max_points (int): Maximum retained point count; non-positive is
            unlimited.

    Returns:
        np.ndarray: Original or deterministically subsampled points.
    """
    max_points = int(max_points)
    if max_points <= 0 or points.shape[0] <= max_points:
        return points
    indices = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int64)
    return points[indices]


def _transform_points(points, transform):
    """
    Apply a homogeneous 4x4 transform to XYZ points.

    Args:
        points (np.ndarray): XYZ points with shape [N, 3].
        transform: Finite homogeneous 4x4 source-to-world transform.

    Returns:
        np.ndarray: Transformed float32 XYZ points.

    Raises:
        ValueError: If the transform is not a finite 4x4 matrix.
    """
    try:
        transform = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    except (TypeError, ValueError) as error:
        raise ValueError("lidar_to_world must be a 4x4 matrix.") from error
    if not np.isfinite(transform).all():
        raise ValueError("lidar_to_world must contain only finite values.")

    transformed = (
        points.astype(np.float64, copy=False) @ transform[:3, :3].T
        + transform[:3, 3]
    )
    return transformed.astype(np.float32)
