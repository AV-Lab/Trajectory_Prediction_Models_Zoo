#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np

from core.data.sensors.lidar_io import read_lidar_file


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

    is_file = isinstance(lidar, (str, Path)) and Path(lidar).is_file()
    points = read_lidar_file(lidar) if is_file else lidar
    try:
        points = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[1] < 3:
        return None
    points = points[:, :3]
    points = points[np.isfinite(points).all(axis=1)]
    if points.size == 0:
        return None

    if points.shape[0] > MAX_LIDAR_POINTS:
        indices = np.linspace(
            0,
            points.shape[0] - 1,
            MAX_LIDAR_POINTS,
            dtype=np.int64,
        )
        points = points[indices]

    calibration = sensors_data.get("calibration") or {}
    lidar_to_world = calibration.get("lidar_to_world")
    if lidar_to_world is None:
        return points

    try:
        lidar_to_world = np.asarray(lidar_to_world, dtype=np.float64).reshape(4, 4)
    except (TypeError, ValueError) as error:
        raise ValueError("lidar_to_world must be a 4x4 matrix.") from error
    if not np.isfinite(lidar_to_world).all():
        raise ValueError("lidar_to_world must contain only finite values.")

    transformed = (
        points.astype(np.float64, copy=False) @ lidar_to_world[:3, :3].T
        + lidar_to_world[:3, 3]
    )
    return transformed.astype(np.float32)
