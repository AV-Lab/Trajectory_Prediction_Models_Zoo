#!/usr/bin/env python3
"""Shared geometric operations for canonical vector maps."""

import numpy as np


def finite_xy(points):
    """Convert coordinate points to a finite two-dimensional list.

    Args:
        points: Coordinate sequence with shape ``[P, D]`` and ``D >= 2``.

    Returns:
        List of finite ``[x, y]`` points. Fewer than two valid points produces
        an empty list.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        return []
    points = points[:, :2]
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] < 2:
        return []
    return points.tolist()


def polygon_exterior_xy(polygon):
    """Convert a polygon exterior to a finite XY coordinate list.

    Args:
        polygon: Polygon-like object exposing ``is_empty`` and
            ``exterior.coords``.

    Returns:
        Closed exterior coordinates, or an empty list for missing geometry.
    """
    if polygon is None or polygon.is_empty:
        return []
    return finite_xy(polygon.exterior.coords)


def resample_polyline(points, point_count):
    """Interpolate a polyline at uniform arc-length positions.

    Args:
        points: Polyline coordinates with shape ``[P, D]``.
        point_count: Number of output points.

    Returns:
        NumPy array with shape ``[point_count, D]``. Consecutive duplicate
        input points are removed before interpolation. A degenerate polyline
        is represented by repeating its only distinct point.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0:
        raise ValueError("points must be a non-empty [P, D] array.")

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], segment_lengths > 0.0))
    points = points[keep]
    if points.shape[0] == 1:
        return np.repeat(points, int(point_count), axis=0)

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    targets = np.linspace(0.0, cumulative[-1], int(point_count))
    return np.column_stack([
        np.interp(targets, cumulative, points[:, dimension])
        for dimension in range(points.shape[1])
    ])
