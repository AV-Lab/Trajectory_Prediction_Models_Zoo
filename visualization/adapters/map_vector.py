#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np


MAP_LAYER_KEYS = (
    "driveable_areas",
    "road_edges",
    "road_lines",
    "lanes",
    "lane_boundaries",
    "crosswalks",
    "speed_bumps",
    "driveways",
    "stop_signs",
)


def has_map_data(map_data):
    map_data = map_data or {}
    vector = map_data.get("vector") or {}
    return any(vector.get(name) for name in MAP_LAYER_KEYS)


def map_polylines_from_data(map_data):
    layers = map_layers_from_data(map_data)
    polylines = []
    for key in MAP_LAYER_KEYS:
        polylines.extend(layers.get(key, []))
    return polylines


def map_layers_from_data(map_data):
    map_data = map_data or {}
    vector = map_data.get("vector") or {}
    layers = {key: [] for key in MAP_LAYER_KEYS}

    for lane in vector.get("lanes") or []:
        _append_geometry(layers["lanes"], lane)
        if isinstance(lane, dict):
            _append_geometry(layers["lane_boundaries"], lane.get("left_boundary"))
            _append_geometry(layers["lane_boundaries"], lane.get("right_boundary"))

    for item in vector.get("road_lines") or []:
        _append_geometry(layers["road_lines"], item)

    for item in vector.get("road_edges") or []:
        _append_geometry(layers["road_edges"], item)

    for item in vector.get("crosswalks") or []:
        _append_geometry(layers["crosswalks"], item, close_polygon=True)

    for item in vector.get("speed_bumps") or []:
        _append_geometry(layers["speed_bumps"], item, close_polygon=True)

    for item in vector.get("driveways") or []:
        _append_geometry(layers["driveways"], item, close_polygon=True)

    for item in vector.get("driveable_areas") or []:
        _append_geometry(layers["driveable_areas"], item, close_polygon=True)

    for item in vector.get("stop_signs") or []:
        _append_stop_sign(layers["stop_signs"], item)

    return layers


def _append_geometry(polylines, item, close_polygon=False):
    geometry = _item_geometry(item)
    if geometry is None:
        return

    points = np.asarray(geometry, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2:
        return
    if not np.isfinite(points[:, :2]).all():
        return

    points = points[:, :2]
    if close_polygon and points.shape[0] >= 3 and np.linalg.norm(points[0] - points[-1]) > 1e-6:
        points = np.vstack([points, points[0]])

    polylines.append(points)


def _append_stop_sign(polylines, item):
    if isinstance(item, dict):
        point = item.get("position") or item.get("point") or item.get("center")
    else:
        point = item
    if point is None:
        return

    point = np.asarray(point, dtype=float).reshape(-1)
    if point.shape[0] < 2 or not np.isfinite(point[:2]).all():
        return

    x, y = point[:2]
    radius = 1.2
    polylines.append(np.asarray([[x - radius, y], [x + radius, y]], dtype=float))
    polylines.append(np.asarray([[x, y - radius], [x, y + radius]], dtype=float))


def _item_geometry(item):
    if isinstance(item, dict):
        if item.get("polyline") is not None:
            return item.get("polyline")
        if item.get("centerline") is not None:
            return item.get("centerline")
        return item.get("polygon")
    return item
