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

POLYGON_TYPE_TO_LAYER = {
    "crosswalk": "crosswalks",
    "drivable_area": "driveable_areas",
    "driveable_area": "driveable_areas",
    "intersection": "driveable_areas",
}

POLYLINE_TYPE_TO_LAYER = {
    "road_edge": "road_edges",
    "road_line": "road_lines",
    "lane_divider": "road_lines",
    "road_divider": "road_lines",
}


def has_map_data(map_data):
    map_data = map_data or {}
    if _uses_unified_schema(map_data):
        return any(map_data.get(name) for name in ("lanes", "polygons", "polylines"))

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
    layers = {key: [] for key in MAP_LAYER_KEYS}

    if _uses_unified_schema(map_data):
        _append_unified_layers(layers, map_data)
        return layers

    vector = map_data.get("vector") or {}
    _append_legacy_layers(layers, vector)
    return layers


def _uses_unified_schema(map_data):
    return any(key in map_data for key in ("lanes", "polygons", "polylines"))


def _append_unified_layers(layers, map_data):
    for lane in map_data.get("lanes") or []:
        _append_geometry(layers["lanes"], lane)

    for item in map_data.get("polygons") or []:
        layer_key = _polygon_layer_key(item)
        if layer_key is not None:
            _append_geometry(layers[layer_key], item, close_polygon=True)

    for item in map_data.get("polylines") or []:
        layer_key = _polyline_layer_key(item)
        if layer_key is not None:
            _append_geometry(layers[layer_key], item)


def _append_legacy_layers(layers, vector):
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


def _polygon_layer_key(item):
    feature_type = _feature_type(item)
    if not feature_type:
        return None
    return POLYGON_TYPE_TO_LAYER.get(feature_type)


def _polyline_layer_key(item):
    feature_type = _feature_type(item)
    if not feature_type:
        return None
    return POLYLINE_TYPE_TO_LAYER.get(feature_type)


def _feature_type(item):
    if not isinstance(item, dict):
        return None
    value = item.get("type")
    if value is None:
        value = item.get("map_feature_type")
    if value is None:
        return None
    return str(value).strip().lower()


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


def map_info_from_data(map_data):
    map_data = map_data or {}
    if _uses_unified_schema(map_data):
        return _unified_map_info(map_data)

    vector = map_data.get("vector") or {}
    lanes = vector.get("lanes") or []
    road_lines = vector.get("road_lines") or []
    road_edges = vector.get("road_edges") or []
    crosswalks = vector.get("crosswalks") or []
    stop_signs = vector.get("stop_signs") or []

    lane_widths = _lane_widths(lanes)

    return {
        "radius": map_data.get("radius"),
        "mean_lane_width_meters": (
            float(np.mean(lane_widths))
            if lane_widths
            else None
        ),
        "num_lanes": len(lanes),
        "num_road_lines": len(road_lines),
        "num_road_edges": len(road_edges),
        "num_crosswalks": len(crosswalks),
        "num_stop_signs": len(stop_signs),
    }


def _unified_map_info(map_data):
    lanes = map_data.get("lanes") or []
    polygons = map_data.get("polygons") or []
    polylines = map_data.get("polylines") or []
    lane_widths = _lane_widths(lanes)

    return {
        "radius": None,
        "mean_lane_width_meters": (
            float(np.mean(lane_widths))
            if lane_widths
            else None
        ),
        "num_lanes": len(lanes),
        "num_road_lines": sum(
            1 for item in polylines if _polyline_layer_key(item) == "road_lines"
        ),
        "num_road_edges": sum(
            1 for item in polylines if _polyline_layer_key(item) == "road_edges"
        ),
        "num_crosswalks": sum(
            1 for item in polygons if _polygon_layer_key(item) == "crosswalks"
        ),
        "num_stop_signs": 0,
    }


def _lane_widths(lanes):
    widths = []
    for lane in lanes:
        if not isinstance(lane, dict) or lane.get("lane_width_meters") is None:
            continue
        try:
            width = float(lane["lane_width_meters"])
        except (TypeError, ValueError):
            continue
        if np.isfinite(width):
            widths.append(width)
    return widths
