#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from collections import OrderedDict

import numpy as np

from .ego import ego_state_from_sample
from .image import resolve_image_path
from .lidar import load_lidar_points
from .map_vector import MAP_LAYER_KEYS, map_layers_from_data


MAP_VECTOR_CACHE_SIZE = 16
_MAP_VECTOR_CACHE = OrderedDict()

SUPPORTED_VIZ_MODES = {
    "trajectory",
    "image",
    "lidar",
    "hd_map",
    "lidar_hd_map",
}


def build_visualization_context(sample, mode="trajectory", no_lidar=False):
    sensors_data = sample.get("sensors_data") or {}
    map_data = sample.get("map_data") or {}
    mode = _resolve_mode(sample, mode=mode, no_lidar=no_lidar)

    image_path = resolve_image_path(sensors_data) if mode == "image" else None

    context = {
        "mode": mode,
        "point_cloud": None,
        "map_layers": {},
        "map_polylines": [],
        "map_data": map_data,
        "image_path": image_path,
        "ego_state": ego_state_from_sample(sample, sensors_data),
        "messages": [],
    }

    if _uses_lidar(mode) and no_lidar:
        context["messages"].append("Lidar rendering disabled by --no_lidar.")
    elif _uses_lidar(mode):
        context["point_cloud"] = load_lidar_points(sensors_data)
        if context["point_cloud"] is None:
            context["messages"].append("No lidar point cloud available.")

    if _uses_map_vector(mode):
        context["map_layers"], context["map_polylines"] = _cached_map_vectors(map_data)
        if not context["map_polylines"]:
            context["messages"].append("No local HD vector map available.")

    if mode == "image" and context["image_path"] is None:
        context["messages"].append("No image frame available.")

    return context


def _resolve_mode(sample, mode="trajectory", no_lidar=False):
    mode = (mode or "trajectory").lower()
    if mode not in SUPPORTED_VIZ_MODES:
        raise ValueError(f"Unknown visualization mode: {mode}")
    return mode


def _uses_lidar(mode):
    return mode in {"lidar", "lidar_hd_map"}


def _uses_map_vector(mode):
    return mode in {"hd_map", "lidar_hd_map"}


def _cached_map_vectors(map_data):
    cache_key = _map_vector_cache_key(map_data)
    cached = _MAP_VECTOR_CACHE.get(cache_key)
    if cached is not None:
        _MAP_VECTOR_CACHE.move_to_end(cache_key)
        return cached

    layers = map_layers_from_data(map_data)
    polylines = []
    for key in MAP_LAYER_KEYS:
        polylines.extend(layers.get(key, []))
    value = (layers, polylines)
    _MAP_VECTOR_CACHE[cache_key] = value
    while len(_MAP_VECTOR_CACHE) > MAP_VECTOR_CACHE_SIZE:
        _MAP_VECTOR_CACHE.popitem(last=False)
    return value


def _map_vector_cache_key(map_data):
    map_data = map_data or {}
    source = map_data.get("source") or {}
    vector = map_data.get("vector") or {}
    source_items = tuple(sorted((str(k), str(v)) for k, v in source.items()))
    counts = tuple(
        (key, len(vector.get(key) or []))
        for key in (
            "lanes",
            "lane_boundaries",
            "road_lines",
            "road_edges",
            "crosswalks",
            "speed_bumps",
            "driveways",
            "driveable_areas",
            "stop_signs",
        )
    )
    return (
        source_items,
        map_data.get("radius"),
        _map_region_key(map_data),
        counts,
        id(map_data) if not source_items else None,
    )


def _map_region_key(map_data):
    center = map_data.get("center")
    if center is None:
        return None
    try:
        center = np.asarray(center, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if center.size < 2 or not np.isfinite(center[:2]).all():
        return None
    try:
        radius = float(map_data.get("radius") or 0.0)
    except (TypeError, ValueError):
        radius = 0.0
    step = max(radius * 0.5, 25.0)
    if not np.isfinite(step) or step <= 0.0:
        step = 25.0
    tile = np.floor(center[:2] / step).astype(np.int64)
    return (round(float(step), 3), int(tile[0]), int(tile[1]))
