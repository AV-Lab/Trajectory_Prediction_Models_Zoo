#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np

from .ego import ego_state_for_visualization
from .lidar import load_lidar_points
from .map import MAP_LAYER_KEYS, map_layers_from_data


VIZ_MODES = {
    "trajectory",
    "image",
    "lidar",
    "hd_map",
    "lidar_hd_map",
}


def _first_image(sensors_data):
    """Return the first available image path or materialized image.

    Args:
        sensors_data (dict): Canonical sensor payload containing an ordered
            `images` list.

    Returns:
        str, np.ndarray, or None: First available image, or None.
    """
    for image in sensors_data.get("images") or []:
        if isinstance(image, (str, Path)) and Path(image).is_file():
            return str(image)
        if isinstance(image, np.ndarray) and image.size > 0:
            return image
    return None


def build_visualization_context(sample, mode="trajectory", load_lidar=True):
    """Convert one canonical sample into renderer-ready modality context.

    Args:
        sample (dict): Canonical TrajZoo sample containing sensor, map, and ego
            data.
        mode (str): Selected visualization mode from ``VIZ_MODES``.
        load_lidar (bool): Whether LiDAR data may be loaded.

    Returns:
        dict: Image, LiDAR, map, ego, and status data consumed by the renderer.

    Raises:
        ValueError: If ``mode`` is not a supported visualization mode.
    """
    sensors_data = sample["sensors_data"] or {}
    map_data = sample["map_data"] or {}
    mode = (mode or "trajectory").lower()
    if mode not in VIZ_MODES:
        raise ValueError(f"Unknown visualization mode: {mode}")

    ego_z = None
    if (sample.get("metadata") or {}).get("dataset") == "v2v4real":
        # This converter uses the LiDAR world pose as the ego pose. Older PKLs
        # omitted ego height but retain that exact pose in sensor calibration.
        transform = (sensors_data.get("calibration") or {}).get("lidar_to_world")
        if transform is not None:
            ego_z = float(transform[2][3])
    ego_state = ego_state_for_visualization(sample["ego_state"], fallback_z=ego_z)
    uses_lidar = mode in {"lidar", "lidar_hd_map"}
    uses_map = mode in {"hd_map", "lidar_hd_map"}

    image = _first_image(sensors_data) if mode == "image" else None

    context = {
        "mode": mode,
        "point_cloud": None,
        "map_layers": {},
        "map_polylines": [],
        "map_data": map_data,
        "image": image,
        "ego_state": ego_state,
        "messages": [],
    }

    if uses_lidar and not load_lidar:
        context["messages"].append("Lidar loading is disabled.")
    elif uses_lidar:
        context["point_cloud"] = load_lidar_points(sensors_data)
        if context["point_cloud"] is None:
            context["messages"].append("No lidar point cloud available.")

    if uses_map:
        context["map_layers"] = map_layers_from_data(map_data)
        for key in MAP_LAYER_KEYS:
            context["map_polylines"].extend(context["map_layers"].get(key, []))
        if not context["map_polylines"]:
            context["messages"].append("No local HD vector map available.")

    if mode == "image" and context["image"] is None:
        context["messages"].append("No image frame available.")

    return context
