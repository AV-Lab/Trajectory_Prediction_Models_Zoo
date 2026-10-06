#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .image_io import read_image_file
from .lidar_io import read_lidar_file


def load_sensors_data(sensors_data):
    """
    Load all files referenced by one canonical sensor payload.

    The payload keeps the same `images`, `lidar`, and `calibration` keys.
    Image paths are replaced by loaded image arrays in the same order, and the
    LiDAR path is replaced by loaded XYZ points. Calibration remains unchanged.

    Output format::

        {
            "images": list[np.ndarray],
            "lidar": np.ndarray | None,  # Shape [N, 3].
            "calibration": dict | None,
        }

    Args:
        sensors_data (dict): Canonical sensor paths and calibration payload.

    Returns:
        dict: A shallow copy with sensor paths replaced by loaded arrays.
    """
    loaded = dict(sensors_data)

    images = loaded.get("images") or []
    loaded["images"] = [read_image_file(path) for path in images]

    lidar_path = loaded.get("lidar")
    if lidar_path is not None:
        loaded["lidar"] = read_lidar_file(lidar_path)

    return loaded
