#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np


def path_exists(path):
    """
    Return whether a value is an existing filesystem path.

    Args:
        path: Candidate path value.

    Returns:
        bool: True only for an existing string or Path file.
    """
    return isinstance(path, (str, Path)) and Path(path).is_file()


def resolve_image(sensors_data):
    """
    Return the first usable image from an ordered canonical sensor payload.

    Args:
        sensors_data (dict): Sensor payload whose `images` field contains
            paths or materialized image arrays.

    Returns:
        str, np.ndarray, or None: First existing image path, first non-empty
            loaded image, or None when no usable image exists.
    """
    for image in sensors_data.get("images") or []:
        if path_exists(image):
            return str(image)
        if isinstance(image, np.ndarray) and image.size > 0:
            return image
    return None
