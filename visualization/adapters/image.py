#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path


def path_exists(path):
    return bool(path) and Path(path).is_file()


def resolve_image_path(sensors_data):
    image = sensors_data.get("image")
    if path_exists(image):
        return str(image)

    images = sensors_data.get("images") or {}
    for path in images.values():
        if path_exists(path):
            return str(path)
    return None
