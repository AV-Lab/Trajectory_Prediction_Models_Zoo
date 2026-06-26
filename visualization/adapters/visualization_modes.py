#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compatibility wrapper for visualization adapter entry points.

The implementation lives in focused modules:
context.py, image.py, lidar.py, map_vector.py, ego.py.
"""

from .context import SUPPORTED_VIZ_MODES, build_visualization_context


__all__ = ["SUPPORTED_VIZ_MODES", "build_visualization_context"]
