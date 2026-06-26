#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from collections import defaultdict

import numpy as np


def build_scene_index(samples):
    scene_to_indices = defaultdict(list)
    for idx, sample in enumerate(samples):
        name = (
            sample.get("scene_id")
            or sample.get("scenario_id")
            or sample.get("sample_id")
            or f"sample_{idx}"
        )
        scene_to_indices[str(name)].append(idx)
    return scene_to_indices


def map_info_from_data(map_data):
    map_data = map_data or {}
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
