#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from collections import defaultdict


def build_scene_index(samples):
    scene_to_indices = defaultdict(list)
    for idx, sample in enumerate(samples):
        scenario_id = sample.get("scenario_id")
        if scenario_id is None or str(scenario_id) == "":
            raise KeyError(f"Dataset sample at index {idx} is missing required scenario_id.")
        scene_to_indices[str(scenario_id)].append(idx)

    for indices in scene_to_indices.values():
        indices.sort(key=lambda idx: _frame_sort_key(samples[idx], idx))
    return scene_to_indices


def _frame_sort_key(sample, index):
    frame = sample.get("scene_id")
    if frame is None:
        frame = sample.get("frame")
    try:
        return 0, int(frame), int(index)
    except (TypeError, ValueError):
        return 1, str(frame), int(index)
