#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from visualization.adapters import build_visualization_context
from visualization.adapters.map_vector import map_info_from_data

from .validate import validate_viz_mode_support
from .scene_index import build_scene_index


class SceneProvider:
    """
    Shared provider surface expected by the GUI window.

    Subclasses own how samples become `items`; this base owns scene indexing,
    scene navigation, visualization context creation, and the common payload
    envelope returned to the renderer.
    """

    def __init__(self, no_lidar=False, max_objects=None, viz_mode="trajectory"):
        self.no_lidar = no_lidar
        self.max_objects = max_objects
        self.viz_mode = viz_mode
        self.dataset = None
        self.scene_to_indices = {}
        self.scene_names = []

    def set_dataset(self, dataset):
        self.dataset = dataset
        self.scene_to_indices, self.scene_names = self.index_dataset(dataset)
        validate_viz_mode_support(self)

    @staticmethod
    def index_dataset(dataset):
        scene_to_indices = build_scene_index(dataset.samples)
        return scene_to_indices, sorted(scene_to_indices.keys())

    def inspect_scene(self, scene_name, frame_offset=0):
        indices = self.scene_to_indices[scene_name]
        frame_offset = max(0, min(int(frame_offset), len(indices) - 1))
        sample_idx = indices[frame_offset]
        return self.inspect_sample(
            sample_idx,
            frame_offset=frame_offset,
            num_scene_frames=len(indices),
        )

    def visualization_context(self, sample):
        return build_visualization_context(
            sample,
            mode=self.viz_mode,
            no_lidar=self.no_lidar,
        )

    def common_stats(self, sample, viz_context, frame_offset, num_scene_frames, items=None):
        items = items or []
        ego_state = viz_context["ego_state"]
        frame = sample.get("frame")
        if frame is None:
            frame = sample.get("scene_id")
        return {
            "sample_id": sample.get("sample_id"),
            "scenario_id": sample.get("scenario_id"),
            "metadata": sample.get("metadata"),
            "frame": frame,
            "frame_offset": frame_offset,
            "num_scene_frames": num_scene_frames,
            "ego_center": ego_state.get("center") if ego_state else None,
            "agent_center": items[0]["current"] if items else None,
            "viz_mode": viz_context["mode"],
            "image_path": viz_context["image_path"],
            "map_info": map_info_from_data(viz_context["map_data"]),
            "messages": viz_context["messages"],
        }

    @staticmethod
    def payload(items, viz_context, stats):
        return {
            "items": items,
            "point_cloud": viz_context["point_cloud"],
            "map_layers": viz_context["map_layers"],
            "map_polylines": viz_context["map_polylines"],
            "map_data": viz_context["map_data"],
            "image_path": viz_context["image_path"],
            "ego_state": viz_context["ego_state"],
            "stats": stats,
        }
