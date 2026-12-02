#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from collections import defaultdict

from .visualization.adapters import build_visualization_context

from .validate_viz_mode import validate_viz_mode_support


class ScenarioProvider:
    """
    Shared provider surface expected by the GUI window.

    Subclasses own how samples become ``items``. This base groups dataset
    samples by ``scenario_id``, supports navigation through each scenario,
    creates visualization context, and returns the common renderer payload.
    """

    def __init__(self, load_lidar, viz_mode="trajectory"):
        """Initialize shared scenario-navigation and visualization state.

        Args:
            load_lidar (bool): Whether LiDAR data may be loaded for rendering.
            viz_mode (str): Visualization mode used to build render context.

        Returns:
            None
        """
        self.load_lidar = load_lidar
        self.viz_mode = viz_mode
        self.dataset = None
        self.scenario_to_indices = {}
        self.scenario_ids = []

    def set_dataset(self, dataset):
        """Attach a dataset, index its scenarios, and validate visualization support.

        Args:
            dataset: Dataset exposing lightweight sample references through
                ``dataset.samples`` and full samples through ``dataset[index]``.

        Returns:
            None
        """
        self.dataset = dataset
        self.scenario_to_indices, self.scenario_ids = self.index_scenarios(dataset)
        validate_viz_mode_support(self)

    @staticmethod
    def index_scenarios(dataset):
        """Group the dataset's sample indices by scenario ID.

        Sample order is preserved exactly as supplied by ``dataset.samples``;
        the dataset is responsible for chronological ordering.

        Args:
            dataset: Dataset whose ``samples`` entries contain ``scenario_id``.

        Returns:
            tuple: ``(scenario_to_indices, scenario_ids)``, where the mapping
                associates each scenario ID with its dataset indices and the
                list contains the available scenario IDs.
        """
        scenario_to_indices = defaultdict(list)
        for sample_index, sample in enumerate(dataset.samples):
            scenario_id = sample.get("scenario_id")
            if scenario_id is None or str(scenario_id) == "":
                raise KeyError(
                    f"Dataset sample at index {sample_index} is missing "
                    "required scenario_id."
                )
            scenario_to_indices[str(scenario_id)].append(sample_index)

        return scenario_to_indices, sorted(scenario_to_indices.keys())

    def inspect_scenario(self, scenario_id, frame_offset=0):
        """Load one frame from a scenario and delegate sample inspection.

        Args:
            scenario_id (str): ID of the scenario selected in the GUI.
            frame_offset (int): Zero-based frame position within that scenario.

        Returns:
            dict: Renderer payload produced by the subclass's
                ``inspect_sample()`` implementation.
        """
        indices = self.scenario_to_indices[scenario_id]
        frame_offset = max(0, min(int(frame_offset), len(indices) - 1))
        sample_idx = indices[frame_offset]
        return self.inspect_sample(
            sample_idx,
            frame_offset=frame_offset,
            num_scene_frames=len(indices),
        )

    def visualization_context(self, sample):
        """Build the map, image, LiDAR, and ego context for one sample.

        Args:
            sample (dict): Canonical TrajZoo sample to visualize.

        Returns:
            dict: Visualization context consumed by the renderer payload.
        """
        return build_visualization_context(
            sample,
            mode=self.viz_mode,
            load_lidar=self.load_lidar,
        )

    def common_stats(self, sample, viz_context, frame_offset, num_scene_frames, items=None):
        """Create the statistics shared by exploration and prediction views.

        Args:
            sample (dict): Canonical TrajZoo sample being displayed.
            viz_context (dict): Context returned by
                ``visualization_context()``.
            frame_offset (int): Zero-based frame position in the scenario.
            num_scene_frames (int): Number of available frames in the scenario.
            items (list[dict] or None): Renderable agent items for the frame.

        Returns:
            dict: Common metadata and visualization statistics for the GUI.
        """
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
            "messages": viz_context["messages"],
        }

    @staticmethod
    def payload(items, viz_context, stats):
        """Assemble the standard payload consumed by the GUI renderer.

        Args:
            items (list[dict]): Renderable trajectory and agent items.
            viz_context (dict): Map, image, LiDAR, and ego visualization data.
            stats (dict): Statistics and metadata displayed by the GUI.

        Returns:
            dict: Complete renderer payload for one scenario frame.
        """
        return {
            "items": items,
            "point_cloud": viz_context["point_cloud"],
            "map_layers": viz_context["map_layers"],
            "map_polylines": viz_context["map_polylines"],
            "map_data": viz_context["map_data"],
            "image": viz_context["image"],
            "ego_state": viz_context["ego_state"],
            "stats": stats,
        }
