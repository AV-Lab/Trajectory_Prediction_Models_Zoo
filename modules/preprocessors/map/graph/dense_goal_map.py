#!/usr/bin/env python3
"""Vector-map preprocessing with DenseTNT goal candidates."""

import numpy as np
import torch

from ..base import as_xy_array
from .vector_map import VectorMapPreprocessor


class DenseGoalMapPreprocessor(VectorMapPreprocessor):
    """Add lane-based sparse goals to the standard vector-map contract.

    Candidate goals are extracted only from the unified ``lanes`` layer after
    target centering and heading alignment. The model performs the official
    second, dense sampling stage after coarse goal scoring.
    """

    def __init__(
        self,
        max_vectors,
        max_polylines,
        vector_spacing_m,
        front_radius_m,
        side_back_radius_m,
        include_agent_polylines,
        rotate_to_target_heading,
        max_goal_candidates,
    ):
        """Initialize vector-map and candidate limits.

        Args:
            max_vectors: Maximum vectors retained per map polyline.
            max_polylines: Maximum map polylines retained per target.
            vector_spacing_m: Spatial resampling interval for map geometry.
            front_radius_m: Forward map crop distance in metres.
            side_back_radius_m: Side and rear crop distance in metres.
            include_agent_polylines: Whether to encode surrounding histories.
            rotate_to_target_heading: Whether to align the target with +x.
            max_goal_candidates: Maximum sparse lane points per target.

        Returns:
            None.
        """
        self.max_goal_candidates = int(max_goal_candidates)
        super().__init__(
            max_vectors=max_vectors,
            max_polylines=max_polylines,
            vector_spacing_m=vector_spacing_m,
            front_radius_m=front_radius_m,
            side_back_radius_m=side_back_radius_m,
            include_agent_polylines=include_agent_polylines,
            rotate_to_target_heading=rotate_to_target_heading,
        )

    def _validate_parameters(self):
        """Validate vector-map and candidate parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.max_goal_candidates <= 0:
            raise ValueError("max_goal_candidates must be positive.")

    def process_sample(self, sample, objects=None, **kwargs):
        """Build vector features and target-local sparse lane goals.

        Args:
            sample: Unified scene sample containing ``map_data``.
            objects: Objects selected for the current scene.
            **kwargs: Runtime options accepted by ``VectorMapPreprocessor``.

        Returns:
            Vector-map feature dictionary augmented with ``goal_candidates``,
            ``goal_candidate_mask``, and ``goal_lane_indices``.
        """
        output = super().process_sample(sample, objects=objects, **kwargs)
        objects = objects if objects is not None else sample.get("objects", [])
        agents = self._extract_agents(sample, objects=objects)
        rotate_to_heading = bool(kwargs.get(
            "rotate_to_target_heading", self.rotate_to_target_heading
        ))
        num_targets = output["map_vectors"].size(0)
        goals = torch.zeros(num_targets, self.max_goal_candidates, 2)
        goal_mask = torch.zeros(
            num_targets, self.max_goal_candidates, dtype=torch.bool
        )
        lane_indices = torch.full(
            (num_targets, self.max_goal_candidates), -1, dtype=torch.long
        )
        lane_target_indices = torch.full(
            (num_targets,), -1, dtype=torch.long
        )
        valid_objects = [
            obj for obj in objects if self._object_center(obj) is not None
        ]

        for target_index, (agent, obj) in enumerate(zip(agents, valid_objects)):
            candidates = []
            seen = set()
            map_polylines = self._candidate_polylines(
                map_data=sample.get("map_data"),
                origin=agent["center"],
                heading=agent["heading"],
                layer_names=self.layer_names,
            )[: self.max_polylines]
            lane_points = []
            for lane_index, lane in enumerate(map_polylines):
                if lane.layer_name != "lanes":
                    continue
                points = lane.points if rotate_to_heading else self._undo_heading_alignment(
                    lane.points, agent["heading"]
                )
                lane_points.append((lane_index, points))

            for lane_index, points in lane_points:
                for point in points:
                    key = tuple(np.round(point * 100.0).astype(np.int64).tolist())
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates.append((torch.from_numpy(point), lane_index))
                    if len(candidates) >= self.max_goal_candidates:
                        break
                if len(candidates) >= self.max_goal_candidates:
                    break
                for point in self._subdivide_goal_points(points):
                    candidates.append((torch.from_numpy(point), lane_index))
                    if len(candidates) >= self.max_goal_candidates:
                        break
                if len(candidates) >= self.max_goal_candidates:
                    break

            future = as_xy_array(obj.get("future_traj"))
            if future is not None and future.shape[0] > 0 and lane_points:
                endpoint = self._to_local(
                    future[-1:].astype(np.float32),
                    agent["center"],
                    agent["heading"],
                )
                if not rotate_to_heading:
                    endpoint = self._undo_heading_alignment(
                        endpoint, agent["heading"]
                    )
                distances = [
                    float(np.linalg.norm(points - endpoint[0], axis=-1).min())
                    for _, points in lane_points
                ]
                lane_target_indices[target_index] = lane_points[
                    int(np.argmin(distances))
                ][0]

            for goal_index, (point, lane_index) in enumerate(candidates):
                goals[target_index, goal_index] = point
                goal_mask[target_index, goal_index] = True
                lane_indices[target_index, goal_index] = lane_index

        output["goal_candidates"] = goals
        output["goal_candidate_mask"] = goal_mask
        output["goal_lane_indices"] = lane_indices
        output["lane_target_indices"] = lane_target_indices
        return output

    def _subdivide_goal_points(self, points):
        """Add the official per-segment interior lane points.

        Args:
            points: Cropped target-local lane geometry ``[P,2]``.

        Returns:
            Float32 array of subdivision-only goal candidates ``[G,2]``.
        """
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if points.shape[0] <= 1:
            return np.zeros((0, 2), dtype=np.float32)
        segment_lengths = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=-1)
        keep = np.concatenate([[True], segment_lengths > 1.0e-6])
        points = points[keep, :2]
        if points.shape[0] <= 1:
            return np.zeros((0, 2), dtype=np.float32)
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=-1)
        average_distance = float(segment_lengths.mean())
        divide_count = 1
        while average_distance / divide_count > self.vector_spacing_m:
            divide_count += 1
        if divide_count == 1:
            return np.zeros((0, 2), dtype=np.float32)
        subdivided = []
        for start, end in zip(points[:-1], points[1:]):
            for subdivision in range(1, divide_count):
                ratio = subdivision / divide_count
                subdivided.append(start * (1.0 - ratio) + end * ratio)
        return np.asarray(subdivided, dtype=np.float32)
