#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch

from .base import BaseMapFeaturePreprocessor, map_layers_from_data


# Single-lane map feature preprocessor.

class SingleLanePreprocessor(BaseMapFeaturePreprocessor):
    """
    Build one nearest target-local lane per agent, with direction and
    situatedness features.

    For each agent (queried at its current state), this selects the single
    nearest lane, expresses it in the agent's local frame (origin at the query
    position, +x along the query heading), resamples it to a fixed number of
    points, and augments it with the lane's per-point direction (tangent) and the
    agent's offset/alignment relative to the lane.

    Returns:
        lane_points ([N, M, 4]): Per agent, the nearest lane resampled to
            num_points, as [x, y, dx, dy] in the agent's local frame (position +
            unit tangent).
        lane_offset ([N, 2]): Per agent, [lateral_offset, heading_alignment] at
            the query (see BaseMapFeaturePreprocessor.lane_offset_alignment).
        lane_mask ([N]): True where a lane was found for the agent.
        track_ids (list): Track id per agent, in output order.
    """

    #: Number of features per lane point (x, y, dx, dy).
    POINT_FEATURE_DIM = 4

    def process_sample(self, sample, objects=None):
        """
        Build single-lane features for every agent in a sample.

        Args:
            sample (dict): A scene sample with "map_data" and objects.
            objects (list or None): Optional explicit object list; defaults to
                the sample's objects.

        Returns:
            dict: {"lane_points" [N, M, 4], "lane_offset" [N, 2],
                "lane_mask" [N], "track_ids": [...]}.
        """
        agents = self._extract_agents(sample, objects=objects)
        num_agents = len(agents)

        lane_points = torch.zeros(
            num_agents, self.num_points, self.POINT_FEATURE_DIM, dtype=torch.float32
        )
        lane_offset = torch.zeros(num_agents, 2, dtype=torch.float32)
        lane_mask = torch.zeros(num_agents, dtype=torch.bool)

        lanes = map_layers_from_data(sample.get("map_data")).get("lanes", [])
        nearest_lane_indices = self._nearest_lane_indices(agents, lanes)

        for agent_index, (agent, lane_index) in enumerate(zip(agents, nearest_lane_indices)):
            if lane_index < 0:
                continue
            features = self._build_agent_lane(
                lanes[lane_index],
                agent["center"],
                agent["heading"],
            )
            if features is None:
                continue
            lane_points[agent_index] = features["lane_points"]
            lane_offset[agent_index] = features["lane_offset"]
            lane_mask[agent_index] = True

        return {
            "lane_points": lane_points,
            "lane_offset": lane_offset,
            "lane_mask": lane_mask,
            "track_ids": [agent["track_id"] for agent in agents],
        }

    @staticmethod
    def _nearest_lane_indices(agents, lanes):
        """Select the nearest world-frame lane for every agent at once."""
        if not agents or not lanes:
            return np.full(len(agents), -1, dtype=np.int64)

        valid_lanes = []
        lane_indices = []
        for lane_index, lane in enumerate(lanes):
            points = np.asarray(lane, dtype=np.float32)
            if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
                continue
            points = points[:, :2]
            if not np.isfinite(points).all():
                continue
            valid_lanes.append(points)
            lane_indices.append(np.full(points.shape[0], lane_index, dtype=np.int64))

        if not valid_lanes:
            return np.full(len(agents), -1, dtype=np.int64)

        points = np.concatenate(valid_lanes, axis=0).astype(np.float64, copy=False)
        point_lane_indices = np.concatenate(lane_indices, axis=0)
        centers = np.stack([agent["center"] for agent in agents]).astype(np.float64)

        # Vectorize over all map points for one agent at a time. Avoiding a
        # BLAS matrix multiplication here prevents NumPy's MKL runtime from
        # conflicting with the OpenMP runtime bundled with pip PyTorch.
        nearest_point_indices = []
        for center in centers:
            delta = points - center
            distances_sq = np.sum(delta * delta, axis=1)
            nearest_point_indices.append(int(np.argmin(distances_sq)))
        nearest_point_indices = np.asarray(nearest_point_indices, dtype=np.int64)
        return point_lane_indices[nearest_point_indices]

    def _build_agent_lane(self, lane, query_position, query_heading):
        """
        Build features from an already selected lane for one agent.

        Nearest-lane selection happens in world coordinates before this method.
        Only the selected lane is transformed into the agent-local frame,
        directionally cropped, resampled, and augmented with situatedness.

        Args:
            lane (np.ndarray): Selected world-frame lane centerline [P, 2].
            query_position (np.ndarray): Query position [2] in world coordinates.
            query_heading (float): Query heading in radians.

        Returns:
            dict or None: {"lane_points" [M, 4], "lane_offset" [2]}, or None if no
                lane is nearby.
        """
        local_lane = self._to_local(lane, query_position, query_heading)
        inside = self._inside_crop(local_lane)
        if not inside.any():
            return None
        local_lane = local_lane[inside]

        sampled_positions = self._sample_polyline(local_lane)
        directions = self.polyline_directions(sampled_positions)
        lane_points = np.concatenate([sampled_positions, directions], axis=-1)

        lane_offset = self.lane_offset_alignment(local_lane)

        return {
            "lane_points": torch.from_numpy(lane_points.astype(np.float32)),
            "lane_offset": torch.from_numpy(lane_offset.astype(np.float32)),
        }
