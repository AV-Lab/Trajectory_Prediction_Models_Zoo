#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight local lane-segment map features."""

import numpy as np
import torch

from ..base import BaseMapFeaturePreprocessor, as_xy_array, item_geometry


class LocalLanePreprocessor(BaseMapFeaturePreprocessor):
    """Select nearby directed lane segments without inferring a route.

    Lane centerlines are converted into their existing consecutive segments in
    world coordinates. For each agent, only the nearest segments within a
    circular radius are selected. The selected segment midpoints are then
    translated relative to the agent; the complete map is never copied into an
    agent-local frame.

    Returns:
        segment_geometry: ``[N, K, 3]`` containing unit direction ``(dx, dy)``
            and segment length.
        segment_positions: ``[N, K, 2]`` containing segment midpoints relative
            to the agent's current position.
        segment_mask: ``[N, K]`` validity mask.
        track_ids: Agent track identifiers in output order.
    """

    SEGMENT_FEATURE_DIM = 3

    def __init__(
        self,
        max_segments,
        radius_m,
        cache_features=True,
    ):
        # The shared base owns agent extraction and persistent feature caching.
        # Its crop and point-count helpers are intentionally unused here.
        super().__init__(
            num_points=1,
            front_radius_m=radius_m,
            side_back_radius_m=radius_m,
            cache_features=cache_features,
        )
        self.max_segments = int(max_segments)
        self.radius_m = float(radius_m)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate local lane selection parameters."""
        super()._validate_parameters()
        if self.max_segments <= 0:
            raise ValueError("max_segments must be positive.")
        if self.radius_m <= 0.0:
            raise ValueError("radius_m must be positive.")

    def process_sample(self, sample, objects=None, cache_identity=None):
        """Build local lane-segment features for every selected agent."""
        config = {
            "name": "local_lane",
            "implementation_version": 1,
            "max_segments": self.max_segments,
            "radius_m": self.radius_m,
            "segment_feature_dim": self.SEGMENT_FEATURE_DIM,
        }
        return self._get_or_compute_features(
            cache_identity,
            config,
            lambda: self._compute_sample(sample, objects),
        )

    def _compute_sample(self, sample, objects):
        """Compute features without consulting the persistent cache."""
        agents = self._extract_agents(sample, objects=objects)
        num_agents = len(agents)
        geometry = torch.zeros(
            num_agents,
            self.max_segments,
            self.SEGMENT_FEATURE_DIM,
            dtype=torch.float32,
        )
        positions = torch.zeros(
            num_agents,
            self.max_segments,
            2,
            dtype=torch.float32,
        )
        mask = torch.zeros(
            num_agents,
            self.max_segments,
            dtype=torch.bool,
        )

        segments = self._lane_segments(sample.get("map_data"))
        for agent_index, agent in enumerate(agents):
            selected = self._nearest_segments(agent["center"], segments)
            count = int(selected.size)
            if count == 0:
                continue

            lengths = segments["lengths"][selected]
            directions = segments["directions"][selected]
            relative_midpoints = (
                segments["midpoints"][selected]
                - agent["center"].reshape(1, 2)
            )
            geometry[agent_index, :count, :2] = torch.from_numpy(directions)
            geometry[agent_index, :count, 2] = torch.from_numpy(lengths)
            positions[agent_index, :count] = torch.from_numpy(
                relative_midpoints.astype(np.float32)
            )
            mask[agent_index, :count] = True

        return {
            "segment_geometry": geometry,
            "segment_positions": positions,
            "segment_mask": mask,
            "track_ids": [agent["track_id"] for agent in agents],
        }

    @staticmethod
    def _lane_segments(map_data):
        """Convert raw lane centerlines into valid directed segments."""
        starts = []
        ends = []
        for lane in (map_data or {}).get("lanes") or []:
            points = as_xy_array(item_geometry(lane))
            if points is None or points.shape[0] < 2:
                continue
            lane_starts = points[:-1]
            lane_ends = points[1:]
            deltas = lane_ends - lane_starts
            valid = np.linalg.norm(deltas, axis=-1) > 1.0e-6
            if valid.any():
                starts.append(lane_starts[valid])
                ends.append(lane_ends[valid])

        if not starts:
            empty_points = np.zeros((0, 2), dtype=np.float32)
            return {
                "starts": empty_points,
                "ends": empty_points.copy(),
                "midpoints": empty_points.copy(),
                "directions": empty_points.copy(),
                "lengths": np.zeros((0,), dtype=np.float32),
            }

        starts = np.concatenate(starts, axis=0).astype(np.float32)
        ends = np.concatenate(ends, axis=0).astype(np.float32)
        deltas = ends - starts
        lengths = np.linalg.norm(deltas, axis=-1).astype(np.float32)
        return {
            "starts": starts,
            "ends": ends,
            "midpoints": (0.5 * (starts + ends)).astype(np.float32),
            "directions": (deltas / lengths[:, None]).astype(np.float32),
            "lengths": lengths,
        }

    def _nearest_segments(self, center, segments):
        """Return stable distance-ranked segment indices within the radius."""
        if segments["starts"].shape[0] == 0:
            return np.zeros((0,), dtype=np.int64)

        starts = segments["starts"]
        deltas = segments["ends"] - starts
        lengths_sq = np.square(segments["lengths"])
        fractions = np.sum(
            (center.reshape(1, 2) - starts) * deltas,
            axis=-1,
        ) / lengths_sq
        fractions = np.clip(fractions, 0.0, 1.0)
        projections = starts + fractions[:, None] * deltas
        distances = np.linalg.norm(
            projections - center.reshape(1, 2),
            axis=-1,
        )
        candidates = np.flatnonzero(distances <= self.radius_m)
        if candidates.size == 0:
            return candidates.astype(np.int64)
        order = np.lexsort((candidates, distances[candidates]))
        return candidates[order[: self.max_segments]].astype(np.int64)
