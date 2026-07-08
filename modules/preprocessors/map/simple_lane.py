#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from .base import BaseMapFeaturePreprocessor


class SimpleLanePreprocessor(BaseMapFeaturePreprocessor):
    """
    Select one nearest target-local lane polyline per agent.

    Returns:
        lane_points: [N, M, 2]
        lane_mask: [N]
    """

    def process_sample(self, sample, objects=None):
        agents = self._extract_agents(sample, objects=objects)
        lane_points = torch.zeros(len(agents), self.num_points, 2, dtype=torch.float32)
        lane_mask = torch.zeros(len(agents), dtype=torch.bool)

        map_data = sample.get("map_data")
        for agent_idx, agent in enumerate(agents):
            candidates = self._candidate_polylines(
                map_data=map_data,
                origin=agent["center"],
                heading=agent["heading"],
                layer_names=("lanes",),
            )
            if not candidates:
                continue

            lane_points[agent_idx] = torch.from_numpy(self._sample_polyline(candidates[0].points))
            lane_mask[agent_idx] = True

        return {
            "lane_points": lane_points,
            "lane_mask": lane_mask,
            "track_ids": [agent["track_id"] for agent in agents],
            "crop": {
                "front_radius_m": self.crop.front_radius_m,
                "side_back_radius_m": self.crop.side_back_radius_m,
            },
        }
