#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from .base import BaseMapFeaturePreprocessor


class MultiLanePreprocessor(BaseMapFeaturePreprocessor):
    """
    Select top-K nearest target-local lane polylines per agent.

    Returns:
        lane_polylines: [N, K_lane, M, 2]
        lane_mask: [N, K_lane]
    """

    def __init__(
        self,
        num_points=20,
        num_lanes=3,
        front_radius_m=100.0,
        side_back_radius_m=30.0,
    ):
        super().__init__(
            num_points=num_points,
            front_radius_m=front_radius_m,
            side_back_radius_m=side_back_radius_m,
        )

        self.num_lanes = int(num_lanes)
        if self.num_lanes <= 0:
            raise ValueError("num_lanes must be positive.")

    def process_sample(self, sample, objects=None):
        agents = self._extract_agents(sample, objects=objects)
        lane_polylines = torch.zeros(
            len(agents),
            self.num_lanes,
            self.num_points,
            2,
            dtype=torch.float32,
        )
        lane_mask = torch.zeros(len(agents), self.num_lanes, dtype=torch.bool)

        map_data = sample.get("map_data")
        for agent_idx, agent in enumerate(agents):
            candidates = self._candidate_polylines(
                map_data=map_data,
                origin=agent["center"],
                heading=agent["heading"],
                layer_names=("lanes",),
            )

            for lane_idx, candidate in enumerate(candidates[: self.num_lanes]):
                lane_polylines[agent_idx, lane_idx] = torch.from_numpy(
                    self._sample_polyline(candidate.points)
                )
                lane_mask[agent_idx, lane_idx] = True

        return {
            "lane_polylines": lane_polylines,
            "lane_mask": lane_mask,
            "track_ids": [agent["track_id"] for agent in agents],
            "crop": {
                "front_radius_m": self.crop.front_radius_m,
                "side_back_radius_m": self.crop.side_back_radius_m,
            },
        }
