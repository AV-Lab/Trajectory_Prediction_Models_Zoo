#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from .base import BaseMapFeaturePreprocessor, MAP_LAYER_KEYS


class VectorNetPreprocessor(BaseMapFeaturePreprocessor):
    """
    Build target-local cropped map polylines for a VectorNet-style encoder.

    Returns:
        map_polylines: [N, P, M, 2]
        polyline_mask: [N, P]
    """

    def __init__(
        self,
        num_points=20,
        max_polylines=64,
        front_radius_m=100.0,
        side_back_radius_m=30.0,
        layer_names=None,
    ):
        super().__init__(
            num_points=num_points,
            front_radius_m=front_radius_m,
            side_back_radius_m=side_back_radius_m,
        )

        self.max_polylines = int(max_polylines)
        if self.max_polylines <= 0:
            raise ValueError("max_polylines must be positive.")

        if layer_names is None:
            layer_names = MAP_LAYER_KEYS
        self.layer_names = tuple(layer_names)

    def process_sample(self, sample, objects=None):
        agents = self._extract_agents(sample, objects=objects)
        map_polylines = torch.zeros(
            len(agents),
            self.max_polylines,
            self.num_points,
            2,
            dtype=torch.float32,
        )
        polyline_mask = torch.zeros(len(agents), self.max_polylines, dtype=torch.bool)
        polyline_layers = []

        map_data = sample.get("map_data")
        for agent_idx, agent in enumerate(agents):
            candidates = self._candidate_polylines(
                map_data=map_data,
                origin=agent["center"],
                heading=agent["heading"],
                layer_names=self.layer_names,
            )
            agent_layers = []

            for polyline_idx, candidate in enumerate(candidates[: self.max_polylines]):
                map_polylines[agent_idx, polyline_idx] = torch.from_numpy(
                    self._sample_polyline(candidate.points)
                )
                polyline_mask[agent_idx, polyline_idx] = True
                agent_layers.append(candidate.layer_name)

            polyline_layers.append(agent_layers)

        return {
            "map_polylines": map_polylines,
            "polyline_mask": polyline_mask,
            "polyline_layers": polyline_layers,
            "track_ids": [agent["track_id"] for agent in agents],
            "crop": {
                "front_radius_m": self.crop.front_radius_m,
                "side_back_radius_m": self.crop.side_back_radius_m,
            },
        }
