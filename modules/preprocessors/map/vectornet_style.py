#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import numpy as np
import torch

from .base import BaseMapFeaturePreprocessor, MAP_LAYER_KEYS, as_xy_array


class VectorNetPreprocessor(BaseMapFeaturePreprocessor):
    """
    Build directed map-vector polylines for a VectorNet local subgraph.

    Candidate selection uses the shared heading-aligned asymmetric crop. Output
    geometry is then transformed back to translation-only target-centered
    coordinates, preserving the world-axis orientation used by TRAJZOO's
    trajectory preprocessors.

    Returns:
        map_vectors: [N, M, K, 4] as [x_start, y_start, x_end, y_end].
        vector_mask: [N, M, K].
        polyline_mask: [N, M].
        polyline_types: [N, M], using the stable MAP_LAYER_KEYS vocabulary.
        map_positions: [N, M, 2], mean valid vector midpoint.
    """

    VECTOR_FEATURE_DIM = 4
    POLYLINE_TYPE_NAMES = MAP_LAYER_KEYS

    def __init__(
        self,
        max_vectors=20,
        max_polylines=64,
        vector_spacing_m=1.0,
        front_radius_m=100.0,
        side_back_radius_m=30.0,
        layer_names=None,
    ):
        # BaseMapFeaturePreprocessor requires num_points, but VectorNet uses a
        # maximum vector count plus a spatial sampling interval instead.
        super().__init__(
            num_points=int(max_vectors) + 1,
            front_radius_m=front_radius_m,
            side_back_radius_m=side_back_radius_m,
        )

        self.max_vectors = int(max_vectors)
        if self.max_vectors <= 0:
            raise ValueError("max_vectors must be positive.")

        self.max_polylines = int(max_polylines)
        if self.max_polylines <= 0:
            raise ValueError("max_polylines must be positive.")

        self.vector_spacing_m = float(vector_spacing_m)
        if self.vector_spacing_m <= 0.0:
            raise ValueError("vector_spacing_m must be positive.")

        if layer_names is None:
            layer_names = MAP_LAYER_KEYS
        unknown_layers = set(layer_names) - set(self.POLYLINE_TYPE_NAMES)
        if unknown_layers:
            names = ", ".join(sorted(unknown_layers))
            raise ValueError(f"Unknown VectorNet map layer names: {names}.")
        self.layer_names = tuple(layer_names)
        self._type_ids = {
            name: index for index, name in enumerate(self.POLYLINE_TYPE_NAMES)
        }

    def process_sample(self, sample, objects=None):
        agents = self._extract_agents(sample, objects=objects)
        num_agents = len(agents)

        map_vectors = torch.zeros(
            num_agents,
            self.max_polylines,
            self.max_vectors,
            self.VECTOR_FEATURE_DIM,
            dtype=torch.float32,
        )
        vector_mask = torch.zeros(
            num_agents,
            self.max_polylines,
            self.max_vectors,
            dtype=torch.bool,
        )
        polyline_mask = torch.zeros(
            num_agents,
            self.max_polylines,
            dtype=torch.bool,
        )
        polyline_types = torch.zeros(
            num_agents,
            self.max_polylines,
            dtype=torch.long,
        )
        map_positions = torch.zeros(
            num_agents,
            self.max_polylines,
            2,
            dtype=torch.float32,
        )
        polyline_layers = []

        map_data = sample.get("map_data")
        for agent_index, agent in enumerate(agents):
            candidates = self._candidate_polylines(
                map_data=map_data,
                origin=agent["center"],
                heading=agent["heading"],
                layer_names=self.layer_names,
            )
            agent_layers = []

            for polyline_index, candidate in enumerate(
                candidates[: self.max_polylines]
            ):
                centered_points = self._undo_heading_alignment(
                    candidate.points,
                    agent["heading"],
                )
                vectors = self._vectorize_polyline(centered_points)
                vector_count = int(vectors.shape[0])
                if vector_count == 0:
                    continue

                map_vectors[
                    agent_index,
                    polyline_index,
                    :vector_count,
                ] = torch.from_numpy(vectors)
                vector_mask[
                    agent_index,
                    polyline_index,
                    :vector_count,
                ] = True
                polyline_mask[agent_index, polyline_index] = True
                polyline_types[agent_index, polyline_index] = self._type_ids[
                    candidate.layer_name
                ]
                midpoints = 0.5 * (vectors[:, :2] + vectors[:, 2:4])
                map_positions[agent_index, polyline_index] = torch.from_numpy(
                    midpoints.mean(axis=0).astype(np.float32)
                )
                agent_layers.append(candidate.layer_name)

            polyline_layers.append(agent_layers)

        return {
            "map_vectors": map_vectors,
            "vector_mask": vector_mask,
            "polyline_mask": polyline_mask,
            "polyline_types": polyline_types,
            "map_positions": map_positions,
            "polyline_layers": polyline_layers,
            "track_ids": [agent["track_id"] for agent in agents],
            "crop": {
                "front_radius_m": self.crop.front_radius_m,
                "side_back_radius_m": self.crop.side_back_radius_m,
            },
        }

    @staticmethod
    def _undo_heading_alignment(points, heading):
        """Undo only the crop-frame rotation while retaining target centering."""
        cos_h = math.cos(float(heading))
        sin_h = math.sin(float(heading))
        centered_x = points[:, 0] * cos_h - points[:, 1] * sin_h
        centered_y = points[:, 0] * sin_h + points[:, 1] * cos_h
        return np.stack([centered_x, centered_y], axis=-1).astype(np.float32)

    def _vectorize_polyline(self, points):
        """
        Uniformly sample a centered polyline and connect consecutive points.

        Long polylines are capped at ``max_vectors`` by increasing the effective
        spacing. A single-point map element becomes one zero-length vector.
        """
        points = as_xy_array(points)
        if points is None:
            return np.zeros((0, self.VECTOR_FEATURE_DIM), dtype=np.float32)
        if points.shape[0] == 1:
            return np.concatenate([points, points], axis=-1).astype(np.float32)

        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=-1)
        keep = np.concatenate([[True], segment_lengths > 1.0e-6])
        points = points[keep]
        if points.shape[0] == 1:
            return np.concatenate([points, points], axis=-1).astype(np.float32)

        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=-1)
        total_length = float(segment_lengths.sum())
        if total_length < 1.0e-6:
            return np.concatenate([points[:1], points[:1]], axis=-1).astype(
                np.float32
            )

        vector_count = min(
            self.max_vectors,
            max(1, int(math.ceil(total_length / self.vector_spacing_m))),
        )
        cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        target_distances = np.linspace(
            0.0,
            total_length,
            vector_count + 1,
            dtype=np.float32,
        )
        sampled = np.stack(
            [
                self._point_at_arc_length(
                    points,
                    cumulative,
                    float(distance),
                )
                for distance in target_distances
            ],
            axis=0,
        ).astype(np.float32)
        return np.concatenate([sampled[:-1], sampled[1:]], axis=-1)

    @staticmethod
    def _point_at_arc_length(points, cumulative, distance):
        if distance <= 0.0:
            return points[0]
        if distance >= cumulative[-1]:
            return points[-1]

        segment = int(np.searchsorted(cumulative, distance, side="right") - 1)
        segment_length = cumulative[segment + 1] - cumulative[segment]
        if segment_length <= 1.0e-6:
            return points[segment]
        fraction = (distance - cumulative[segment]) / segment_length
        return points[segment] + fraction * (points[segment + 1] - points[segment])
