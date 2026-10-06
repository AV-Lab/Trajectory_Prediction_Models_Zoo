#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import numpy as np
import torch

from core.utils.categories import CANONICAL_CLASSES, UNKNOWN

from ..base import (
    BaseMapFeaturePreprocessor,
    MAP_LAYER_KEYS,
    as_xy_array,
    require_map_data,
)


class VectorMapPreprocessor(BaseMapFeaturePreprocessor):
    """
    Build directed map and optional past-agent vector polylines.

    Geometry is always target-centered. Axis orientation is controlled
    independently by ``rotate_to_target_heading``: disabled output preserves
    world axes, while enabled output rotates map and optional agent geometry
    into a frame where the target heading points along +x.

    Returns:
        map_vectors: [N, M, K, 4] as [x_start, y_start, x_end, y_end].
        vector_mask: [N, M, K].
        polyline_mask: [N, M].
        polyline_types: [N, M], using the stable MAP_LAYER_KEYS vocabulary.
        map_positions: [N, M, 2], mean valid vector midpoint.
        agent_vectors: optional [N, A, T, 4] past-trajectory vectors.
        agent_vector_mask: optional [N, A, T].
        agent_polyline_mask: optional [N, A].
        agent_types: optional [N, A].
        agent_vector_attributes: optional [N, A, T, 2] containing normalized
            time and a target-polyline indicator.
        agent_positions: optional [N, A, 2], mean valid vector midpoint.
    """

    VECTOR_FEATURE_DIM = 4
    POLYLINE_TYPE_NAMES = MAP_LAYER_KEYS

    def __init__(
        self,
        max_vectors,
        max_polylines,
        vector_spacing_m,
        front_radius_m,
        side_back_radius_m,
        include_agent_polylines,
        rotate_to_target_heading,
        cache_features=True,
    ):
        # BaseMapFeaturePreprocessor requires num_points, but VectorNet uses a
        # maximum vector count plus a spatial sampling interval instead.
        super().__init__(
            num_points=int(max_vectors) + 1,
            front_radius_m=front_radius_m,
            side_back_radius_m=side_back_radius_m,
            cache_features=cache_features,
        )

        self.max_vectors = int(max_vectors)
        self.max_polylines = int(max_polylines)
        self.vector_spacing_m = float(vector_spacing_m)
        self.layer_names = tuple(MAP_LAYER_KEYS)
        self.include_agent_polylines = bool(include_agent_polylines)
        self.rotate_to_target_heading = bool(rotate_to_target_heading)
        self._validate_parameters()
        self._type_ids = {
            name: index for index, name in enumerate(self.POLYLINE_TYPE_NAMES)
        }
        self._agent_type_ids = {
            name: index for index, name in enumerate(CANONICAL_CLASSES)
        }

    def _validate_parameters(self):
        """Validate configured vector-map parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.max_vectors <= 0:
            raise ValueError("max_vectors must be positive.")
        if self.max_polylines <= 0:
            raise ValueError("max_polylines must be positive.")
        if self.vector_spacing_m <= 0.0:
            raise ValueError("vector_spacing_m must be positive.")
        unknown_layers = set(self.layer_names) - set(
            self.POLYLINE_TYPE_NAMES
        )
        if unknown_layers:
            names = ", ".join(sorted(unknown_layers))
            raise ValueError(f"Unknown VectorNet map layer names: {names}.")

    def process_sample(
        self,
        sample,
        objects=None,
        include_agent_polylines=None,
        rotate_to_target_heading=None,
        max_agent_vectors=None,
        cache_identity=None,
    ):
        require_map_data(sample)
        include_agents = (
            self.include_agent_polylines
            if include_agent_polylines is None
            else bool(include_agent_polylines)
        )
        rotate_to_heading = (
            self.rotate_to_target_heading
            if rotate_to_target_heading is None
            else bool(rotate_to_target_heading)
        )
        config = {
            "name": "vector_map",
            "implementation_version": 1,
            "max_vectors": self.max_vectors,
            "max_polylines": self.max_polylines,
            "vector_spacing_m": self.vector_spacing_m,
            "front_radius_m": self.front_radius_m,
            "side_back_radius_m": self.side_back_radius_m,
            "include_agent_polylines": include_agents,
            "rotate_to_target_heading": rotate_to_heading,
            "max_agent_vectors": max_agent_vectors,
            "map_layer_keys": self.layer_names,
            "canonical_agent_classes": tuple(CANONICAL_CLASSES),
        }
        return self._get_or_compute_features(
            cache_identity,
            config,
            lambda: self._compute_sample(
                sample,
                objects,
                include_agents,
                rotate_to_heading,
                max_agent_vectors,
            ),
        )

    def _compute_sample(
        self,
        sample,
        objects,
        include_agents,
        rotate_to_heading,
        max_agent_vectors,
    ):
        """Compute vector-map features without consulting the cache."""
        objects = objects if objects is not None else sample.get("objects", [])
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
                centered_points = (
                    candidate.points
                    if rotate_to_heading
                    else self._undo_heading_alignment(
                        candidate.points,
                        agent["heading"],
                    )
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

        output = {
            "map_vectors": map_vectors,
            "vector_mask": vector_mask,
            "polyline_mask": polyline_mask,
            "polyline_types": polyline_types,
            "map_positions": map_positions,
            "polyline_layers": polyline_layers,
            "track_ids": [agent["track_id"] for agent in agents],
            "target_headings": torch.tensor(
                [agent["heading"] for agent in agents],
                dtype=torch.float32,
            ),
            "crop": {
                "front_radius_m": self.crop.front_radius_m,
                "side_back_radius_m": self.crop.side_back_radius_m,
            },
        }
        if include_agents:
            output.update(
                self._agent_polyline_features(
                    objects=objects,
                    target_agents=agents,
                    max_agent_vectors=max_agent_vectors,
                    rotate_to_target_heading=rotate_to_heading,
                )
            )
        return output

    def _agent_polyline_features(
        self,
        objects,
        target_agents,
        max_agent_vectors,
        rotate_to_target_heading,
    ):
        """Vectorize past trajectories in each configured target frame."""
        if max_agent_vectors is None:
            max_agent_vectors = max(
                (
                    len(obj.get("past_traj") or [])
                    for obj in objects
                ),
                default=0,
            )
        max_agent_vectors = int(max_agent_vectors)
        if max_agent_vectors <= 0:
            raise ValueError(
                "max_agent_vectors must be positive when agent polylines are enabled."
            )

        num_targets = len(target_agents)
        num_sources = len(objects)
        agent_vectors = torch.zeros(
            num_targets,
            num_sources,
            max_agent_vectors,
            self.VECTOR_FEATURE_DIM,
            dtype=torch.float32,
        )
        agent_vector_mask = torch.zeros(
            num_targets,
            num_sources,
            max_agent_vectors,
            dtype=torch.bool,
        )
        agent_polyline_mask = torch.zeros(
            num_targets,
            num_sources,
            dtype=torch.bool,
        )
        agent_types = torch.full(
            (num_targets, num_sources),
            self._agent_type_ids[UNKNOWN],
            dtype=torch.long,
        )
        agent_vector_attributes = torch.zeros(
            num_targets,
            num_sources,
            max_agent_vectors,
            2,
            dtype=torch.float32,
        )
        agent_positions = torch.zeros(
            num_targets,
            num_sources,
            2,
            dtype=torch.float32,
        )

        source_trajectories = []
        source_types = []
        source_track_ids = []
        for obj in objects:
            center = self._object_center(obj)
            past = as_xy_array(obj.get("past_traj"))
            if center is None or past is None:
                source_trajectories.append(None)
            else:
                trajectory = np.concatenate(
                    [past, center.reshape(1, 2)],
                    axis=0,
                )
                source_trajectories.append(
                    trajectory[-(max_agent_vectors + 1):]
                )
            class_name = obj.get(
                "agent_class",
                obj.get("class", UNKNOWN),
            )
            source_types.append(
                self._agent_type_ids.get(
                    str(class_name),
                    self._agent_type_ids[UNKNOWN],
                )
            )
            source_track_ids.append(obj.get("track_id"))

        for target_index, target in enumerate(target_agents):
            target_track_id = target["track_id"]
            for source_index, trajectory in enumerate(source_trajectories):
                if trajectory is None or trajectory.shape[0] < 2:
                    continue

                centered = trajectory - target["center"].reshape(1, 2)
                if rotate_to_target_heading:
                    centered = self._align_with_heading(
                        centered,
                        target["heading"],
                    )
                vectors = np.concatenate(
                    [centered[:-1], centered[1:]],
                    axis=-1,
                ).astype(np.float32)
                vector_count = min(max_agent_vectors, vectors.shape[0])
                vectors = vectors[-vector_count:]

                agent_vectors[
                    target_index,
                    source_index,
                    :vector_count,
                ] = torch.from_numpy(vectors)
                agent_vector_mask[
                    target_index,
                    source_index,
                    :vector_count,
                ] = True
                agent_polyline_mask[target_index, source_index] = True
                agent_types[target_index, source_index] = source_types[
                    source_index
                ]
                agent_vector_attributes[
                    target_index,
                    source_index,
                    :vector_count,
                    0,
                ] = torch.linspace(-1.0, 0.0, vector_count)
                agent_vector_attributes[
                    target_index,
                    source_index,
                    :vector_count,
                    1,
                ] = float(
                    (
                        target_track_id is not None
                        and source_track_ids[source_index] == target_track_id
                    )
                    or (
                        target_track_id is None
                        and source_index == target_index
                    )
                )
                midpoints = 0.5 * (vectors[:, :2] + vectors[:, 2:4])
                agent_positions[target_index, source_index] = torch.from_numpy(
                    midpoints.mean(axis=0).astype(np.float32)
                )

        return {
            "agent_vectors": agent_vectors,
            "agent_vector_mask": agent_vector_mask,
            "agent_polyline_mask": agent_polyline_mask,
            "agent_types": agent_types,
            "agent_vector_attributes": agent_vector_attributes,
            "agent_positions": agent_positions,
        }

    @staticmethod
    def _undo_heading_alignment(points, heading):
        """Undo only the crop-frame rotation while retaining target centering."""
        cos_h = math.cos(float(heading))
        sin_h = math.sin(float(heading))
        centered_x = points[:, 0] * cos_h - points[:, 1] * sin_h
        centered_y = points[:, 0] * sin_h + points[:, 1] * cos_h
        return np.stack([centered_x, centered_y], axis=-1).astype(np.float32)

    @staticmethod
    def _align_with_heading(points, heading):
        """Rotate target-centered points so the target heading becomes +x."""
        cos_h = math.cos(float(heading))
        sin_h = math.sin(float(heading))
        local_x = points[:, 0] * cos_h + points[:, 1] * sin_h
        local_y = -points[:, 0] * sin_h + points[:, 1] * cos_h
        return np.stack([local_x, local_y], axis=-1).astype(np.float32)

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
