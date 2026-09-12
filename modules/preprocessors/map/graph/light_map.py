#!/usr/bin/env python3
"""Deterministic route-candidate extraction for lightweight map context."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..base import BaseMapFeaturePreprocessor, as_xy_array, require_map_data
from ..indexing import MapSpatialIndex


@dataclass(frozen=True)
class SeedSelection:
    """Distance-local, heading-compatible lane seeds for one agent."""

    seed_offsets: np.ndarray
    distance_local_offsets: np.ndarray
    compatible_offsets: np.ndarray
    observed_heading: object
    heading_conflict: bool


@dataclass(frozen=True)
class RouteHypothesis:
    """One ordered path through directed map segments."""

    seed_segment_id: int
    seed_lane_id: str
    segment_ids: tuple
    segment_fractions: tuple
    length_m: float


@dataclass(frozen=True)
class RouteExtractionResult:
    """Bounded successor routes generated from selected lane seeds."""

    routes: tuple
    maximum_distance_m: float
    routes_considered: int
    routes_truncated: bool


class LightMapPreprocessor(BaseMapFeaturePreprocessor):
    """Select plausible current lanes and traverse their successors.

    Preprocessing performs candidate generation only. It never assigns a
    probability or relevance score. A uniform grid retrieves local segments,
    exact distance identifies nearby unique lanes, and observed heading is a
    binary compatibility gate for moving vehicles and motorcyclists. Up to
    ``max_seeds`` compatible lanes are traversed through declared successors.
    """

    ROUTE_POINT_FEATURE_DIM = 4
    DIRECTED_AGENT_CLASSES = frozenset(("vehicle", "motorcyclist"))

    def __init__(
        self,
        max_route_points=128,
        max_seeds=1,
        max_routes=16,
        radius_m=10.0,
        cell_size_m=5.0,
        route_spacing_m=1.0,
        distance_ambiguity_m=1.0,
        heading_threshold_degrees=30.0,
        recency_ratio=2.0,
        stationary_threshold_m=0.05,
        initial_uncertainty_m=0.5,
        relative_uncertainty_growth=0.1,
        route_length_stddevs=6.0,
        cache_features=True,
    ):
        super().__init__(
            num_points=1,
            front_radius_m=radius_m,
            side_back_radius_m=radius_m,
            cache_features=cache_features,
        )
        self.max_route_points = int(max_route_points)
        self.max_seeds = int(max_seeds)
        self.max_routes = int(max_routes)
        self.radius_m = float(radius_m)
        self.cell_size_m = float(cell_size_m)
        self.route_spacing_m = float(route_spacing_m)
        self.distance_ambiguity_m = float(distance_ambiguity_m)
        self.heading_threshold_degrees = float(heading_threshold_degrees)
        self.recency_ratio = float(recency_ratio)
        self.stationary_threshold_m = float(stationary_threshold_m)
        self.initial_uncertainty_m = float(initial_uncertainty_m)
        self.relative_uncertainty_growth = float(relative_uncertainty_growth)
        self.route_length_stddevs = float(route_length_stddevs)
        self._validate_parameters()

    def _validate_parameters(self):
        super()._validate_parameters()
        positive = {
            "max_route_points": self.max_route_points,
            "max_seeds": self.max_seeds,
            "max_routes": self.max_routes,
            "radius_m": self.radius_m,
            "cell_size_m": self.cell_size_m,
            "route_spacing_m": self.route_spacing_m,
            "route_length_stddevs": self.route_length_stddevs,
        }
        for name, value in positive.items():
            if not math.isfinite(float(value)) or value <= 0:
                raise ValueError("{} must be finite and positive.".format(name))
        if self.max_routes < self.max_seeds:
            raise ValueError("max_routes must be at least max_seeds.")
        if (
            not math.isfinite(self.distance_ambiguity_m)
            or self.distance_ambiguity_m < 0.0
        ):
            raise ValueError(
                "distance_ambiguity_m must be finite and non-negative."
            )
        if (
            not math.isfinite(self.heading_threshold_degrees)
            or not 0.0 < self.heading_threshold_degrees <= 90.0
        ):
            raise ValueError(
                "heading_threshold_degrees must be in (0, 90]."
            )
        if not math.isfinite(self.recency_ratio) or self.recency_ratio < 1.0:
            raise ValueError("recency_ratio must be finite and at least one.")
        for name, value in (
            ("stationary_threshold_m", self.stationary_threshold_m),
            ("initial_uncertainty_m", self.initial_uncertainty_m),
            ("relative_uncertainty_growth", self.relative_uncertainty_growth),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("{} must be finite and non-negative.".format(name))

    def process_sample(
        self,
        sample,
        objects=None,
        cache_identity=None,
        prediction_steps=None,
    ):
        """Return fixed-size route tensors for every selected scene agent."""
        require_map_data(sample)
        if prediction_steps is None or int(prediction_steps) <= 0:
            raise ValueError("prediction_steps must be a positive integer.")
        prediction_steps = int(prediction_steps)
        config = {
            "name": "light_map",
            "implementation_version": 18,
            "max_route_points": self.max_route_points,
            "max_seeds": self.max_seeds,
            "max_routes": self.max_routes,
            "radius_m": self.radius_m,
            "cell_size_m": self.cell_size_m,
            "route_spacing_m": self.route_spacing_m,
            "distance_ambiguity_m": self.distance_ambiguity_m,
            "heading_threshold_degrees": self.heading_threshold_degrees,
            "recency_ratio": self.recency_ratio,
            "stationary_threshold_m": self.stationary_threshold_m,
            "initial_uncertainty_m": self.initial_uncertainty_m,
            "relative_uncertainty_growth": self.relative_uncertainty_growth,
            "route_length_stddevs": self.route_length_stddevs,
            "prediction_steps": prediction_steps,
        }
        return self._get_or_compute_features(
            cache_identity,
            config,
            lambda: self._compute_sample(sample, objects, prediction_steps),
        )

    def _compute_sample(self, sample, objects, prediction_steps):
        source_objects = objects if objects is not None else sample.get("objects", [])
        entries = []
        for obj in source_objects:
            center = self._object_center(obj)
            history = self._object_history(obj, center)
            if center is not None and history is not None:
                entries.append((obj, center, history))

        num_agents = len(entries)
        route_points = torch.zeros(
            num_agents,
            self.max_routes,
            self.max_route_points,
            self.ROUTE_POINT_FEATURE_DIM,
            dtype=torch.float32,
        )
        route_point_mask = torch.zeros(
            num_agents,
            self.max_routes,
            self.max_route_points,
            dtype=torch.bool,
        )
        route_mask = torch.zeros(
            num_agents, self.max_routes, dtype=torch.bool,
        )
        route_follow_mask = torch.zeros(num_agents, dtype=torch.bool)
        route_truncated_mask = torch.zeros(
            num_agents, self.max_routes, dtype=torch.bool,
        )

        index = MapSpatialIndex(
            require_map_data(sample), cell_size_m=self.cell_size_m,
        )
        for agent_index, (obj, center, history) in enumerate(entries):
            query = index.query_window(center, self.radius_m)
            if query.segment_ids.size == 0:
                continue
            agent_class = str(obj.get("agent_class", "unknown")).strip().lower()
            selection = self.select_seeds(
                query,
                index,
                history,
                use_heading=agent_class in self.DIRECTED_AGENT_CLASSES,
            )
            if (
                agent_class in self.DIRECTED_AGENT_CLASSES
                and selection.observed_heading is not None
            ):
                result = self.extract_routes(
                    selection,
                    index,
                    query,
                    history,
                    prediction_steps,
                )
                route_follow_mask[agent_index] = bool(result.routes)
            else:
                result = self._local_seed_routes(selection, index, query)
            self._write_route_tensors(
                result.routes,
                index,
                center,
                route_points[agent_index],
                route_point_mask[agent_index],
                route_mask[agent_index],
                route_truncated_mask[agent_index],
            )

        return {
            "route_points": route_points,
            "route_point_mask": route_point_mask,
            "route_mask": route_mask,
            "route_follow_mask": route_follow_mask,
            "route_truncated_mask": route_truncated_mask,
            "track_ids": [obj.get("track_id") for obj, _, _ in entries],
        }

    def select_seeds(self, query, spatial_index, past_positions, use_heading=True):
        """Select up to K unique distance-local compatible lane segments."""
        history = as_xy_array(past_positions)
        if history is None:
            raise ValueError("past_positions must contain finite 2D positions.")
        if query.segment_ids.size == 0:
            empty = np.zeros((0,), dtype=np.int64)
            return SeedSelection(empty, empty.copy(), empty.copy(), None, False)

        distance_limit = float(query.distances[0]) + self.distance_ambiguity_m
        local_offsets = np.flatnonzero(
            query.distances <= distance_limit + 1.0e-6
        )
        unique_lane_offsets = []
        selected_lanes = set()
        for offset in local_offsets:
            segment_id = int(query.segment_ids[offset])
            lane_id = self._lane_id(spatial_index, segment_id)
            if lane_id in selected_lanes:
                continue
            selected_lanes.add(lane_id)
            unique_lane_offsets.append(int(offset))
        distance_local = np.asarray(unique_lane_offsets, dtype=np.int64)

        observed_heading = self._observed_heading(history)
        if not use_heading or observed_heading is None:
            seeds = distance_local[:self.max_seeds]
            return SeedSelection(
                seeds, distance_local, distance_local, observed_heading, False,
            )

        directions = spatial_index.segment_directions[
            query.segment_ids[distance_local]
        ]
        cosine = directions @ observed_heading
        threshold = math.cos(math.radians(self.heading_threshold_degrees))
        compatible = distance_local[cosine >= threshold]
        seeds = compatible[:self.max_seeds]
        return SeedSelection(
            seeds,
            distance_local,
            compatible,
            observed_heading,
            bool(distance_local.size and not compatible.size),
        )

    def extract_routes(
        self,
        selection,
        spatial_index,
        query,
        past_positions,
        prediction_steps,
    ):
        """Traverse declared successors from every selected seed.

        Traversal performs no heading test, scoring, normalization, decay, or
        branch division. Breadth-first expansion is globally bounded by
        ``max_routes`` and every route is bounded by CV travel distance.
        """
        history = as_xy_array(past_positions)
        if history is None:
            raise ValueError("past_positions must contain finite 2D positions.")
        if int(prediction_steps) <= 0:
            raise ValueError("prediction_steps must be positive.")
        maximum_distance = self._maximum_route_distance(
            history, int(prediction_steps),
        )
        seed_ids = tuple(
            int(query.segment_ids[offset]) for offset in selection.seed_offsets
        )
        if not seed_ids:
            return RouteExtractionResult(
                routes=(),
                maximum_distance_m=maximum_distance,
                routes_considered=0,
                routes_truncated=False,
            )

        active = []
        completed = []
        for offset, seed_id in zip(selection.seed_offsets, seed_ids):
            start_fraction = float(query.projection_fractions[offset])
            length = float(spatial_index.segment_lengths[seed_id])
            available = max((1.0 - start_fraction) * length, 0.0)
            travelled = min(available, maximum_distance)
            end_fraction = min(
                start_fraction + travelled / max(length, 1.0e-12), 1.0,
            )
            state = {
                "seed_segment_id": seed_id,
                "seed_lane_id": self._lane_id(spatial_index, seed_id),
                "segment_ids": (seed_id,),
                "segment_fractions": ((start_fraction, end_fraction),),
                "length_m": travelled,
                "visited": frozenset((seed_id,)),
            }
            if travelled >= maximum_distance - 1.0e-6:
                completed.append(self._finish_route(state))
            else:
                active.append(state)

        routes_considered = len(seed_ids)
        truncated = False
        while active:
            state = active.pop(0)
            current_id = state["segment_ids"][-1]
            successors = [
                int(successor)
                for successor in spatial_index.segment_successors[current_id]
                if int(successor) not in state["visited"]
            ]
            successors.sort()
            if not successors:
                completed.append(self._finish_route(state))
                continue

            routes_considered += max(len(successors) - 1, 0)
            capacity = self.max_routes - len(active) - len(completed)
            if len(successors) > capacity:
                successors = successors[:max(capacity, 0)]
                truncated = True
            if not successors:
                completed.append(self._finish_route(state))
                continue

            remaining = maximum_distance - state["length_m"]
            for successor in successors:
                segment_length = float(spatial_index.segment_lengths[successor])
                travelled = min(segment_length, remaining)
                end_fraction = min(
                    travelled / max(segment_length, 1.0e-12), 1.0,
                )
                child = {
                    "seed_segment_id": state["seed_segment_id"],
                    "seed_lane_id": state["seed_lane_id"],
                    "segment_ids": state["segment_ids"] + (successor,),
                    "segment_fractions": state["segment_fractions"]
                    + ((0.0, end_fraction),),
                    "length_m": state["length_m"] + travelled,
                    "visited": state["visited"].union((successor,)),
                }
                if (
                    child["length_m"] >= maximum_distance - 1.0e-6
                    or travelled < segment_length - 1.0e-6
                ):
                    completed.append(self._finish_route(child))
                else:
                    active.append(child)

        return RouteExtractionResult(
            routes=tuple(completed),
            maximum_distance_m=maximum_distance,
            routes_considered=routes_considered,
            routes_truncated=truncated,
        )

    def _local_seed_routes(self, selection, spatial_index, query):
        """Represent distance-only seeds without directed propagation."""
        routes = []
        for offset in selection.seed_offsets:
            segment_id = int(query.segment_ids[offset])
            routes.append(RouteHypothesis(
                seed_segment_id=segment_id,
                seed_lane_id=self._lane_id(spatial_index, segment_id),
                segment_ids=(segment_id,),
                segment_fractions=((0.0, 1.0),),
                length_m=float(spatial_index.segment_lengths[segment_id]),
            ))
        return RouteExtractionResult(
            routes=tuple(routes),
            maximum_distance_m=0.0,
            routes_considered=len(routes),
            routes_truncated=False,
        )

    def _maximum_route_distance(self, history, prediction_steps):
        mean_step, step_deviation = self._motion_statistics(history)
        growth = max(
            step_deviation,
            self.relative_uncertainty_growth * mean_step,
        )
        uncertainty = self.initial_uncertainty_m + prediction_steps * growth
        return float(
            prediction_steps * mean_step
            + self.route_length_stddevs * uncertainty
        )

    def _motion_statistics(self, history):
        if history.shape[0] < 2:
            return 0.0, 0.0
        displacements = np.linalg.norm(np.diff(history, axis=0), axis=-1)
        weights = self._recency_weights(displacements.size)
        mean = float(np.sum(weights * displacements))
        variance = float(np.sum(weights * np.square(displacements - mean)))
        return mean, math.sqrt(max(variance, 0.0))

    def _observed_heading(self, history):
        """Return a recency-weighted unit heading from valid past motion."""
        if history.shape[0] < 2:
            return None
        motions = np.diff(history, axis=0)
        magnitudes = np.linalg.norm(motions, axis=-1)
        valid = magnitudes > self.stationary_threshold_m
        if not valid.any():
            return None
        weights = self._recency_weights(motions.shape[0])[valid]
        weights = weights / np.sum(weights)
        unit_motion = motions[valid] / magnitudes[valid, None]
        heading = np.sum(weights[:, None] * unit_motion, axis=0)
        magnitude = float(np.linalg.norm(heading))
        if magnitude <= 1.0e-9:
            return None
        return (heading / magnitude).astype(np.float32)

    def _recency_weights(self, count):
        if count <= 0:
            return np.zeros((0,), dtype=np.float32)
        if count == 1:
            return np.ones((1,), dtype=np.float32)
        relative_time = np.arange(count, dtype=np.float64) / float(count - 1)
        weights = np.power(self.recency_ratio, relative_time - 1.0)
        weights /= np.sum(weights)
        return weights.astype(np.float32)

    def _write_route_tensors(
        self,
        routes,
        spatial_index,
        center,
        route_points,
        point_mask,
        route_mask,
        truncated_mask,
    ):
        for route_index, route in enumerate(routes[:self.max_routes]):
            features, truncated = self._resample_route(
                route, spatial_index, center,
            )
            count = int(features.shape[0])
            if count == 0:
                continue
            route_points[route_index, :count].copy_(torch.as_tensor(
                features,
                dtype=route_points.dtype,
                device=route_points.device,
            ))
            point_mask[route_index, :count] = True
            route_mask[route_index] = True
            truncated_mask[route_index] = truncated

    def _resample_route(self, route, spatial_index, center):
        """Return uniformly arc-spaced relative XY/tangent route points."""
        polyline = []
        for segment_id, (start_fraction, end_fraction) in zip(
            route.segment_ids, route.segment_fractions,
        ):
            start = spatial_index.segment_starts[segment_id]
            delta = spatial_index.segment_ends[segment_id] - start
            clipped_start = start + float(start_fraction) * delta
            clipped_end = start + float(end_fraction) * delta
            if not polyline:
                polyline.append(clipped_start)
            elif np.linalg.norm(polyline[-1] - clipped_start) > 1.0e-3:
                raise ValueError("Successor route contains disconnected segments.")
            if np.linalg.norm(polyline[-1] - clipped_end) > 1.0e-9:
                polyline.append(clipped_end)

        if len(polyline) < 2:
            return np.zeros((0, 4), dtype=np.float32), False
        polyline = np.asarray(polyline, dtype=np.float64)
        deltas = np.diff(polyline, axis=0)
        lengths = np.linalg.norm(deltas, axis=-1)
        valid = lengths > 1.0e-9
        if not valid.all():
            keep = np.concatenate(([True], valid))
            polyline = polyline[keep]
            deltas = np.diff(polyline, axis=0)
            lengths = np.linalg.norm(deltas, axis=-1)
        if not lengths.size:
            return np.zeros((0, 4), dtype=np.float32), False

        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        total_length = float(cumulative[-1])
        targets = np.arange(
            0.0,
            total_length + 1.0e-9,
            self.route_spacing_m,
            dtype=np.float64,
        )
        if targets.size == 0 or total_length - targets[-1] > 1.0e-6:
            targets = np.concatenate((targets, [total_length]))
        truncated = targets.size > self.max_route_points
        if truncated:
            targets = targets[:self.max_route_points]

        points = np.column_stack([
            np.interp(targets, cumulative, polyline[:, dimension])
            for dimension in range(2)
        ])
        segment_indices = np.searchsorted(
            cumulative, targets, side="right",
        ) - 1
        segment_indices = np.clip(segment_indices, 0, lengths.size - 1)
        tangents = deltas[segment_indices] / lengths[segment_indices, None]
        features = np.concatenate((
            points - np.asarray(center, dtype=np.float64)[None, :2],
            tangents,
        ), axis=-1)
        return features.astype(np.float32), bool(truncated)

    @staticmethod
    def _finish_route(state):
        return RouteHypothesis(
            seed_segment_id=state["seed_segment_id"],
            seed_lane_id=state["seed_lane_id"],
            segment_ids=state["segment_ids"],
            segment_fractions=state["segment_fractions"],
            length_m=float(state["length_m"]),
        )

    @staticmethod
    def _lane_id(spatial_index, segment_id):
        lane_index = int(spatial_index.segment_lane_indices[int(segment_id)])
        return spatial_index.lane_ids[lane_index]

    @staticmethod
    def _object_history(obj, center):
        history = as_xy_array(obj.get("obs_traj"))
        if history is None:
            history = as_xy_array(obj.get("past_traj"))
        if history is None:
            return None if center is None else center.reshape(1, 2)
        if center is not None and not np.allclose(history[-1], center):
            history = np.concatenate([history, center.reshape(1, 2)], axis=0)
        return history.astype(np.float32, copy=False)
