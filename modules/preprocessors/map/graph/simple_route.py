#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch

from ..base import BaseMapFeaturePreprocessor, as_xy_array, item_geometry


# Simple route map feature preprocessor.

class SimpleRoutePreprocessor(BaseMapFeaturePreprocessor):
    """
    Build up to K connected target-centered route hypotheses per agent.

    For each agent, this selects the nearest current lane, follows connected
    predecessors and successors, and uses an agent-heading-aligned frame for
    selection and cropping. Output coordinates are either translation-only or
    heading-aligned according to ``rotate_to_target_heading``. The route is
    clipped by arc length, resampled, and augmented with per-point direction.

    Returns:
        routes ([N, K, M, 4]): Per agent, ranked connected routes resampled to
            num_points as [x, y, dx, dy] centered at the agent's current
            position in the configured coordinate frame.
        route_mask ([N, K]): True where a route was found for the agent.
        track_ids (list): Track id per agent, in output order.
    """

    #: Number of features per lane point (x, y, dx, dy).
    POINT_FEATURE_DIM = 4
    #: Convert current-lane heading error in radians to the distance score.
    CURRENT_ANGLE_WEIGHT_M = 3.0

    def __init__(
        self,
        num_points,
        num_routes,
        front_radius_m,
        side_back_radius_m,
        rotate_to_target_heading,
    ):
        super().__init__(
            num_points=num_points,
            front_radius_m=front_radius_m,
            side_back_radius_m=side_back_radius_m,
        )
        self.num_routes = int(num_routes)
        self.rotate_to_target_heading = bool(rotate_to_target_heading)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured route-preprocessor parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.num_routes <= 0:
            raise ValueError("num_routes must be positive.")

    def process_sample(self, sample, objects=None):
        """
        Build ranked route features for every agent in a sample.

        Args:
            sample (dict): A scene sample with "map_data" and objects.
            objects (list or None): Optional explicit object list; defaults to
                the sample's objects.

        Returns:
            dict: {"routes" [N, K, M, 4], "route_mask" [N, K],
                "track_ids": [...]}.
        """
        agents = self._extract_agents(sample, objects=objects)
        num_agents = len(agents)

        routes = torch.zeros(
            num_agents,
            self.num_routes,
            self.num_points,
            self.POINT_FEATURE_DIM,
            dtype=torch.float32,
        )
        route_mask = torch.zeros(
            num_agents, self.num_routes, dtype=torch.bool
        )

        lanes = self._lane_records(sample.get("map_data"))
        for agent_index, agent in enumerate(agents):
            centered_routes = self._connected_local_routes(agent, lanes)
            for route_index, centered_route in enumerate(centered_routes):
                route_points = self._build_local_route(centered_route)
                if route_points is None:
                    continue
                routes[agent_index, route_index] = route_points
                route_mask[agent_index, route_index] = True

        return {
            "routes": routes,
            "route_mask": route_mask,
            "track_ids": [agent["track_id"] for agent in agents],
            "target_headings": torch.tensor(
                [agent["heading"] for agent in agents],
                dtype=torch.float32,
            ),
        }

    @staticmethod
    def _lane_records(map_data):
        """Keep lane geometry and topology from the unified map contract."""
        records = []
        for index, lane in enumerate((map_data or {}).get("lanes") or []):
            points = as_xy_array(item_geometry(lane))
            if points is None:
                continue

            lane_dict = lane if isinstance(lane, dict) else {}
            lane_id = lane_dict.get("id")
            records.append({
                "index": index,
                "id": None if lane_id is None else str(lane_id),
                "points": points,
                "predecessors": SimpleRoutePreprocessor._link_ids(
                    lane_dict.get("predecessors")
                ),
                "successors": SimpleRoutePreprocessor._link_ids(
                    lane_dict.get("successors")
                ),
            })
        return records

    @staticmethod
    def _link_ids(values):
        if values is None:
            return ()
        if not isinstance(values, (list, tuple, set, np.ndarray)):
            values = (values,)
        return tuple(str(value) for value in values if value is not None)

    def _connected_local_routes(self, agent, lanes):
        """
        Build ranked routes centered on the agent in the configured frame.

        A heading-aligned frame is used internally for the asymmetric crop and
        lane ranking. Heading-aligned output keeps that frame; world-axis
        output applies the inverse rotation while preserving centering.
        """
        agent_direction = np.asarray(
            [np.cos(agent["heading"]), np.sin(agent["heading"])],
            dtype=np.float32,
        )

        # STEP 1 — LOCAL COORDINATE FRAME AND CROP.
        # The final observed agent heading defines +x. Only lanes intersecting
        # this agent-aligned crop can be selected as the current lane.
        local_candidates = self._local_crop_candidates(agent, lanes)

        # STEP 2 — CURRENT-LANE SELECTION.
        # Rank nearby lanes by distance plus disagreement with the same final
        # observed agent heading used to create the local frame.
        current = self._select_current_lane(local_candidates)
        if current is None:
            return []

        by_id = {lane["id"]: lane for lane in lanes if lane["id"] is not None}
        used = {current["index"]}

        predecessors = self._backward_context(
            current, by_id, used, agent_direction
        )
        successor_routes = self._successor_routes(
            current, by_id, used, agent_direction
        )

        centered_routes = []
        for successors in successor_routes:
            route = list(reversed(predecessors)) + [current] + successors
            world_points = self._join_polylines(
                [lane["points"] for lane in route]
            )
            heading_aligned_points = self._to_local(
                world_points,
                agent["center"],
                agent["heading"],
            )
            clipped = self._clip_around_origin(heading_aligned_points)
            centered_routes.append(
                clipped
                if self.rotate_to_target_heading
                else self._undo_heading_alignment(
                    clipped,
                    agent["heading"],
                )
            )
        return centered_routes

    def _connected_local_lane(self, agent, lanes):
        """Backward-compatible helper returning the best centered route."""
        routes = self._connected_local_routes(agent, lanes)
        return routes[0] if routes else None

    @staticmethod
    def _undo_heading_alignment(points, heading):
        """
        Convert heading-aligned points to translation-only centered points.

        ``BaseMapFeaturePreprocessor._to_local`` first translates by the agent
        center and then rotates by ``-heading``. This applies only the inverse
        rotation; the translation remains removed.
        """
        cos_h = np.cos(float(heading))
        sin_h = np.sin(float(heading))
        centered_x = points[:, 0] * cos_h - points[:, 1] * sin_h
        centered_y = points[:, 0] * sin_h + points[:, 1] * cos_h
        return np.stack([centered_x, centered_y], axis=-1).astype(np.float32)

    def _local_crop_candidates(self, agent, lanes):
        candidates = []
        for lane in lanes:
            local_points = self._to_local(
                lane["points"],
                agent["center"],
                agent["heading"],
            )
            if not self._inside_crop(local_points).any():
                continue

            distance, angle = self._origin_distance_and_angle(
                local_points
            )
            candidate = dict(lane)
            candidate["local_points"] = local_points
            candidate["distance"] = distance
            candidate["heading_angle"] = angle
            candidates.append(candidate)
        return candidates

    def _select_current_lane(self, candidates):
        if not candidates:
            return None

        # CURRENT-LANE FORMULA:
        # score = distance + angle_weight * smallest_angle(agent, lane segment)
        return min(
            candidates,
            key=lambda lane: (
                lane["distance"]
                + self.CURRENT_ANGLE_WEIGHT_M * lane["heading_angle"],
                lane["distance"],
                str(lane["id"]),
            ),
        )

    def _successor_routes(self, current, by_id, used, agent_direction):
        """Beam-search the K lowest cumulative successor-angle routes."""
        beam = [{
            "lanes": [],
            "cursor": current,
            "used": set(used),
            "distance": 0.0,
            "angle_score": 0.0,
        }]
        completed = []

        for _ in range(len(by_id) + 1):
            expanded = []
            for hypothesis in beam:
                if hypothesis["distance"] >= self.crop.front_radius_m:
                    completed.append(hypothesis)
                    continue

                candidates = self._declared_lanes(
                    hypothesis["cursor"]["successors"],
                    by_id,
                    hypothesis["used"],
                )
                if not candidates:
                    completed.append(hypothesis)
                    continue

                for lane in candidates:
                    expanded.append({
                        "lanes": hypothesis["lanes"] + [lane],
                        "cursor": lane,
                        "used": hypothesis["used"] | {lane["index"]},
                        "distance": (
                            hypothesis["distance"]
                            + self._polyline_length(lane["points"])
                        ),
                        "angle_score": (
                            hypothesis["angle_score"]
                            + self._lane_heading_angle(
                                lane["points"], agent_direction
                            )
                        ),
                    })

            if not expanded:
                break
            beam = sorted(expanded, key=self._route_hypothesis_key)[
                : self.num_routes
            ]

        completed.extend(beam)
        ranked = sorted(completed, key=self._route_hypothesis_key)

        routes = []
        seen = set()
        for hypothesis in ranked:
            route_key = tuple(lane["index"] for lane in hypothesis["lanes"])
            if route_key in seen:
                continue
            seen.add(route_key)
            routes.append(hypothesis["lanes"])
            if len(routes) == self.num_routes:
                break
        return routes or [[]]

    @staticmethod
    def _route_hypothesis_key(hypothesis):
        return (
            hypothesis["angle_score"],
            -hypothesis["distance"],
            tuple(str(lane["id"]) for lane in hypothesis["lanes"]),
        )

    def _backward_context(self, current, by_id, used, agent_direction):
        """Follow heading-aligned declared predecessors for the rear context."""
        route = []
        distance = 0.0
        while distance < self.crop.side_back_radius_m:
            candidates = [
                lane
                for lane in self._declared_lanes(
                    current["predecessors"], by_id, used
                )
            ]
            if not candidates:
                break
            chosen = min(
                candidates,
                key=lambda lane: (
                    self._lane_heading_angle(
                        lane["points"], agent_direction
                    ),
                    str(lane["id"]),
                ),
            )
            route.append(chosen)
            used.add(chosen["index"])
            distance += self._polyline_length(chosen["points"])
            current = chosen
        return route

    @staticmethod
    def _declared_lanes(link_ids, by_id, used):
        return [
            by_id[lane_id]
            for lane_id in link_ids
            if lane_id in by_id and by_id[lane_id]["index"] not in used
        ]

    @staticmethod
    def _origin_distance_and_angle(local_points):
        if local_points.shape[0] == 1:
            return float(np.linalg.norm(local_points[0])), np.pi

        starts = local_points[:-1]
        segments = np.diff(local_points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        safe_lengths_sq = np.maximum(np.square(lengths), 1.0e-12)
        fractions = -np.sum(starts * segments, axis=1) / safe_lengths_sq
        fractions = np.clip(fractions, 0.0, 1.0)
        projections = starts + fractions[:, None] * segments
        nearest = int(np.argmin(np.square(projections).sum(axis=1)))
        distance = float(np.linalg.norm(projections[nearest]))
        cosine = (
            float(segments[nearest, 0] / lengths[nearest])
            if lengths[nearest] > 1.0e-6
            else -1.0
        )
        angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
        return distance, angle

    @staticmethod
    def _lane_heading_angle(points, agent_direction):
        direction = points[-1] - points[0]
        norm = float(np.linalg.norm(direction))
        if norm > 1.0e-6:
            cosine = float(np.dot(direction / norm, agent_direction))
            return float(np.arccos(np.clip(cosine, -1.0, 1.0)))
        return float(np.pi)

    @staticmethod
    def _polyline_length(points):
        if points.shape[0] < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    @staticmethod
    def _join_polylines(polylines):
        pieces = []
        for points in polylines:
            if pieces and np.linalg.norm(points[0] - pieces[-1][-1]) < 1.0e-6:
                points = points[1:]
            if points.shape[0]:
                pieces.append(points)
        return np.concatenate(pieces, axis=0)

    def _clip_around_origin(self, points):
        if points.shape[0] < 2:
            return points

        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
        valid = lengths > 1.0e-6
        if not valid.any():
            return points[:1]

        safe_lengths_sq = np.maximum(np.square(lengths), 1.0e-12)
        fractions = -np.sum(points[:-1] * segments, axis=1) / safe_lengths_sq
        fractions = np.clip(fractions, 0.0, 1.0)
        projections = points[:-1] + fractions[:, None] * segments
        nearest_segment = int(np.argmin(np.square(projections).sum(axis=1)))
        origin_s = (
            cumulative[nearest_segment]
            + fractions[nearest_segment] * lengths[nearest_segment]
        )

        start_s = max(0.0, origin_s - self.crop.side_back_radius_m)
        end_s = min(cumulative[-1], origin_s + self.crop.front_radius_m)
        interior = points[(cumulative > start_s) & (cumulative < end_s)]
        clipped = np.concatenate(
            [
                self._point_at_arc_length(points, cumulative, start_s)[None],
                interior,
                self._point_at_arc_length(points, cumulative, end_s)[None],
            ],
            axis=0,
        )
        keep = np.concatenate(
            [[True], np.linalg.norm(np.diff(clipped, axis=0), axis=1) > 1.0e-6]
        )
        return clipped[keep].astype(np.float32)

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

    def _build_local_route(self, local_route):
        """
        Build ordered features from one connected target-centered route.

        Args:
            local_route (np.ndarray): Connected route [P, 2] in the configured
                target-centered frame.

        Returns:
            torch.Tensor or None: Route points [M, 4], or None if empty.
        """
        if local_route is None or local_route.shape[0] == 0:
            return None

        sampled_positions = self._sample_polyline(local_route)
        directions = self.polyline_directions(sampled_positions)
        route_points = np.concatenate([sampled_positions, directions], axis=-1)
        return torch.from_numpy(route_points.astype(np.float32))
