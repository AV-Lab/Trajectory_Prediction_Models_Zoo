#!/usr/bin/env python3
"""Uniform-grid spatial index for canonical HD-map lane segments."""

import math
from dataclasses import dataclass

import numpy as np

from ..base import as_xy_array, item_geometry


@dataclass(frozen=True)
class SpatialQueryResult:
    """Projected local segments plus coarse-index diagnostics."""

    segment_ids: np.ndarray
    distances: np.ndarray
    projections: np.ndarray
    projection_fractions: np.ndarray
    candidate_segment_ids: np.ndarray
    queried_cells: tuple


class MapSpatialIndex:
    """Index directed lane segments in a uniform world-coordinate grid."""

    def __init__(self, map_data, cell_size_m=5.0):
        self.cell_size_m = float(cell_size_m)
        if not math.isfinite(self.cell_size_m) or self.cell_size_m <= 0.0:
            raise ValueError("cell_size_m must be a finite positive value.")

        self._build_segments(map_data or {})
        self._build_topology(map_data or {})
        self._build_grid()

    @property
    def num_segments(self):
        """Number of indexed non-degenerate lane segments."""
        return int(self.segment_starts.shape[0])

    @property
    def num_cells(self):
        """Number of occupied spatial-grid cells."""
        return len(self.grid)

    def _build_segments(self, map_data):
        starts = []
        ends = []
        lane_indices = []
        segment_orders = []
        lane_ids = []
        lane_to_segments = {}
        lane_records = {}

        for lane_index, lane in enumerate(map_data.get("lanes") or []):
            lane_id = str(lane.get("id", lane_index)) if isinstance(lane, dict) else str(lane_index)
            if lane_id in lane_records:
                raise ValueError(f"Duplicate lane ID: {lane_id!r}.")
            lane_ids.append(lane_id)
            lane_records[lane_id] = lane if isinstance(lane, dict) else {}
            lane_to_segments[lane_id] = []
            points = as_xy_array(item_geometry(lane))
            if points is None or points.shape[0] < 2:
                continue
            for order, (start, end) in enumerate(zip(points[:-1], points[1:])):
                delta = end - start
                length = float(np.linalg.norm(delta))
                if not math.isfinite(length) or length <= 1.0e-6:
                    continue
                segment_id = len(starts)
                starts.append(start)
                ends.append(end)
                lane_indices.append(lane_index)
                segment_orders.append(order)
                lane_to_segments[lane_id].append(segment_id)

        self.lane_ids = tuple(lane_ids)
        self.lane_to_segments = {
            lane_id: tuple(segment_ids)
            for lane_id, segment_ids in lane_to_segments.items()
        }
        self._lane_records = lane_records
        if starts:
            self.segment_starts = np.asarray(starts, dtype=np.float32)
            self.segment_ends = np.asarray(ends, dtype=np.float32)
        else:
            self.segment_starts = np.zeros((0, 2), dtype=np.float32)
            self.segment_ends = np.zeros((0, 2), dtype=np.float32)
        deltas = self.segment_ends - self.segment_starts
        self.segment_lengths = np.linalg.norm(deltas, axis=-1).astype(np.float32)
        self.segment_midpoints = (
            0.5 * (self.segment_starts + self.segment_ends)
        ).astype(np.float32)
        self.segment_directions = np.zeros_like(self.segment_starts)
        if self.num_segments:
            self.segment_directions = (
                deltas / self.segment_lengths[:, None]
            ).astype(np.float32)
        self.segment_lane_indices = np.asarray(lane_indices, dtype=np.int64)
        self.segment_orders = np.asarray(segment_orders, dtype=np.int64)

    def _build_topology(self, map_data):
        successors = [set() for _ in range(self.num_segments)]
        predecessors = [set() for _ in range(self.num_segments)]

        for segment_ids in self.lane_to_segments.values():
            for source, target in zip(segment_ids[:-1], segment_ids[1:]):
                successors[source].add(target)
                predecessors[target].add(source)

        self.lane_successors = {}
        self.lane_predecessors = {}
        self.lane_left_neighbors = {}
        self.lane_right_neighbors = {}
        known_lanes = set(self.lane_to_segments)
        for lane_id, lane in self._lane_records.items():
            declared_successors = self._lane_links(lane, "successors", known_lanes)
            declared_predecessors = self._lane_links(lane, "predecessors", known_lanes)
            self.lane_successors[lane_id] = declared_successors
            self.lane_predecessors[lane_id] = declared_predecessors
            self.lane_left_neighbors[lane_id] = self._lane_neighbor(
                lane, "left_neighbor", known_lanes
            )
            self.lane_right_neighbors[lane_id] = self._lane_neighbor(
                lane, "right_neighbor", known_lanes
            )

            source_segments = self.lane_to_segments[lane_id]
            if not source_segments:
                continue
            for successor_lane in declared_successors:
                target_segments = self.lane_to_segments[successor_lane]
                if target_segments:
                    successors[source_segments[-1]].add(target_segments[0])
                    predecessors[target_segments[0]].add(source_segments[-1])
            for predecessor_lane in declared_predecessors:
                predecessor_segments = self.lane_to_segments[predecessor_lane]
                if predecessor_segments:
                    successors[predecessor_segments[-1]].add(source_segments[0])
                    predecessors[source_segments[0]].add(predecessor_segments[-1])

        self.segment_successors = tuple(tuple(sorted(items)) for items in successors)
        self.segment_predecessors = tuple(tuple(sorted(items)) for items in predecessors)

    @staticmethod
    def _lane_links(lane, key, known_lanes):
        values = lane.get(key) or []
        return tuple(sorted({str(value) for value in values if str(value) in known_lanes}))

    @staticmethod
    def _lane_neighbor(lane, key, known_lanes):
        value = lane.get(key)
        if value is None or str(value) not in known_lanes:
            return None
        return str(value)

    def _build_grid(self):
        grid = {}
        for segment_id, (start, end) in enumerate(
            zip(self.segment_starts, self.segment_ends)
        ):
            minimum = np.minimum(start, end)
            maximum = np.maximum(start, end)
            min_cell = self._point_cell(minimum)
            max_cell = self._point_cell(maximum)
            for cell_x in range(min_cell[0], max_cell[0] + 1):
                for cell_y in range(min_cell[1], max_cell[1] + 1):
                    grid.setdefault((cell_x, cell_y), []).append(segment_id)
        self.grid = {
            cell: np.asarray(segment_ids, dtype=np.int64)
            for cell, segment_ids in grid.items()
        }

    def _point_cell(self, point):
        return (
            math.floor(float(point[0]) / self.cell_size_m),
            math.floor(float(point[1]) / self.cell_size_m),
        )

    def cells_for_radius(self, center, radius_m):
        """Return all grid cells intersecting a radius query's bounding box."""
        center, radius_m = self._validate_query(center, radius_m)
        minimum = center - radius_m
        maximum = center + radius_m
        min_cell = self._point_cell(minimum)
        max_cell = self._point_cell(maximum)
        return tuple(
            (cell_x, cell_y)
            for cell_x in range(min_cell[0], max_cell[0] + 1)
            for cell_y in range(min_cell[1], max_cell[1] + 1)
        )

    def candidate_segments(self, center, radius_m):
        """Return stable unique coarse candidates and queried cells."""
        cells = self.cells_for_radius(center, radius_m)
        chunks = [self.grid[cell] for cell in cells if cell in self.grid]
        if not chunks:
            return np.zeros((0,), dtype=np.int64), cells
        return np.unique(np.concatenate(chunks)), cells

    def query_window(self, center, radius_m, max_segments=None):
        """Project all segments retrieved from the square local grid window.

        The grid is only an acceleration index. This method intentionally does
        not perform a second circular-radius rejection after candidate lookup.
        """
        center, radius_m = self._validate_query(center, radius_m)
        self._validate_max_segments(max_segments)
        candidates, cells = self.candidate_segments(center, radius_m)
        return self._exact_query(
            center,
            radius_m,
            candidates,
            cells,
            max_segments=max_segments,
            filter_radius=False,
        )

    def query_radius(self, center, radius_m, max_segments=None):
        """Return exact distance-ranked lane segments inside a circular crop."""
        center, radius_m = self._validate_query(center, radius_m)
        self._validate_max_segments(max_segments)
        candidates, cells = self.candidate_segments(center, radius_m)
        return self._exact_query(
            center,
            radius_m,
            candidates,
            cells,
            max_segments=max_segments,
            filter_radius=True,
        )

    def query_radius_brute_force(self, center, radius_m, max_segments=None):
        """Run the exact query over every segment for validation/benchmarking."""
        center, radius_m = self._validate_query(center, radius_m)
        self._validate_max_segments(max_segments)
        candidates = np.arange(self.num_segments, dtype=np.int64)
        return self._exact_query(
            center,
            radius_m,
            candidates,
            (),
            max_segments=max_segments,
            filter_radius=True,
        )

    def _exact_query(
        self,
        center,
        radius_m,
        candidates,
        cells,
        max_segments,
        filter_radius,
    ):
        if candidates.size == 0:
            return SpatialQueryResult(
                segment_ids=np.zeros((0,), dtype=np.int64),
                distances=np.zeros((0,), dtype=np.float32),
                projections=np.zeros((0, 2), dtype=np.float32),
                projection_fractions=np.zeros((0,), dtype=np.float32),
                candidate_segment_ids=candidates,
                queried_cells=cells,
            )
        starts = self.segment_starts[candidates]
        deltas = self.segment_ends[candidates] - starts
        length_squared = np.sum(deltas * deltas, axis=-1)
        fractions = np.sum((center[None, :] - starts) * deltas, axis=-1)
        fractions = np.clip(fractions / length_squared, 0.0, 1.0)
        projections = starts + fractions[:, None] * deltas
        distances = np.linalg.norm(projections - center[None, :], axis=-1)
        keep = (
            distances <= radius_m + 1.0e-6
            if filter_radius
            else np.ones(distances.shape, dtype=bool)
        )
        segment_ids = candidates[keep]
        distances = distances[keep]
        projections = projections[keep]
        fractions = fractions[keep]
        order = np.lexsort((segment_ids, distances))
        if max_segments is not None:
            order = order[: int(max_segments)]
        return SpatialQueryResult(
            segment_ids=segment_ids[order].astype(np.int64, copy=False),
            distances=distances[order].astype(np.float32, copy=False),
            projections=projections[order].astype(np.float32, copy=False),
            projection_fractions=fractions[order].astype(np.float32, copy=False),
            candidate_segment_ids=candidates,
            queried_cells=cells,
        )

    @staticmethod
    def _validate_query(center, radius_m):
        center = np.asarray(center, dtype=np.float32)
        radius_m = float(radius_m)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("center must be a finite two-dimensional point.")
        if not math.isfinite(radius_m) or radius_m <= 0.0:
            raise ValueError("radius_m must be a finite positive value.")
        return center, radius_m

    @staticmethod
    def _validate_max_segments(max_segments):
        if max_segments is not None and int(max_segments) <= 0:
            raise ValueError("max_segments must be positive when provided.")

    def approximate_memory_bytes(self):
        """Return array and grid-membership storage, excluding Python overhead."""
        arrays = (
            self.segment_starts,
            self.segment_ends,
            self.segment_midpoints,
            self.segment_directions,
            self.segment_lengths,
            self.segment_lane_indices,
            self.segment_orders,
        )
        return int(
            sum(array.nbytes for array in arrays)
            + sum(values.nbytes for values in self.grid.values())
        )
