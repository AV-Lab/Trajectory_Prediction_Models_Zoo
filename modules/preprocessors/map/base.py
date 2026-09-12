#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch

from .caching import MapFeatureCache


MAP_LAYER_KEYS = (
    "lanes",
    "lane_boundaries",
    "road_lines",
    "road_edges",
    "crosswalks",
    "speed_bumps",
    "driveways",
    "driveable_areas",
    "stop_signs",
)


@dataclass(frozen=True)
class MapCropConfig:
    front_radius_m: float = 100.0
    side_back_radius_m: float = 30.0

    def __post_init__(self):
        if self.front_radius_m <= 0.0:
            raise ValueError("front_radius_m must be positive.")
        if self.side_back_radius_m <= 0.0:
            raise ValueError("side_back_radius_m must be positive.")


@dataclass
class LocalPolyline:
    points: np.ndarray
    distance: float
    layer_name: str


def as_xy_array(points):
    if points is None:
        return None

    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        return None

    arr = arr[:, :2]
    if not np.isfinite(arr).all():
        return None
    return arr


def item_geometry(item):
    if isinstance(item, dict):
        for key in ("polyline", "centerline", "polygon", "points"):
            if item.get(key) is not None:
                return item.get(key)
        return None
    return item


def require_map_data(sample):
    """Return map data or fail when a map-aware pipeline received none."""
    if not isinstance(sample, dict):
        raise TypeError("Map preprocessing requires a scene sample dictionary.")
    map_data = sample.get("map_data")
    if not isinstance(map_data, dict):
        raise ValueError(
            "Map-aware preprocessing received no map_data. Construct the "
            "dataset with load_map=True; motion-only fallback is not allowed."
        )
    return map_data


def map_layers_from_data(map_data):
    """
    Group the unified map contract into geometry layers keyed by layer name.

    Reads the top-level unified map schema (lanes / polygons / polylines); the
    legacy nested "vector" schema is no longer used. Lanes contribute their
    centerline to the "lanes" layer. Typed polygons and polylines are routed to
    the matching layer by their "type" field.

    Args:
        map_data (dict or None): Unified map_data with top-level "lanes",
            "polygons", and "polylines".

    Returns:
        dict[str, list[np.ndarray]]: Layer name -> list of [P, 2] point arrays.
    """
    map_data = map_data or {}
    layers = {key: [] for key in MAP_LAYER_KEYS}

    # Lanes: use each lane's centerline.
    for lane in map_data.get("lanes") or []:
        _append_geometry(layers["lanes"], lane)

    # Typed closed areas.
    polygon_layer_by_type = {
        "crosswalk": "crosswalks",
        "drivable_area": "driveable_areas",
        "intersection": "driveable_areas",
    }
    for polygon in map_data.get("polygons") or []:
        if not isinstance(polygon, dict):
            continue
        layer_name = polygon_layer_by_type.get(polygon.get("type"))
        if layer_name is not None:
            _append_geometry(layers[layer_name], polygon)

    # Typed open lines that are not lanes.
    polyline_layer_by_type = {
        "road_edge": "road_edges",
        "road_line": "road_lines",
    }
    for polyline in map_data.get("polylines") or []:
        if not isinstance(polyline, dict):
            continue
        layer_name = polyline_layer_by_type.get(polyline.get("type"), "road_lines")
        _append_geometry(layers[layer_name], polyline)

    return layers


def _append_geometry(polylines, item):
    points = as_xy_array(item_geometry(item))
    if points is not None:
        polylines.append(points)


class BaseMapFeaturePreprocessor(ABC):
    """
    Base class for target-local map feature builders.

    These preprocessors decide which map polylines are relevant for each agent
    and convert them into model-ready tensors. Neural map encoders should only
    consume these tensors; they should not perform candidate search.
    """

    def __init__(
        self,
        num_points,
        front_radius_m,
        side_back_radius_m,
        cache_features=False,
    ):
        self.num_points = int(num_points)
        self.front_radius_m = float(front_radius_m)
        self.side_back_radius_m = float(side_back_radius_m)
        self.cache_features = bool(cache_features)
        # Cache use is activated explicitly by TrainingPipeline.fit().  A map
        # preprocessor constructed for evaluation or inference must always
        # compute from its input sample and must never read persistent features.
        self.feature_cache = None
        BaseMapFeaturePreprocessor._validate_parameters(self)

        self.crop = MapCropConfig(
            front_radius_m=self.front_radius_m,
            side_back_radius_m=self.side_back_radius_m,
        )

    def _validate_parameters(self):
        """Validate configured map-preprocessor parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.num_points <= 0:
            raise ValueError("num_points must be positive.")

    def __call__(self, sample, objects=None, **kwargs):
        return self.process_sample(sample, objects=objects, **kwargs)

    @abstractmethod
    def process_sample(self, sample, objects=None):
        pass

    def _get_or_compute_features(
        self,
        cache_identity,
        preprocessor_config,
        compute,
    ):
        """Use the active training cache when a stable identity is present."""
        if self.feature_cache is None or cache_identity is None:
            return compute()
        return self.feature_cache.get_or_compute(
            cache_identity,
            preprocessor_config,
            compute,
        )

    def cache_info(self):
        """Return process-local cache counters."""
        if self.feature_cache is None:
            return {"hits": 0, "misses": 0, "writes": 0, "recoveries": 0}
        return self.feature_cache.info()

    def enable_training_cache(self, root):
        """Activate a cache owned by the current training run."""
        if not self.cache_features:
            raise RuntimeError(
                "Cannot enable a training cache when cache_features=False."
            )
        if self.feature_cache is not None:
            raise RuntimeError("A map-feature cache is already active.")
        self.feature_cache = MapFeatureCache(root=root)

    def disable_cache(self):
        """Disable map-feature caching without deleting external files."""
        self.feature_cache = None

    def _extract_agents(self, sample, objects=None):
        objects = objects if objects is not None else sample.get("objects", [])
        agents = []

        for obj in objects:
            center = self._object_center(obj)
            if center is None:
                continue

            heading = self._object_heading(obj, center=center)
            agents.append({
                "center": center,
                "heading": heading,
                "track_id": obj.get("track_id"),
            })

        return agents

    def _object_center(self, obj):
        for key in ("current_center", "center"):
            if obj.get(key) is not None:
                return self._to_xy(obj.get(key))

        current_state = obj.get("current_state") or {}
        if current_state.get("center") is not None:
            return self._to_xy(current_state.get("center"))

        for key in ("obs_traj", "past_traj"):
            points = as_xy_array(obj.get(key))
            if points is not None:
                return points[-1]

        return None

    def _object_heading(self, obj, center=None):
        for key in ("current_heading", "heading", "yaw"):
            value = self._to_scalar(obj.get(key))
            if value is not None:
                return value

        current_state = obj.get("current_state") or {}
        for key in ("heading", "yaw"):
            value = self._to_scalar(current_state.get(key))
            if value is not None:
                return value

        inferred = self._infer_heading_from_history(obj, center=center)
        return 0.0 if inferred is None else inferred

    def _infer_heading_from_history(self, obj, center=None):
        obs = obj.get("obs_traj")
        if obs is None:
            past = obj.get("past_traj")
            if past is not None and center is not None:
                obs = list(past) + [center]

        arr = as_xy_array(obs)
        if arr is None or arr.shape[0] < 2:
            return None

        delta = arr[-1] - arr[-2]
        if float(np.linalg.norm(delta)) < 1.0e-6:
            return None

        return float(math.atan2(delta[1], delta[0]))

    @staticmethod
    def _to_xy(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        if arr.shape[0] < 2 or not np.isfinite(arr[:2]).all():
            return None
        return arr[:2]

    @staticmethod
    def _to_scalar(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
        if arr.shape[0] < 1 or not np.isfinite(arr[0]):
            return None
        return float(arr[0])

    def _candidate_polylines(self, map_data, origin, heading, layer_names):
        layers = map_layers_from_data(map_data)
        candidates = []

        for layer_name in layer_names:
            for points in layers.get(layer_name, []):
                local_points = self._to_local(points, origin, heading)
                inside = self._inside_crop(local_points)
                if not inside.any():
                    continue

                cropped = local_points[inside]
                if cropped.shape[0] < 1:
                    continue

                distance = float(np.linalg.norm(cropped, axis=-1).min())
                candidates.append(
                    LocalPolyline(
                        points=cropped.astype(np.float32),
                        distance=distance,
                        layer_name=layer_name,
                    )
                )

        candidates.sort(key=lambda item: item.distance)
        return candidates

    @staticmethod
    def _to_local(points, origin, heading):
        shifted = points[:, :2] - origin.reshape(1, 2)
        cos_h = math.cos(float(heading))
        sin_h = math.sin(float(heading))

        local_x = shifted[:, 0] * cos_h + shifted[:, 1] * sin_h
        local_y = -shifted[:, 0] * sin_h + shifted[:, 1] * cos_h
        return np.stack([local_x, local_y], axis=-1)

    def _inside_crop(self, local_points):
        return (
            (local_points[:, 0] >= -self.crop.side_back_radius_m)
            & (local_points[:, 0] <= self.crop.front_radius_m)
            & (np.abs(local_points[:, 1]) <= self.crop.side_back_radius_m)
        )

    @staticmethod
    def polyline_directions(points):
        """
        Compute a unit tangent (direction of travel) at each polyline point.

        The tangent at each point uses the forward difference to the next point;
        the last point reuses the previous tangent. Zero-length segments yield a
        zero vector.

        Args:
            points (np.ndarray): Polyline points [M, 2].

        Returns:
            np.ndarray: Unit tangents [M, 2].
        """
        points = np.asarray(points, dtype=np.float32)
        directions = np.zeros_like(points)
        if points.shape[0] < 2:
            return directions

        deltas = points[1:] - points[:-1]
        norms = np.linalg.norm(deltas, axis=-1, keepdims=True)
        norms = np.where(norms < 1.0e-6, 1.0, norms)
        unit = deltas / norms
        directions[:-1] = unit
        directions[-1] = unit[-1]
        return directions.astype(np.float32)

    def _sample_polyline(self, points):
        points = as_xy_array(points)
        if points is None:
            return np.zeros((self.num_points, 2), dtype=np.float32)

        if points.shape[0] == 1:
            return np.repeat(points, self.num_points, axis=0).astype(np.float32)

        segment_lengths = np.linalg.norm(points[1:] - points[:-1], axis=-1)
        total_length = float(segment_lengths.sum())
        if total_length < 1.0e-6:
            return np.repeat(points[:1], self.num_points, axis=0).astype(np.float32)

        cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        targets = np.linspace(0.0, total_length, self.num_points)
        sampled = np.empty((self.num_points, 2), dtype=np.float32)

        for idx, distance in enumerate(targets):
            right = int(np.searchsorted(cumulative, distance, side="right"))
            seg_idx = min(max(right - 1, 0), len(segment_lengths) - 1)
            start = cumulative[seg_idx]
            length = max(float(segment_lengths[seg_idx]), 1.0e-6)
            alpha = (distance - start) / length
            sampled[idx] = points[seg_idx] + alpha * (points[seg_idx + 1] - points[seg_idx])

        return sampled
