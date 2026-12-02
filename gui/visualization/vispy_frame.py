#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

from .vispy_utils import (
    BOX_Z,
    COV_Z,
    CURRENT_Z,
    EGO_Z,
    GT_COLOR,
    GT_Z,
    LIDAR_COV_Z,
    LIDAR_EGO_Z,
    LIDAR_GT_Z,
    LIDAR_MAP_Z,
    LIDAR_MARKER_Z,
    LIDAR_PAST_Z,
    LIDAR_PRED_Z,
    MAP_LAYER_STYLES,
    MAP_Z,
    PAST_Z,
    PLANAR_TRAJECTORY_Z,
    PRED_Z,
    _box_edge_segments,
    _dashed_segments,
    _ellipse_segments,
    _last_xy,
    _point3,
    _preload_image,
    _preprocess_lidar,
    _segment_points,
    _segments_from_polyline,
    _short,
    _xy3,
    agent_class_color,
    is_image_mode,
    is_lidar_mode,
)


class FrameDataBuilder:
    def __init__(self, mode_getter, image_size_getter):
        self._mode_getter = mode_getter
        self._image_size_getter = image_size_getter
        self.mode = ""
        self.world_origin = np.zeros(3, dtype=np.float32)
        self.active_image_size = None
        self.last_ego_origin = None
        self.static_scene_origin = None
        self._map_cache_key = None
        self._map_cache_value = None

    def reset_origin(self):
        self.world_origin = np.zeros(3, dtype=np.float32)
        self.active_image_size = None
        self.last_ego_origin = None
        self.static_scene_origin = None
        self._map_cache_key = None
        self._map_cache_value = None

    def clone(self):
        other = FrameDataBuilder(self._mode_getter, self._image_size_getter)
        other.mode = self.mode
        other.world_origin = self.world_origin.copy()
        other.active_image_size = self.active_image_size
        other.last_ego_origin = None if self.last_ego_origin is None else self.last_ego_origin.copy()
        other.static_scene_origin = (
            None
            if self.static_scene_origin is None
            else self.static_scene_origin.copy()
        )
        other._map_cache_key = self._map_cache_key
        other._map_cache_value = self._map_cache_value
        return other

    def build(self, result, lidar_range, point_size):
        self.mode = self._mode_from_result(result)
        image_info = _preload_image(result.get("image"))
        self.active_image_size = (
            (float(image_info["w"]), float(image_info["h"]))
            if image_info is not None else None
        )
        self.world_origin = self._choose_origin(result)

        ego_pts = np.empty((0, 3), dtype=np.float32)
        ego_box_pts = np.empty((0, 3), dtype=np.float32)
        camera_follow_center = None
        hover_targets = []
        show_boxes = self._uses_boxes()

        ego_state = result.get("ego_state") or {}
        if ego_state:
            ego_raw = ego_state["center"]
            ego_center = self._local_point(ego_raw, z=self._ego_z())
            if ego_center is not None:
                camera_follow_center = ego_center
                ego_pts = np.asarray([ego_center], dtype=np.float32)
                if show_boxes:
                    ego_box_pts = _segment_points(self._ego_box_segments(ego_state, ego_center))
                hover_targets.append({
                    "point": ego_center,
                    "text": self._fmt_xy_label(_xy3(ego_raw), "ego"),
                })

        current_pts = []
        current_colors = []
        past_parts = []
        past_color_parts = []
        gt_parts = []
        gt_color_parts = []
        pred_parts = []
        pred_color_parts = []
        cov_segs = []
        cov_color_parts = []
        box_parts = []
        box_color_parts = []
        for item in result.get("items") or []:
            agent_class = item.get("agent_class")
            marker_color = agent_class_color(agent_class, alpha=1.0)
            past_color = agent_class_color(agent_class, alpha=0.72)
            box_color = agent_class_color(agent_class, alpha=0.96)
            current_raw = item.get("current")
            current_z = self._item_lidar_z(item, self._marker_z())
            past_z = self._item_lidar_z(item, self._past_z())
            gt_z = self._item_lidar_z(item, self._gt_z())
            pred_z = self._item_lidar_z(item, self._pred_z())
            cov_z = self._item_lidar_z(item, self._cov_z())

            current = self._local_point(current_raw, z=current_z)
            if current is not None:
                current_pts.append(current)
                current_colors.append(marker_color)
                hover_targets.append({
                    "point": current,
                    "text": self._fmt_xy_label(_xy3(current_raw), agent_class),
                })
            if show_boxes:
                box_pts = _segment_points(self._box_segments(item, current))
                if len(box_pts):
                    box_parts.append(box_pts)
                    box_color_parts.append(self._colors_like(box_pts, box_color))

            past = self._append_current(
                self._local_polyline(item.get("past")),
                current,
            )
            gt = self._with_current(current, self._local_polyline(item.get("ground_truth")))
            seg = _dashed_segments(past, past_z)
            if len(seg):
                past_parts.append(seg)
                past_color_parts.append(self._colors_like(seg, past_color))
            seg = _segments_from_polyline(gt, gt_z)
            if len(seg):
                gt_parts.append(seg)
                gt_color_parts.append(self._colors_like(seg, GT_COLOR))
            if gt.shape[0] > 0:
                gt_label = _last_xy(item.get("ground_truth"))
                if gt_label is None:
                    gt_label = gt[-1] + self.world_origin[:2]
                hover_targets.append({
                    "point": _point3(gt[-1], gt_z),
                    "text": self._fmt_xy_label(gt_label, agent_class),
                })
            predictions = item.get("predictions")
            if predictions is not None:
                predictions = np.asarray(predictions, dtype=float)
                if predictions.ndim == 2:
                    predictions = predictions[None, ...]

                probabilities = item.get("probabilities")
                if probabilities is None:
                    mode_alphas = np.full(len(predictions), 0.72)
                else:
                    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
                    maximum = np.max(probabilities) if len(probabilities) else 0.0
                    relative = probabilities / maximum if maximum > 0.0 else np.ones(len(predictions))
                    mode_alphas = 0.18 + 0.78 * relative

                covariances = item.get("covariances")
                if covariances is not None:
                    covariances = np.asarray(covariances, dtype=float)
                    if covariances.ndim == 3:
                        covariances = covariances[None, ...]

                for mode_index, prediction in enumerate(predictions):
                    local_prediction = self._local_polyline(prediction)
                    displayed_prediction = self._with_current(current, local_prediction)
                    mode_color = agent_class_color(
                        agent_class,
                        alpha=float(mode_alphas[mode_index]),
                    )
                    seg = _segments_from_polyline(displayed_prediction, pred_z)
                    if len(seg):
                        pred_parts.append(seg)
                        pred_color_parts.append(self._colors_like(seg, mode_color))

                    if local_prediction.shape[0] > 0:
                        hover_targets.append({
                            "point": _point3(local_prediction[-1], pred_z),
                            "text": self._fmt_xy_label(prediction[-1], agent_class),
                        })

                    if covariances is not None and item["target_agent"]:
                        mode_covariance = self._covariance_segments(
                            local_prediction,
                            covariances[mode_index],
                            cov_z,
                        )
                        if len(mode_covariance):
                            cov_segs.extend(mode_covariance)
                            cov_color_parts.append(
                                self._colors_like(mode_covariance, mode_color)
                            )

        map_static_key, map_layers, map_pts = self._build_map_geometry(result)

        _vstack = lambda parts: np.vstack(parts) if parts else np.empty((0, 3), dtype=np.float32)
        _vstack_colors = (
            lambda parts: np.vstack(parts) if parts else np.empty((0, 4), dtype=np.float32)
        )

        return {
            "mode": self.mode,
            "world_origin": self.world_origin,
            "camera_follow_center": self._camera_follow_center(camera_follow_center),
            "point_size": float(point_size),
            "lidar_pts": _preprocess_lidar(result.get("point_cloud"), self.world_origin, lidar_range),
            "image_info": image_info,
            "ego_pts": ego_pts,
            "ego_box_pts": ego_box_pts,
            "current_pts": (
                np.asarray(current_pts, dtype=np.float32)
                if current_pts else np.empty((0, 3), dtype=np.float32)
            ),
            "current_colors": (
                np.asarray(current_colors, dtype=np.float32)
                if current_colors else np.empty((0, 4), dtype=np.float32)
            ),
            "map_static_key": map_static_key,
            "map_layer_pts": map_layers,
            "map_pts": map_pts,
            "past_pts": _vstack(past_parts),
            "past_colors": _vstack_colors(past_color_parts),
            "gt_pts": _vstack(gt_parts),
            "gt_colors": _vstack_colors(gt_color_parts),
            "pred_pts": _vstack(pred_parts),
            "pred_colors": _vstack_colors(pred_color_parts),
            "cov_pts": _segment_points(cov_segs),
            "cov_colors": _vstack_colors(cov_color_parts),
            "box_pts": _vstack(box_parts),
            "box_colors": _vstack_colors(box_color_parts),
            "hover_targets": hover_targets,
        }

    def _mode_from_result(self, result):
        stats = result.get("stats") or {}
        return (stats.get("viz_mode") or self._mode_getter() or "").lower()

    @staticmethod
    def _camera_follow_center(point):
        if point is None:
            return np.zeros(3, dtype=np.float32)
        point = np.asarray(point, dtype=np.float32).reshape(-1)
        if point.size < 2:
            return np.zeros(3, dtype=np.float32)
        return np.asarray([point[0], point[1], 0.0], dtype=np.float32)

    @staticmethod
    def _colors_like(points, color):
        points = np.asarray(points)
        if points.ndim == 0 or points.shape[0] == 0:
            return np.empty((0, 4), dtype=np.float32)
        color = np.asarray(color, dtype=np.float32).reshape(1, 4)
        return np.repeat(color, points.shape[0], axis=0)

    def _build_map_geometry(self, result):
        cache_key = self._map_geometry_cache_key(result)
        if cache_key == self._map_cache_key and self._map_cache_value is not None:
            return cache_key, self._map_cache_value[0], self._map_cache_value[1]

        map_layers = self._build_map_layers(result)
        map_parts = []
        if not any(points.shape[0] > 0 for points in map_layers.values()):
            for poly in result.get("map_polylines") or []:
                seg = _segments_from_polyline(self._local_polyline(poly), self._map_z())
                if len(seg):
                    map_parts.append(seg)
        map_pts = np.vstack(map_parts) if map_parts else np.empty((0, 3), dtype=np.float32)

        self._map_cache_key = cache_key
        self._map_cache_value = (map_layers, map_pts)
        return cache_key, map_layers, map_pts

    def _map_geometry_cache_key(self, result):
        raw_layers = result.get("map_layers") or {}
        polylines = result.get("map_polylines") or []
        if not raw_layers and not polylines:
            return None

        stats = result.get("stats") or {}
        source = ((result.get("map_data") or {}).get("source") or {})
        scene_id = (
            stats.get("scenario_id")
            or stats.get("sample_id")
            or source.get("scenario_id")
            or source.get("log_id")
            or source.get("city_name")
        )
        origin = tuple(np.round(np.asarray(self.world_origin[:3], dtype=float), 3).tolist())
        return (self.mode, scene_id, origin, self._map_region_key(result), float(self._map_z()))

    def _map_region_key(self, result):
        map_data = result.get("map_data") or {}
        center = _xy3(map_data.get("center"))
        radius = map_data.get("radius")
        if center is None:
            return None
        try:
            radius = float(radius)
        except (TypeError, ValueError):
            radius = 0.0
        step = max(radius * 0.5, 25.0)
        if not np.isfinite(step) or step <= 0.0:
            step = 25.0
        tile = np.floor(center[:2] / step).astype(np.int64)
        return (round(float(step), 3), int(tile[0]), int(tile[1]))

    def _build_map_layers(self, result):
        raw_layers = result.get("map_layers") or {}
        layers = {}
        for key in MAP_LAYER_STYLES:
            parts = []
            for polyline in raw_layers.get(key) or []:
                seg = _segments_from_polyline(self._local_polyline(polyline), self._map_z())
                if len(seg):
                    parts.append(seg)
            layers[key] = np.vstack(parts) if parts else np.empty((0, 3), dtype=np.float32)
        return layers

    def _is_lidar_mode(self):
        return is_lidar_mode(self.mode)

    def _is_image_mode(self):
        return is_image_mode(self.mode)

    def _uses_boxes(self):
        return self._is_lidar_mode() or self._is_image_mode()

    def _map_z(self):
        return LIDAR_MAP_Z if self._is_lidar_mode() else MAP_Z

    def _past_z(self):
        if self._is_planar_trajectory_mode():
            return PLANAR_TRAJECTORY_Z
        return LIDAR_PAST_Z if self._is_lidar_mode() else PAST_Z

    def _gt_z(self):
        if self._is_planar_trajectory_mode():
            return PLANAR_TRAJECTORY_Z
        return LIDAR_GT_Z if self._is_lidar_mode() else GT_Z

    def _pred_z(self):
        if self._is_planar_trajectory_mode():
            return PLANAR_TRAJECTORY_Z
        return LIDAR_PRED_Z if self._is_lidar_mode() else PRED_Z

    def _cov_z(self):
        if self._is_planar_trajectory_mode():
            return PLANAR_TRAJECTORY_Z
        return LIDAR_COV_Z if self._is_lidar_mode() else COV_Z

    def _marker_z(self):
        if self._is_planar_trajectory_mode():
            return PLANAR_TRAJECTORY_Z
        return LIDAR_MARKER_Z if self._is_lidar_mode() else CURRENT_Z

    def _is_planar_trajectory_mode(self):
        return self.mode == "trajectory"

    def _ego_z(self):
        return LIDAR_EGO_Z if self._is_lidar_mode() else EGO_Z

    def _box_z(self):
        return 0.0 if self._is_lidar_mode() else BOX_Z

    def _item_lidar_z(self, item, offset):
        if not self._is_lidar_mode():
            return offset

        current_state = item.get("current_state") or {}
        state = current_state.get("state") or {}
        center_z, height = self._item_bbox_center_z_height(item, current_state)
        if center_z is None:
            center_z = current_state.get("z", state.get("z"))
            height = self._state_height(current_state, state)

        try:
            base_z = float(center_z)
        except (TypeError, ValueError):
            return offset

        if height is not None and np.isfinite(height):
            base_z -= max(float(height), 0.0) * 0.5

        return base_z - float(self.world_origin[2]) + float(offset)

    def _item_bbox_center_z_height(self, item, current_state):
        bbox = item.get("bbox")
        if bbox is None:
            bbox = current_state.get("bbox")
        return self._bbox_center_z_height(bbox)

    def _bbox_center_z_height(self, bbox):
        if bbox is None:
            return None, None
        if isinstance(bbox, dict):
            corners = bbox.get("corners")
            if corners is not None:
                return self._corners_center_z_height(corners)

            center = bbox.get("center")
            if center is None:
                center = bbox.get("position")
            z = bbox.get("z")
            if z is None:
                z = self._point_z(center)
            size = bbox.get("size")
            if size is None:
                size = bbox.get("extent")
            return self._finite_float(z), self._size_height(size)

        try:
            values = np.asarray(bbox, dtype=float)
        except Exception:
            return None, None
        if values.ndim == 2 and values.shape[0] >= 8 and values.shape[1] >= 3:
            return self._corners_center_z_height(values)
        values = values.reshape(-1)
        if values.size >= 6:
            return self._finite_float(values[2]), self._size_height(values[3:6])
        return None, None

    def _state_height(self, current_state, state):
        for candidate in (
            current_state.get("size"),
            current_state.get("extent"),
            state.get("size"),
            state.get("extent"),
        ):
            height = self._size_height(candidate)
            if height is not None:
                return height
        return None

    @staticmethod
    def _size_height(size):
        if size is None:
            return None
        try:
            size = np.asarray(size, dtype=float).reshape(-1)
        except Exception:
            return None
        if size.size < 3 or not np.isfinite(size[2]):
            return None
        return max(float(size[2]), 0.0)

    @staticmethod
    def _corners_center_z_height(corners):
        try:
            corners = np.asarray(corners, dtype=float)
        except Exception:
            return None, None
        if corners.ndim != 2 or corners.shape[1] < 3:
            return None, None
        z_values = corners[:, 2]
        z_values = z_values[np.isfinite(z_values)]
        if z_values.size == 0:
            return None, None
        z_min = float(np.min(z_values))
        z_max = float(np.max(z_values))
        return (z_min + z_max) * 0.5, max(z_max - z_min, 0.0)

    @staticmethod
    def _point_z(point, default=None):
        if point is None:
            return default
        try:
            point = np.asarray(point, dtype=float).reshape(-1)
        except Exception:
            return default
        if point.size < 3:
            return default
        z = FrameDataBuilder._finite_float(point[2])
        return default if z is None else z

    @staticmethod
    def _finite_float(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(value):
            return None
        return value

    def _choose_origin(self, result):
        """Choose the fixed rendering origin or the ego-relative origin.

        Args:
            result: Visualization payload for the current scene frame.

        Returns:
            Three-dimensional world origin used to localize rendered geometry.
        """
        if self._is_image_mode() and self._image_size_for_local() is not None:
            return np.zeros(3, dtype=np.float32)
        ego = result.get("ego_state") or {}
        bbox = ego.get("bbox")
        ego_z = bbox[2] if bbox is not None else 0.0
        point = _xy3(ego.get("center"), z=ego_z)
        if point is not None:
            if self._is_lidar_mode():
                self.last_ego_origin = point
                return point
            if self.last_ego_origin is None:
                self.last_ego_origin = point
            return self.last_ego_origin
        if self.static_scene_origin is None:
            self.static_scene_origin = self._static_center(result)
        return self.static_scene_origin

    def _static_center(self, result):
        """Find a stable centre for a scene that has no ego state.

        Args:
            result: Visualization payload for the first rendered scene frame.

        Returns:
            Map-bounds centre when map geometry exists, otherwise the bounds
            centre of visible trajectories, lidar, or the world origin.
        """
        map_points = []
        for polylines in (result.get("map_layers") or {}).values():
            for polyline in polylines or []:
                self._collect_xy(map_points, polyline)
        center = self._bounds_center(map_points)
        if center is not None:
            return center

        trajectory_points = []
        for item in result.get("items") or []:
            self._collect_xy(trajectory_points, [item.get("current")])
            for key in ("past", "ground_truth"):
                self._collect_xy(trajectory_points, item.get(key))
            predictions = item.get("predictions")
            if predictions is not None:
                predictions = np.asarray(predictions)
                if predictions.ndim == 2:
                    predictions = predictions[None, ...]
                for prediction in predictions:
                    self._collect_xy(trajectory_points, prediction)
        center = self._bounds_center(trajectory_points)
        if center is not None:
            return center

        cloud_points = []
        self._collect_xy(cloud_points, result.get("point_cloud"))
        center = self._bounds_center(cloud_points)
        if center is not None:
            return center
        return np.zeros(3, dtype=np.float32)

    @staticmethod
    def _collect_xy(destination, points):
        """Append finite two-dimensional points to a centre calculation.

        Args:
            destination: Mutable list receiving valid ``[x, y]`` arrays.
            points: Array-like point or polyline data.

        Returns:
            None.
        """
        if points is None:
            return
        try:
            points = np.asarray(points, dtype=float)
        except (TypeError, ValueError):
            return
        if points.ndim == 1:
            points = points.reshape(1, -1)
        if points.ndim != 2 or points.shape[1] < 2:
            return
        points = points[:, :2]
        points = points[np.isfinite(points).all(axis=1)]
        if points.shape[0] > 0:
            destination.append(points)

    @staticmethod
    def _bounds_center(point_parts):
        """Compute the centre of the axis-aligned bounds of point arrays.

        Args:
            point_parts: List of finite ``[P, 2]`` arrays.

        Returns:
            ``[x, y, 0]`` centre or ``None`` when no points are available.
        """
        if not point_parts:
            return None
        points = np.vstack(point_parts)
        center_xy = 0.5 * (np.min(points, axis=0) + np.max(points, axis=0))
        return np.asarray([center_xy[0], center_xy[1], 0.0], dtype=np.float32)

    def _local_point(self, point, z=0.0):
        point = _xy3(point, z=z)
        if point is None:
            return None
        if self._is_image_mode() and self._image_size_for_local() is not None:
            w, h = self._image_size_for_local()
            return np.asarray([point[0] - w / 2.0, h / 2.0 - point[1], float(z)], dtype=np.float32)
        out = point.copy()
        out -= self.world_origin
        out[2] = float(z)
        return out

    def _local_polyline(self, points):
        if points is None:
            return np.empty((0, 2), dtype=float)
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
            return np.empty((0, 2), dtype=float)
        points = points[:, :2]
        points = points[np.isfinite(points).all(axis=1)]
        if self._is_image_mode() and self._image_size_for_local() is not None:
            w, h = self._image_size_for_local()
            out = points.copy()
            out[:, 0] = out[:, 0] - w / 2.0
            out[:, 1] = h / 2.0 - out[:, 1]
            return out
        return points - self.world_origin[:2]

    def _image_size_for_local(self):
        return self.active_image_size or self._image_size_getter()

    def _with_current(self, current, points):
        points = np.asarray(points, dtype=float)
        if current is None:
            return points
        current_xy = np.asarray(current[:2], dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            return current_xy.reshape(1, 2)
        if np.linalg.norm(points[0] - current_xy) < 1e-6:
            return points
        return np.vstack([current_xy.reshape(1, 2), points])

    def _append_current(self, points, current):
        points = np.asarray(points, dtype=float)
        if current is None:
            return points
        current_xy = np.asarray(current[:2], dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            return current_xy.reshape(1, 2)
        if np.linalg.norm(points[-1] - current_xy) < 1e-6:
            return points
        return np.vstack([points, current_xy.reshape(1, 2)])

    def _covariance_segments(self, pred, covariances, z):
        pred = np.asarray(pred, dtype=float)
        covariances = np.asarray(covariances, dtype=float)
        if pred.ndim != 2 or covariances.ndim < 3:
            return []
        segments = []
        last_idx = min(len(pred), len(covariances)) - 1
        for idx in range(last_idx + 1):
            segments.extend(_ellipse_segments(pred[idx, :2], covariances[idx], z))
        return segments

    def _ego_box_segments(self, ego_state, center):
        if not ego_state:
            return []
        bbox = ego_state.get("bbox")
        heading = ego_state.get("heading")
        return self._segments_from_bbox(bbox, heading=heading)

    def _box_segments(self, item, current):
        current_state = item.get("current_state") or {}
        bbox = item.get("bbox")
        if bbox is None:
            bbox = current_state.get("bbox")

        state = current_state.get("state") or {}
        heading = current_state.get("heading", state.get("heading", state.get("yaw")))

        segments = self._segments_from_bbox(bbox, heading=heading)
        if len(segments) > 0:
            return segments

        size = None
        for candidate in (
            current_state.get("size"),
            current_state.get("extent"),
            state.get("size"),
            state.get("extent"),
        ):
            if candidate is not None:
                size = candidate
                break
        z = current_state.get("z", state.get("z", 0.0))
        return self._segments_from_center_size(current, size, heading, z)

    def _segments_from_bbox(self, bbox, heading=None):
        if bbox is None:
            return []
        if self._is_image_mode():
            return self._segments_from_image_bbox(bbox)
        if isinstance(bbox, dict):
            corners = bbox.get("corners")
            if corners is not None:
                return self._segments_from_corners(corners)
            center = bbox.get("center")
            if center is None:
                center = bbox.get("position")
            size = bbox.get("size")
            if size is None:
                size = bbox.get("extent")
            heading = bbox.get("heading", bbox.get("yaw", heading))
            z = bbox.get("z")
            if z is None:
                z = self._point_z(center, default=0.0)
            return self._segments_from_center_size(
                self._local_point(center, z=0.0),
                size,
                heading,
                z,
            )

        try:
            values = np.asarray(bbox, dtype=float)
        except Exception:
            return []
        if values.ndim == 2 and values.shape[0] >= 4 and values.shape[1] >= 2:
            return self._segments_from_corners(values)

        values = values.reshape(-1)
        if values.size == 4:
            x1, y1, x2, y2 = values.tolist()
            corners = np.asarray(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]],
                dtype=float,
            )
            return _segments_from_polyline(self._local_polyline(corners), self._box_z())
        if values.size >= 6:
            size = values[3:6]
            center = values[:3].copy()
            center[:2] -= self.world_origin[:2]
            center[2] = center[2] - self.world_origin[2]
            yaw = values[6] if values.size >= 7 else heading
            return _box_edge_segments(center, size, self._safe_yaw(yaw), 0.0)
        return []

    def _segments_from_image_bbox(self, bbox):
        if bbox is None:
            return []
        if isinstance(bbox, dict):
            corners = bbox.get("corners")
            if corners is not None:
                return self._segments_from_image_corners(corners)

            for key in ("bbox", "xywh"):
                if bbox.get(key) is not None:
                    return self._segments_from_image_bbox(bbox.get(key))
            if bbox.get("xyxy") is not None:
                return self._segments_from_image_xyxy(bbox.get("xyxy"))

            center = bbox.get("center")
            if center is None:
                center = bbox.get("position")
            size = bbox.get("size")
            if size is None:
                size = bbox.get("extent")
            if size is None:
                size = bbox.get("wh")
            return self._segments_from_image_center_size(center, size)

        try:
            values = np.asarray(bbox, dtype=float)
        except Exception:
            return []
        if values.ndim == 2 and values.shape[0] >= 4 and values.shape[1] >= 2:
            return self._segments_from_image_corners(values)

        values = values.reshape(-1)
        if values.size == 4:
            return self._segments_from_image_center_size(values[:2], values[2:4])
        return []

    def _segments_from_image_xyxy(self, bbox):
        try:
            values = np.asarray(bbox, dtype=float).reshape(-1)
        except Exception:
            return []
        if values.size < 4 or not np.isfinite(values[:4]).all():
            return []
        x1, y1, x2, y2 = values[:4]
        corners = np.asarray(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]],
            dtype=float,
        )
        return _segments_from_polyline(self._local_polyline(corners), self._box_z())

    def _segments_from_image_center_size(self, center, size):
        if center is None or size is None:
            return []
        try:
            center = np.asarray(center, dtype=float).reshape(-1)
            size = np.asarray(size, dtype=float).reshape(-1)
        except Exception:
            return []
        if center.size < 2 or size.size < 2:
            return []
        if not np.isfinite(center[:2]).all() or not np.isfinite(size[:2]).all():
            return []

        cx, cy = center[:2]
        width, height = np.maximum(size[:2], 0.0)
        if width <= 0.0 or height <= 0.0:
            return []
        dx = width * 0.5
        dy = height * 0.5
        corners = np.asarray(
            [
                [cx - dx, cy - dy],
                [cx + dx, cy - dy],
                [cx + dx, cy + dy],
                [cx - dx, cy + dy],
                [cx - dx, cy - dy],
            ],
            dtype=float,
        )
        return _segments_from_polyline(self._local_polyline(corners), self._box_z())

    def _segments_from_image_corners(self, corners):
        try:
            corners = np.asarray(corners, dtype=float)
        except Exception:
            return []
        if corners.ndim != 2 or corners.shape[0] < 4 or corners.shape[1] < 2:
            return []
        points = self._local_polyline(corners[:, :2])
        if points.shape[0] < 4:
            return []
        if np.linalg.norm(points[0] - points[-1]) > 1e-6:
            points = np.vstack([points, points[0]])
        return _segments_from_polyline(points, self._box_z())

    @staticmethod
    def _safe_yaw(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _segments_from_corners(self, corners):
        try:
            corners = np.asarray(corners, dtype=float)
        except Exception:
            return []
        if corners.ndim != 2 or corners.shape[0] < 4 or corners.shape[1] < 2:
            return []
        if corners.shape[1] >= 3 and corners.shape[0] >= 8:
            local = corners[:, :3].copy()
            local -= self.world_origin[:3]
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            return [[local[a].tolist(), local[b].tolist()] for a, b in edges]
        points = self._local_polyline(corners[:, :2])
        if np.linalg.norm(points[0] - points[-1]) > 1e-6:
            points = np.vstack([points, points[0]])
        return _segments_from_polyline(points, self._box_z())

    def _segments_from_center_size(self, current, size, heading, z):
        if current is None or size is None:
            return []
        try:
            size = np.asarray(size, dtype=float).reshape(-1)
        except Exception:
            return []
        if size.size < 2 or not np.isfinite(size[:2]).all():
            return []
        if size.size == 2:
            size = np.asarray([size[0], size[1], 1.5], dtype=float)
        else:
            size = np.asarray([size[0], size[1], max(float(size[2]), 0.05)], dtype=float)
        try:
            yaw = float(heading)
        except (TypeError, ValueError):
            yaw = 0.0
        center = np.asarray(current, dtype=float).reshape(-1)
        if center.size < 2 or not np.isfinite(center[:2]).all():
            return []
        if center.size < 3:
            center = np.asarray([center[0], center[1], 0.0], dtype=float)
        else:
            center = center[:3].copy()
        try:
            z_value = float(z)
        except (TypeError, ValueError):
            z_value = 0.0
        center[2] = z_value - float(self.world_origin[2])
        return _box_edge_segments(center, size, yaw, 0.0)

    def _fmt_xy_label(self, value, agent_class=None):
        value = np.asarray(value, dtype=float)
        label = ""
        if agent_class is not None:
            label += f"class = {_short(agent_class, 28)}\n"
        if value.shape[0] >= 2 and np.isfinite(value[:2]).all():
            return f"{label}x = {value[0]:.2f}\ny = {value[1]:.2f}"
        return f"{label}x = n/a\ny = n/a"
