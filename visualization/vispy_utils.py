#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass

import numpy as np

from core.data.sensors.image_io import read_image_file


PAST_COLOR = (1.0, 0.22, 0.18, 0.72)
GT_COLOR = (1.0, 0.22, 0.18, 1.0)
PRED_COLOR = (1.0, 0.86, 0.42, 1.0)
CURRENT_COLOR = (0.95, 0.62, 0.36, 1.0)
EGO_COLOR = (0.50, 0.86, 0.56, 1.0)
EGO_BOX_COLOR = (0.50, 0.86, 0.56, 0.96)
LIDAR_COLOR = (0.86, 0.88, 0.90, 0.88)
MAP_COLOR = (0.78, 0.84, 0.90, 0.92)
COV_COLOR = (1.0, 0.80, 0.28, 0.82)
BOX_COLOR = (0.95, 0.62, 0.36, 0.96)
VRU_COLOR = (0.35, 0.74, 1.0, 0.96)
TWO_WHEELER_COLOR = (0.92, 0.78, 0.38, 0.96)
PANEL_COLOR = (0.16, 0.16, 0.16, 0.94)
BUTTON_COLOR = (0.38, 0.38, 0.38, 0.95)
BUTTON_HOVER_COLOR = (0.50, 0.50, 0.50, 0.98)
BUTTON_PRESSED_COLOR = (0.58, 0.58, 0.58, 1.0)
BUTTON_DISABLED_COLOR = (0.24, 0.24, 0.24, 0.72)
TEXT_COLOR = "white"

PLAYBACK_INTERVAL_SECONDS = 0.50
POINT_SIZE = 3.0
LIDAR_RANGE = 100.0
DEFAULT_CAMERA_DISTANCE = 115.0
DEFAULT_CAMERA_ELEVATION = 62.0
TRACK_WIDTH = 2.4
MARKER_SIZE = 10.0

PLANAR_TRAJECTORY_Z = 0.0
MAP_Z = -0.08
PAST_Z = 0.03
GT_Z = 0.06
PRED_Z = 0.12
COV_Z = 0.18
BOX_Z = 0.16
CURRENT_Z = 0.22
EGO_Z = 0.28
LIDAR_MAP_Z = -0.015
LIDAR_PAST_Z = 0.010
LIDAR_GT_Z = 0.018
LIDAR_PRED_Z = 0.026
LIDAR_COV_Z = 0.035
LIDAR_MARKER_Z = 0.040
LIDAR_EGO_Z = 0.045

HOVER_RADIUS_PX = 14.0
MAX_LEFT_LINES = 10
MAX_RIGHT_LINES = 30
MAX_CONTROLS = 48
MAX_HOVER_LINES = 4
DROPDOWN_VISIBLE_ITEMS = 8

LIDAR_MODES = {"lidar", "lidar_hd_map"}
MAP_LAYER_STYLES = {
    "driveable_areas": {"color": (0.42, 0.45, 0.46, 0.40), "width": 1.0},
    "road_edges": {"color": (0.56, 0.64, 0.70, 0.92), "width": 1.7},
    "road_lines": {"color": (0.92, 0.92, 0.84, 0.92), "width": 1.2},
    "lanes": {"color": MAP_COLOR, "width": 1.35},
    "lane_boundaries": {"color": (0.66, 0.72, 0.76, 0.70), "width": 1.0},
    "crosswalks": {"color": (0.96, 0.86, 0.48, 0.95), "width": 1.4},
    "speed_bumps": {"color": (1.00, 0.58, 0.26, 0.95), "width": 1.6},
    "driveways": {"color": (0.46, 0.74, 0.64, 0.78), "width": 1.1},
    "stop_signs": {"color": (1.00, 0.30, 0.28, 0.98), "width": 2.0},
}


@dataclass
class Control:
    key: str
    label: str
    rect: tuple
    callback: object
    enabled: bool = True
    checked: bool = False
    rect_visual: object = None
    text_visual: object = None
    state_getter: object = None

    def is_set(self):
        if self.state_getter is None:
            return bool(self.checked)
        return bool(self.state_getter())


def require_vispy(backend="glfw"):
    try:
        from vispy import app, scene
        from vispy.visuals.transforms import STTransform
    except ImportError as exc:
        raise SystemExit(
            "VisPy GUI requires vispy and glfw:\n"
            "  pip install vispy glfw"
        ) from exc

    backend = backend or "glfw"
    if backend != "auto":
        try:
            app.use_app(backend)
        except Exception as exc:
            raise SystemExit(
                f"Could not initialize VisPy backend '{backend}'. "
                "Install glfw or run with a working VisPy backend."
            ) from exc

    return app, scene, STTransform


def disable_scene_picking(canvas):
    try:
        canvas.visual_at = lambda pos: None
    except Exception:
        pass

    process_mouse = getattr(canvas, "_process_mouse_event", None)
    if process_mouse is None:
        return

    for event_name in ("mouse_press", "mouse_move", "mouse_release", "mouse_wheel"):
        try:
            getattr(canvas.events, event_name).disconnect(process_mouse)
        except Exception:
            pass


def is_lidar_mode(mode):
    return str(mode or "").lower() in LIDAR_MODES


def is_image_mode(mode):
    return str(mode or "").lower() == "image"


def _event_pos(event):
    pos = getattr(event, "pos", None)
    if pos is None:
        return None
    pos = np.asarray(pos, dtype=float)
    if pos.shape[0] < 2 or not np.isfinite(pos[:2]).all():
        return None
    return pos[:2]


def agent_class_color(agent_class, alpha=None):
    name = str(agent_class or "").lower()
    if any(token in name for token in ("motorcycle", "motorcycl", "motorbike", "moped", "scooter")):
        color = TWO_WHEELER_COLOR
    elif any(
        token in name
        for token in (
            "pedestrian",
            "human",
            "person",
            "bicycle",
            "cyclist",
            "other_vru",
        )
    ):
        color = VRU_COLOR
    else:
        color = BOX_COLOR
    if alpha is None:
        return color
    return (float(color[0]), float(color[1]), float(color[2]), float(alpha))


def _event_button(event):
    button = getattr(event, "button", None)
    try:
        return int(button)
    except (TypeError, ValueError):
        return None


def _xy3(point, z=0.0):
    if point is None:
        return None
    point = np.asarray(point, dtype=float)
    if point.shape[0] < 2 or not np.isfinite(point[:2]).all():
        return None
    if point.shape[0] >= 3:
        return np.asarray([point[0], point[1], point[2]], dtype=np.float32)
    return np.asarray([point[0], point[1], float(z)], dtype=np.float32)


def _last_xy(points):
    if points is None:
        return None
    try:
        points = np.asarray(points, dtype=float)
    except Exception:
        return None
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        return None
    points = points[:, :2]
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] == 0:
        return None
    return points[-1]


def _point3(point, z):
    point = np.asarray(point, dtype=float)
    if point.shape[0] < 2:
        return np.empty((0,), dtype=np.float32)
    return np.asarray([point[0], point[1], float(z)], dtype=np.float32)


def _segments_from_polyline(points, z):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 2:
        return np.empty((0, 3), dtype=np.float32)
    points = points[np.isfinite(points[:, :2]).all(axis=1)]
    if points.shape[0] < 2:
        return np.empty((0, 3), dtype=np.float32)
    starts = points[:-1, :2]
    ends = points[1:, :2]
    mask = np.linalg.norm(ends - starts, axis=1) >= 1e-4
    if not mask.any():
        return np.empty((0, 3), dtype=np.float32)
    starts, ends = starts[mask], ends[mask]
    n = len(starts)
    out = np.empty((n * 2, 3), dtype=np.float32)
    out[0::2, :2] = starts
    out[1::2, :2] = ends
    out[:, 2] = float(z)
    return out


def _dashed_segments(points, z):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 2:
        return np.empty((0, 3), dtype=np.float32)
    starts = points[:-1, :2]
    ends = points[1:, :2]
    deltas = ends - starts
    dists = np.linalg.norm(deltas, axis=1)
    mask = dists >= 1e-4
    if not mask.any():
        return np.empty((0, 3), dtype=np.float32)
    starts, ends = starts[mask], (starts + 0.58 * deltas)[mask]
    n = len(starts)
    out = np.empty((n * 2, 3), dtype=np.float32)
    out[0::2, :2] = starts
    out[1::2, :2] = ends
    out[:, 2] = float(z)
    return out


def _ellipse_segments(center, covariance, z, n=36):
    try:
        cov = np.asarray(covariance, dtype=float)[:2, :2]
        values, vectors = np.linalg.eigh(cov)
        values = np.clip(values, 1e-6, 100.0)
        radii = 2.0 * np.sqrt(values)
        angles = np.linspace(0, 2.0 * np.pi, int(n), endpoint=True)
        unit = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        points = np.asarray(center[:2], dtype=float) + unit @ np.diag(radii) @ vectors.T
        return _segments_from_polyline(points, z)
    except Exception:
        return []


def _box_edge_segments(center, size, yaw, z_offset=0.0):
    center = np.asarray(center, dtype=float).reshape(-1)
    size = np.asarray(size, dtype=float).reshape(-1)
    if center.size < 3 or size.size < 3:
        return []
    if not np.isfinite(center[:3]).all() or not np.isfinite(size[:3]).all():
        return []

    length, width, height = [max(float(value), 0.05) for value in size[:3]]
    dx = length * 0.5
    dy = width * 0.5
    dz = height * 0.5
    corners = np.asarray(
        [
            [-dx, -dy, -dz],
            [dx, -dy, -dz],
            [dx, dy, -dz],
            [-dx, dy, -dz],
            [-dx, -dy, dz],
            [dx, -dy, dz],
            [dx, dy, dz],
            [-dx, dy, dz],
        ],
        dtype=float,
    )
    yaw = float(yaw or 0.0)
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    rot = np.asarray(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw, cos_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    corners = corners @ rot.T + center[:3]
    corners[:, 2] += float(z_offset)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [[corners[start].tolist(), corners[end].tolist()] for start, end in edges]


def _preprocess_lidar(point_cloud, world_origin, lidar_range):
    if point_cloud is None:
        return np.empty((0, 3), dtype=np.float32)
    pts = np.asarray(point_cloud, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float32)
    pts = pts[:, :3]
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = pts - world_origin[None, :3]
    if pts.shape[0] > 0:
        dists = np.linalg.norm(pts[:, :2], axis=1)
        pts = pts[dists <= float(lidar_range)]
    return pts


def _preload_image(image):
    """
    Prepare a path-backed or materialized image for rendering.

    Args:
        image (str, Path, np.ndarray, or None): Image source.

    Returns:
        dict or None: Image array and its height/width, or None when the source
            cannot be loaded as an image.
    """
    if image is None:
        return None
    try:
        data = image if isinstance(image, np.ndarray) else read_image_file(image)
        data = np.asarray(data)
        if data.ndim < 2 or data.size == 0:
            return None
        h, w = data.shape[:2]
        return {"data": data, "h": h, "w": w}
    except Exception:
        return None


def _segment_points(segments):
    if segments is None:
        return np.empty((0, 3), dtype=np.float32)
    if isinstance(segments, np.ndarray):
        return segments.reshape(-1, 3).astype(np.float32) if segments.size else np.empty((0, 3), dtype=np.float32)
    if not segments:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(segments, dtype=np.float32).reshape(-1, 3)


def _fmt(value):
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except Exception:
        return "n/a"


def _fmt_int(value):
    if value is None:
        return "n/a"
    try:
        return str(int(value))
    except Exception:
        return "n/a"


def _short(value, max_len):
    if value is None:
        return "n/a"
    text = str(value)
    if len(text) <= int(max_len):
        return text
    keep = max(6, (int(max_len) - 3) // 2)
    return f"{text[:keep]}...{text[-keep:]}"
