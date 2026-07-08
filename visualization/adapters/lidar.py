#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import numpy as np
import yaml

from data.sensors.sensor_io import read_lidar_file

from .ego import normalize_ego_state
from .image import path_exists


MAX_LIDAR_POINTS = 60000


def load_lidar_points(sensors_data, ego_state=None):
    points = sensors_data.get("point_cloud")
    if points is None:
        lidar_path = sensors_data.get("lidar")
        if not path_exists(lidar_path):
            return None
        points = read_lidar_file(lidar_path)

    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return None

    points = _finite_xyz(points)
    if points.size == 0:
        return None

    points = _limit_points(points, max_points=MAX_LIDAR_POINTS)

    world_pose = lidar_pose_from_sensor_data(sensors_data)
    if world_pose is None:
        world_pose = normalize_ego_state(ego_state)
    if world_pose is not None:
        points = lidar_to_world(points, world_pose)

    return points


def lidar_pose_from_sensor_data(sensors_data):
    lidar_pose = sensors_data.get("lidar_pose")
    if lidar_pose is None:
        lidar_pose = _lidar_pose_from_annotation(sensors_data.get("annotation"))
    return normalize_lidar_pose(lidar_pose)


def normalize_lidar_pose(lidar_pose):
    if lidar_pose is None:
        return None

    if isinstance(lidar_pose, dict):
        out = dict(lidar_pose)
        position = out.get("position", out.get("center"))
        if position is not None:
            out["position"] = list(position)
        rotation_matrix = out.get("rotation_matrix")
        if rotation_matrix is not None:
            try:
                rotation_matrix = np.asarray(rotation_matrix, dtype=float).reshape(3, 3)
            except Exception:
                rotation_matrix = None
            if rotation_matrix is not None and np.isfinite(rotation_matrix).all():
                out["rotation_matrix"] = rotation_matrix
            else:
                out.pop("rotation_matrix", None)
        out.setdefault("z", 0.0)
        out.setdefault("yaw", 0.0)
        return out

    try:
        array = np.asarray(lidar_pose, dtype=float)
    except TypeError:
        return None
    except ValueError:
        array = None

    if array is not None:
        if array.shape == (4, 4) or array.size == 16:
            try:
                matrix = array.reshape(4, 4)
            except ValueError:
                matrix = None
            if matrix is not None and np.isfinite(matrix).all():
                translation = matrix[:3, 3]
                return {
                    "position": [float(translation[0]), float(translation[1])],
                    "z": float(translation[2]),
                    "rotation_matrix": matrix[:3, :3],
                }

    try:
        values = list(lidar_pose)
    except TypeError:
        return None
    if len(values) < 6:
        return None

    x, y, z, roll_deg, yaw_deg, pitch_deg = values[:6]
    return {
        "position": [float(x), float(y)],
        "z": float(z),
        "roll": math.radians(float(roll_deg)),
        "yaw": math.radians(float(yaw_deg)),
        "pitch": math.radians(float(pitch_deg)),
    }


def _lidar_pose_from_annotation(annotation_path):
    if not path_exists(annotation_path):
        return None
    try:
        with open(annotation_path, "r") as f:
            data = yaml.safe_load(f) or {}
    except Exception:
        return None
    return data.get("lidar_pose")


def _finite_xyz(points):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float32)
    points = points[:, :3]
    return points[np.isfinite(points).all(axis=1)]


def _limit_points(points, max_points):
    max_points = int(max_points)
    if max_points <= 0 or points.shape[0] <= max_points:
        return points

    indices = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int64)
    return points[indices]


def lidar_to_world(points, ego_state):
    center = np.asarray(
        ego_state.get("position", ego_state.get("center", [0.0, 0.0])),
        dtype=float,
    )
    z = float(ego_state.get("z", 0.0))
    translation = np.asarray(
        [
            float(center[0]) if center.size > 0 else 0.0,
            float(center[1]) if center.size > 1 else 0.0,
            z,
        ],
        dtype=float,
    )

    rotation_matrix = ego_state.get("rotation_matrix")
    if rotation_matrix is not None:
        try:
            rotation_matrix = np.asarray(rotation_matrix, dtype=float).reshape(3, 3)
        except Exception:
            rotation_matrix = None
    if rotation_matrix is not None and np.isfinite(rotation_matrix).all():
        out = points.copy()
        out[:, :3] = out[:, :3] @ rotation_matrix.T + translation
        return out

    yaw = float(ego_state.get("yaw", 0.0))

    rotation = np.array(
        [
            [np.cos(yaw), -np.sin(yaw)],
            [np.sin(yaw), np.cos(yaw)],
        ],
        dtype=float,
    )

    out = points.copy()
    out[:, :2] = (rotation @ out[:, :2].T).T + center
    out[:, 2] = out[:, 2] + z
    return out
