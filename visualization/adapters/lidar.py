#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from pathlib import Path

import numpy as np
import yaml

from .ego import normalize_ego_state
from .image import path_exists


MAX_LIDAR_POINTS = 60000


def load_lidar_points(sensors_data):
    lidar_path = sensors_data.get("lidar")
    if not path_exists(lidar_path):
        return None

    points = read_lidar_file(lidar_path)
    if points.size == 0:
        return None

    points = _finite_xyz(points)
    if points.size == 0:
        return None

    points = _limit_points(points, max_points=MAX_LIDAR_POINTS)

    sensor_pose = lidar_pose_from_sensor_data(sensors_data)
    if sensor_pose is None:
        sensor_pose = normalize_ego_state(sensors_data.get("ego_state"))
    if sensor_pose is not None:
        points = lidar_to_world(points, sensor_pose)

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


def read_lidar_file(path):
    path = Path(path)
    if path.suffix.lower() == ".pcd":
        return read_pcd_xyz(path)
    if path.suffix.lower() == ".bin":
        return read_lidar_bin_xyz(path)
    if path.suffix.lower() == ".npz":
        return read_lidar_npz_xyz(path)
    return np.empty((0, 3), dtype=np.float32)


def read_lidar_npz_xyz(path):
    try:
        data = np.load(path, allow_pickle=True)
    except Exception:
        return np.empty((0, 3), dtype=np.float32)

    for key in ("points", "xyz", "lidar", "data", "arr_0"):
        if key in data:
            points = np.asarray(data[key])
            break
    else:
        keys = list(data.keys())
        if not keys:
            return np.empty((0, 3), dtype=np.float32)
        points = np.asarray(data[keys[0]])

    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    if points.ndim == 1:
        usable = (points.size // 3) * 3
        points = points[:usable].reshape(-1, 3)
    elif points.ndim > 2:
        points = points.reshape(-1, points.shape[-1])
    if points.ndim != 2 or points.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float32)
    return points[:, :3].astype(np.float32, copy=False)


def read_lidar_bin_xyz(path):
    values = np.fromfile(path, dtype=np.float32)
    if values.size == 0:
        return np.empty((0, 3), dtype=np.float32)

    for dims in (5, 4, 3):
        if values.size % dims == 0:
            return values.reshape(-1, dims)[:, :3].astype(np.float32, copy=False)

    usable = (values.size // 3) * 3
    return values[:usable].reshape(-1, 3).astype(np.float32, copy=False)


def read_pcd_xyz(path):
    header = []
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                return np.empty((0, 3), dtype=np.float32)

            text = line.decode("utf-8", errors="replace").strip()
            header.append(text)
            if text.lower().startswith("data"):
                break

        info = _parse_pcd_header(header)
        data_type = (info.get("data") or "").lower()
        fields = info.get("fields") or []
        xyz_indices = [_field_index(fields, name) for name in ("x", "y", "z")]
        if any(index is None for index in xyz_indices):
            return np.empty((0, 3), dtype=np.float32)

        if data_type == "ascii":
            return _read_ascii_pcd_xyz(f, xyz_indices)
        if data_type == "binary":
            return _read_binary_pcd_xyz(f, info, xyz_indices)

    return np.empty((0, 3), dtype=np.float32)


def _parse_pcd_header(lines):
    info = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not parts:
            continue

        key = parts[0].lower()
        values = parts[1:]
        if key == "fields":
            info[key] = [value.lower() for value in values]
        elif key in {"size", "count"}:
            info[key] = [int(value) for value in values]
        elif key == "type":
            info[key] = [value.upper() for value in values]
        elif key in {"width", "height", "points"} and values:
            info[key] = int(values[0])
        elif key == "data" and values:
            info[key] = values[0].lower()
    return info


def _field_index(fields, name):
    try:
        return fields.index(name)
    except ValueError:
        return None


def _read_ascii_pcd_xyz(file_obj, xyz_indices):
    try:
        points = np.loadtxt(file_obj, dtype=np.float32, usecols=xyz_indices)
    except ValueError:
        return np.empty((0, 3), dtype=np.float32)

    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 1:
        points = points[None, :]
    if points.shape[1] != 3:
        return np.empty((0, 3), dtype=np.float32)
    return points


def _read_binary_pcd_xyz(file_obj, info, xyz_indices):
    fields = info.get("fields") or []
    sizes = info.get("size") or [4 for _ in fields]
    types = info.get("type") or ["F" for _ in fields]
    counts = info.get("count") or [1 for _ in fields]
    points_count = int(info.get("points") or (info.get("width", 0) * info.get("height", 1)))
    if points_count <= 0 or not fields:
        return np.empty((0, 3), dtype=np.float32)

    dtype = _pcd_dtype(fields, sizes, types, counts)
    raw = file_obj.read(points_count * dtype.itemsize)
    if len(raw) < dtype.itemsize:
        return np.empty((0, 3), dtype=np.float32)

    structured = np.frombuffer(raw, dtype=dtype, count=min(points_count, len(raw) // dtype.itemsize))
    columns = []
    for index in xyz_indices:
        name = fields[index]
        values = structured[name]
        if values.ndim > 1:
            values = values[:, 0]
        columns.append(values.astype(np.float32, copy=False))
    return np.stack(columns, axis=1)


def _pcd_dtype(fields, sizes, types, counts):
    dtype_fields = []
    for field, size, kind, count in zip(fields, sizes, types, counts):
        base = _pcd_numpy_type(size, kind)
        shape = () if int(count) == 1 else (int(count),)
        dtype_fields.append((field, base, shape))
    return np.dtype(dtype_fields)


def _pcd_numpy_type(size, kind):
    size = int(size)
    kind = str(kind).upper()
    if kind == "F":
        return f"<f{size}"
    if kind == "I":
        return f"<i{size}"
    if kind == "U":
        return f"<u{size}"
    return f"<f{size}"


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
