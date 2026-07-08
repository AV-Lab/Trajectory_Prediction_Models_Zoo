#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np

try:
    import imageio.v3 as iio
except ImportError:
    iio = None


LIDAR_EXTENSIONS = {".bin", ".pcd", ".npy", ".npz", ".ply"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_sensors_data(sensors_data):
    sensors_data = dict(sensors_data)

    lidar_path = sensors_data.get("lidar")
    if lidar_path is not None and sensors_data.get("point_cloud") is None:
        sensors_data["point_cloud"] = read_lidar_file(lidar_path)

    image_path = sensors_data.get("image")
    if image_path is not None and sensors_data.get("image_data") is None:
        sensors_data["image_data"] = read_image_file(image_path)

    images = sensors_data.get("images") or {}
    if images and sensors_data.get("images_data") is None:
        sensors_data["images_data"] = {
            name: read_image_file(path)
            for name, path in images.items()
            if path is not None
        }

    return sensors_data


def read_lidar_file(path):
    path = _require_existing_path(path, sensor_type="lidar")
    suffix = path.suffix.lower()
    if suffix not in LIDAR_EXTENSIONS:
        valid = ", ".join(sorted(LIDAR_EXTENSIONS))
        raise ValueError(f"Unsupported lidar format {suffix!r} for {path}. Supported: {valid}.")

    if suffix == ".bin":
        points = _read_lidar_bin(path)
    elif suffix == ".pcd":
        points = _read_lidar_pcd(path)
    elif suffix == ".npy":
        points = np.load(path)
    elif suffix == ".npz":
        points = _read_lidar_npz(path)
    else:
        points = _read_lidar_ply(path)

    return _as_xyz(points, source=path)


def read_image_file(path):
    path = _require_existing_path(path, sensor_type="image")
    suffix = path.suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        valid = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise ValueError(f"Unsupported image format {suffix!r} for {path}. Supported: {valid}.")
    if iio is None:
        raise ImportError("imageio is required to load image sensor data.")
    return iio.imread(path)


def _require_existing_path(path, sensor_type):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{sensor_type} sensor file does not exist: {path}")
    return path


def _read_lidar_bin(path):
    values = np.fromfile(path, dtype=np.float32)
    for dims in (5, 4, 3):
        if values.size and values.size % dims == 0:
            return values.reshape(-1, dims)
    usable = (values.size // 3) * 3
    return values[:usable].reshape(-1, 3)


def _read_lidar_npz(path):
    data = np.load(path, allow_pickle=True)
    for key in ("points", "xyz", "lidar", "data", "arr_0"):
        if key in data:
            return data[key]
    keys = list(data.keys())
    if not keys:
        return np.empty((0, 3), dtype=np.float32)
    return data[keys[0]]


def _read_lidar_pcd(path):
    header = []
    with open(path, "rb") as file_obj:
        while True:
            line = file_obj.readline()
            if not line:
                raise ValueError(f"Invalid PCD file without DATA header: {path}")
            text = line.decode("utf-8", errors="replace").strip()
            header.append(text)
            if text.lower().startswith("data"):
                break

        info = _parse_pcd_header(header)
        fields = info.get("fields") or []
        xyz_indices = [_field_index(fields, name) for name in ("x", "y", "z")]
        if any(index is None for index in xyz_indices):
            raise ValueError(f"PCD file has no x/y/z fields: {path}")

        data_type = (info.get("data") or "").lower()
        if data_type == "ascii":
            return _read_ascii_pcd(file_obj, xyz_indices)
        if data_type == "binary":
            return _read_binary_pcd(file_obj, info, xyz_indices)
        raise ValueError(f"Unsupported PCD DATA type {data_type!r} in {path}.")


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


def _read_ascii_pcd(file_obj, xyz_indices):
    points = np.loadtxt(file_obj, dtype=np.float32, usecols=xyz_indices)
    if points.ndim == 1:
        points = points[None, :]
    return points


def _read_binary_pcd(file_obj, info, xyz_indices):
    fields = info.get("fields") or []
    sizes = info.get("size") or [4 for _ in fields]
    types = info.get("type") or ["F" for _ in fields]
    counts = info.get("count") or [1 for _ in fields]
    points_count = int(info.get("points") or (info.get("width", 0) * info.get("height", 1)))
    if points_count <= 0 or not fields:
        return np.empty((0, 3), dtype=np.float32)

    dtype = _pcd_dtype(fields, sizes, types, counts)
    raw = file_obj.read(points_count * dtype.itemsize)
    structured = np.frombuffer(raw, dtype=dtype, count=min(points_count, len(raw) // dtype.itemsize))
    columns = []
    for index in xyz_indices:
        values = structured[fields[index]]
        if values.ndim > 1:
            values = values[:, 0]
        columns.append(values.astype(np.float32, copy=False))
    return np.stack(columns, axis=1)


def _pcd_dtype(fields, sizes, types, counts):
    dtype_fields = []
    for field, size, kind, count in zip(fields, sizes, types, counts):
        shape = () if int(count) == 1 else (int(count),)
        dtype_fields.append((field, _pcd_numpy_type(size, kind), shape))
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
    raise ValueError(f"Unsupported PCD field type {kind!r}.")


def _read_lidar_ply(path):
    with open(path, "rb") as file_obj:
        header = _read_ply_header(file_obj, path)
        if header["format"] != "ascii":
            raise ValueError(f"Unsupported PLY format {header['format']!r} for {path}; only ascii is supported.")
        data = np.loadtxt(file_obj, dtype=np.float32, max_rows=header["vertices"])
    if data.ndim == 1:
        data = data[None, :]
    return data[:, header["xyz_indices"]]


def _read_ply_header(file_obj, path):
    first = file_obj.readline().decode("utf-8", errors="replace").strip().lower()
    if first != "ply":
        raise ValueError(f"Invalid PLY file: {path}")

    ply_format = None
    vertices = None
    properties = []
    in_vertex = False
    while True:
        line = file_obj.readline()
        if not line:
            raise ValueError(f"Invalid PLY file without end_header: {path}")
        text = line.decode("utf-8", errors="replace").strip()
        lower = text.lower()
        parts = lower.split()
        if lower == "end_header":
            break
        if len(parts) >= 2 and parts[0] == "format":
            ply_format = parts[1]
        elif len(parts) >= 3 and parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertices = int(parts[2])
        elif in_vertex and len(parts) >= 3 and parts[0] == "property":
            properties.append(parts[-1])

    xyz_indices = [_field_index(properties, name) for name in ("x", "y", "z")]
    if ply_format is None or vertices is None or any(index is None for index in xyz_indices):
        raise ValueError(f"PLY file does not declare ascii vertices with x/y/z: {path}")
    return {"format": ply_format, "vertices": vertices, "xyz_indices": xyz_indices}


def _as_xyz(points, source):
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    if points.ndim == 1:
        usable = (points.size // 3) * 3
        points = points[:usable].reshape(-1, 3)
    elif points.ndim > 2:
        points = points.reshape(-1, points.shape[-1])
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Loaded lidar data from {source} does not have at least x/y/z columns.")
    points = points[:, :3]
    return points[np.isfinite(points).all(axis=1)]
