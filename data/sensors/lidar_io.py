#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np


LIDAR_EXTENSIONS = {".bin", ".pcd", ".npy", ".npz", ".ply"}


def read_lidar_file(path):
    """
    Load one supported LiDAR file as finite XYZ points.

    Args:
        path (str or Path): LiDAR file path.

    Returns:
        np.ndarray: Float32 point array with shape [N, 3].

    Raises:
        FileNotFoundError: If the path does not identify a file.
        ValueError: If the format or file contents are unsupported.
    """
    path = _require_lidar_path(path)
    suffix = path.suffix.lower()
    if suffix not in LIDAR_EXTENSIONS:
        valid = ", ".join(sorted(LIDAR_EXTENSIONS))
        raise ValueError(
            f"Unsupported lidar format {suffix!r} for {path}. Supported: {valid}."
        )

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


def _require_lidar_path(path):
    """
    Resolve a LiDAR path and require it to identify an existing file.

    Args:
        path (str or Path): LiDAR file path.

    Returns:
        Path: Expanded existing LiDAR path.

    Raises:
        FileNotFoundError: If the path does not identify a file.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"lidar sensor file does not exist: {path}")
    return path


def _read_lidar_bin(path):
    """
    Read a raw float32 LiDAR binary file.

    Args:
        path (Path): Existing binary file path.

    Returns:
        np.ndarray: Point records using the detected column count.
    """
    values = np.fromfile(path, dtype=np.float32)
    for dimensions in (5, 4, 3):
        if values.size and values.size % dimensions == 0:
            return values.reshape(-1, dimensions)
    usable = (values.size // 3) * 3
    return values[:usable].reshape(-1, 3)


def _read_lidar_npz(path):
    """
    Read points from a NumPy archive using common array keys.

    Args:
        path (Path): Existing NPZ file path.

    Returns:
        np.ndarray: Stored point array, or an empty XYZ array.
    """
    with np.load(path, allow_pickle=False) as data:
        for key in ("points", "xyz", "lidar", "data", "arr_0"):
            if key in data:
                return np.asarray(data[key]).copy()
        keys = list(data.keys())
        if not keys:
            return np.empty((0, 3), dtype=np.float32)
        return np.asarray(data[keys[0]]).copy()


def _read_lidar_pcd(path):
    """
    Read XYZ points from an ASCII or binary PCD file.

    Args:
        path (Path): Existing PCD file path.

    Returns:
        np.ndarray: XYZ point array.

    Raises:
        ValueError: If the PCD header or data encoding is unsupported.
    """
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
    """
    Parse the PCD header fields needed by the point reader.

    Args:
        lines (Sequence[str]): PCD header lines through the DATA declaration.

    Returns:
        dict: Normalized PCD header values.
    """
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
    """
    Find a named point-field index.

    Args:
        fields (Sequence[str]): Ordered field names.
        name (str): Field name to locate.

    Returns:
        int or None: Field index, or None when absent.
    """
    try:
        return fields.index(name)
    except ValueError:
        return None


def _read_ascii_pcd(file_obj, xyz_indices):
    """
    Read XYZ columns from an open ASCII PCD stream.

    Args:
        file_obj: Binary file object positioned at point data.
        xyz_indices (Sequence[int]): Column indices for x, y, and z.

    Returns:
        np.ndarray: XYZ point array.
    """
    points = np.loadtxt(file_obj, dtype=np.float32, usecols=xyz_indices)
    if points.ndim == 1:
        points = points[None, :]
    return points


def _read_binary_pcd(file_obj, info, xyz_indices):
    """
    Read XYZ columns from an open binary PCD stream.

    Args:
        file_obj: Binary file object positioned at point data.
        info (dict): Parsed PCD header.
        xyz_indices (Sequence[int]): Field indices for x, y, and z.

    Returns:
        np.ndarray: XYZ point array.
    """
    fields = info.get("fields") or []
    sizes = info.get("size") or [4 for _ in fields]
    types = info.get("type") or ["F" for _ in fields]
    counts = info.get("count") or [1 for _ in fields]
    points_count = int(
        info.get("points") or (info.get("width", 0) * info.get("height", 1))
    )
    if points_count <= 0 or not fields:
        return np.empty((0, 3), dtype=np.float32)

    dtype = _pcd_dtype(fields, sizes, types, counts)
    raw = file_obj.read(points_count * dtype.itemsize)
    available = min(points_count, len(raw) // dtype.itemsize)
    structured = np.frombuffer(raw, dtype=dtype, count=available)
    columns = []
    for index in xyz_indices:
        values = structured[fields[index]]
        if values.ndim > 1:
            values = values[:, 0]
        columns.append(values.astype(np.float32, copy=False))
    return np.stack(columns, axis=1)


def _pcd_dtype(fields, sizes, types, counts):
    """
    Construct a NumPy structured dtype for binary PCD records.

    Args:
        fields (Sequence[str]): PCD field names.
        sizes (Sequence[int]): Field element sizes in bytes.
        types (Sequence[str]): PCD scalar type codes.
        counts (Sequence[int]): Element count for each field.

    Returns:
        np.dtype: Structured point-record dtype.
    """
    dtype_fields = []
    for field, size, kind, count in zip(fields, sizes, types, counts):
        shape = () if int(count) == 1 else (int(count),)
        dtype_fields.append((field, _pcd_numpy_type(size, kind), shape))
    return np.dtype(dtype_fields)


def _pcd_numpy_type(size, kind):
    """
    Map a PCD scalar declaration to a NumPy dtype string.

    Args:
        size (int): Scalar size in bytes.
        kind (str): PCD kind: F, I, or U.

    Returns:
        str: Little-endian NumPy dtype string.

    Raises:
        ValueError: If the PCD kind is unsupported.
    """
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
    """
    Read XYZ points from an ASCII PLY file.

    Args:
        path (Path): Existing PLY file path.

    Returns:
        np.ndarray: XYZ point array.

    Raises:
        ValueError: If the PLY encoding or header is unsupported.
    """
    with open(path, "rb") as file_obj:
        header = _read_ply_header(file_obj, path)
        if header["format"] != "ascii":
            raise ValueError(
                f"Unsupported PLY format {header['format']!r} for {path}; "
                "only ascii is supported."
            )
        data = np.loadtxt(file_obj, dtype=np.float32, max_rows=header["vertices"])
    if data.ndim == 1:
        data = data[None, :]
    return data[:, header["xyz_indices"]]


def _read_ply_header(file_obj, path):
    """
    Parse the vertex declaration from an open PLY stream.

    Args:
        file_obj: Binary file object positioned at the beginning of a PLY file.
        path (Path): Source path used in error messages.

    Returns:
        dict: PLY format, vertex count, and XYZ column indices.

    Raises:
        ValueError: If the required header declarations are missing.
    """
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
    if ply_format is None or vertices is None or any(
        index is None for index in xyz_indices
    ):
        raise ValueError(
            f"PLY file does not declare ascii vertices with x/y/z: {path}"
        )
    return {
        "format": ply_format,
        "vertices": vertices,
        "xyz_indices": xyz_indices,
    }


def _as_xyz(points, source):
    """
    Normalize loaded point records to finite float32 XYZ coordinates.

    Args:
        points: Array-like point records with at least three columns.
        source (str or Path): Source identifier used in error messages.

    Returns:
        np.ndarray: Finite float32 point array with shape [N, 3].

    Raises:
        ValueError: If the loaded records cannot represent XYZ points.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    if points.ndim == 1:
        usable = (points.size // 3) * 3
        points = points[:usable].reshape(-1, 3)
    elif points.ndim > 2:
        points = points.reshape(-1, points.shape[-1])
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(
            f"Loaded lidar data from {source} does not have at least x/y/z columns."
        )
    points = points[:, :3]
    return points[np.isfinite(points).all(axis=1)]
