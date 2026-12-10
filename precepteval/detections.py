"""Read saved detections as world-frame boxes for the tracker."""

import json
import math
from pathlib import Path

import numpy as np

from core.utils.transformation import rotation_matrix_from_quaternion


_WAYMO_REFLECT_LOCAL_Y = {"opv2v": True, "deepaccident": False}
_TRACKER_LABELS = {
    "vehicle": "vehicle",
    "car": "vehicle",
    "van": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "trailer": "vehicle",
    "construction_vehicle": "vehicle",
    "pedestrian": "pedestrian",
    "person_sitting": "pedestrian",
    "cyclist": "cyclist",
    "bicycle": "cyclist",
    "motorcyclist": "motorcyclist",
    "motorcycle": "motorcyclist",
}


def load_detection_reader(detection_format, path, *, dataset=None, frame_ids=None):
    """Return a callable `read(frame_id, sensor_to_world=None)`.

    For Waymo-style exports, path is one observer's recording directory and
    frame_ids lists its native frame IDs in export order. Pass the native
    LiDAR-to-world pose for each frame, in the target world convention.

    For KITTI, path is a directory of per-frame detection text files. Pass the
    rectified-camera-to-world pose for each frame.

    For nuScenes, path is PerceptLoop's local LIDAR_TOP JSON export and frame_id
    is a sample token. Pass the keyframe's LiDAR-to-world pose.
    """
    path = Path(path)
    if detection_format == "waymo":
        return _waymo_reader(path, dataset, frame_ids)
    if detection_format == "kitti":
        return _kitti_reader(path)
    if detection_format == "nuscenes":
        return _nuscenes_reader(path)
    raise ValueError("detection_format must be waymo, kitti, or nuscenes.")


def _required_pose(pose):
    matrix = np.asarray(pose, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("A finite 4x4 sensor-to-world pose is required.")
    return matrix


def _world_box(obj_id, label, center, size, forward, score, pose):
    rotation = pose[:3, :3]
    center = rotation @ center + pose[:3, 3]
    forward = rotation @ forward
    x, y, z = map(float, center)
    dx, dy, dz = map(float, size)
    return {
        "obj_id": obj_id, "label": label, "score": float(score),
        "x": x, "y": y, "z": z, "dx": dx, "dy": dy, "dz": dz,
        "yaw": math.atan2(forward[1], forward[0]),
    }


def _waymo_reader(directory, dataset, frame_ids):
    if dataset not in _WAYMO_REFLECT_LOCAL_Y:
        raise ValueError("Waymo-style detection exports require opv2v or deepaccident.")
    if frame_ids is None:
        raise ValueError("Waymo-style detection exports require native frame IDs in export order.")
    ordinals = {int(frame_id): index for index, frame_id in enumerate(frame_ids)}

    def read(frame_id, sensor_to_world=None):
        frame_path = directory / f"{ordinals[int(frame_id)]:06d}.json"
        with frame_path.open() as file:
            entries = json.load(file)
        pose = _required_pose(sensor_to_world)
        if _WAYMO_REFLECT_LOCAL_Y[dataset]:
            pose = pose @ np.diag([1.0, -1.0, 1.0, 1.0])
        boxes = []
        for entry in entries:
            label = _TRACKER_LABELS.get(entry["obj_type"].lower())
            if label is None:
                continue
            box = entry["psr"]
            center = [box["position"][axis] for axis in "xyz"]
            size = [box["scale"][axis] for axis in "xyz"]
            yaw = box["rotation"]["z"]
            forward = [math.cos(yaw), math.sin(yaw), 0.0]
            boxes.append(_world_box(
                entry["obj_id"], label, center, size, forward, entry.get("score", 1.0), pose
            ))
        return boxes

    return read


def _kitti_reader(directory):
    def read(frame_id, sensor_to_world=None):
        frame_path = directory / f"{int(frame_id):06d}.txt"
        pose = _required_pose(sensor_to_world)
        boxes = []
        for index, line in enumerate(frame_path.read_text().splitlines()):
            fields = line.split()
            if not fields:
                continue
            label = _TRACKER_LABELS.get(fields[0].lower())
            if label is None:
                continue
            height, width, length, x, y, z, yaw = map(float, fields[8:15])
            # KITTI uses the bottom centre and rotation about camera Y.
            center = [x, y - height / 2, z]
            size = [length, width, height]
            forward = [math.cos(yaw), 0.0, -math.sin(yaw)]
            score = fields[15] if len(fields) > 15 else 1.0
            boxes.append(_world_box(index, label, center, size, forward, score, pose))
        return boxes

    return read


def _nuscenes_reader(path):
    with path.open() as file:
        archive = json.load(file)
    if not archive.get("meta", {}).get("frame", "").startswith("LIDAR_TOP"):
        raise ValueError("Use a nuScenes detection export in the local LIDAR_TOP frame.")
    results = archive["results"]

    def read(frame_id, sensor_to_world=None):
        if frame_id not in results:
            raise FileNotFoundError(f"No nuScenes detections for sample {frame_id!r} in {path}.")
        pose = _required_pose(sensor_to_world)
        boxes = []
        for index, entry in enumerate(results[frame_id]):
            label = _TRACKER_LABELS.get(entry["detection_name"].lower())
            if label is None:
                continue
            width, length, height = entry["size"]
            rotation = rotation_matrix_from_quaternion(entry["rotation"])
            if rotation is None or not np.isfinite(rotation).all():
                raise ValueError(f"Invalid nuScenes box rotation for sample {frame_id!r}.")
            boxes.append(_world_box(
                index, label, entry["translation"], [length, width, height],
                rotation[:, 0], entry["detection_score"], pose,
            ))
        return boxes

    return read
