#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert raw V2V4Real into the nested TrajZoo `trajzoo_v1` format.

V2V4Real is a multi-vehicle (V2V) dataset: each raw scenario is recorded by two
connected vehicles (CAVs), each stored as its own subdirectory of per-frame YAML
files. Each CAV has its OWN ego pose and its OWN sensors, so each CAV becomes its
OWN TrajZoo scenario:

    <scenario>#<cav1>, <scenario>#<cav2>

The CAVs are synchronized and observe largely the SAME agents. For training
only, objects are accumulated across CAVs independently at every frame:

  * <scenario>#<cav1> contains ALL objects cav1 observes in each frame.
  * <scenario>#<cav2> contains only objects whose `ass_id` does not identify an
    object already retained from cav1 in that frame.

Dedup is per-frame (not global). Validation and test keep every CAV's observed
objects for faithful exploration/evaluation. Each CAV scenario keeps its own ego
(from its ego->world pose) and its own sensor metadata (lidar path + lidar
pose). Every agent is emitted as a target. The converter maps raw class labels
to the canonical vocabulary and preserves them in `metadata.raw_class`.

Numeric frame identifiers determine timestamps. Ego and object velocities are
estimated from their world-coordinate trajectories because the released YAML
does not provide usable velocity values.

Coordinate frame: the released V2V4Real YAML stores vehicle locations in the
ego/LiDAR frame while `lidar_pose` is global. The converter therefore transforms
all vehicle boxes into world coordinates.

Output conforms to `trajzoo_v1`: dataset -> scenarios -> scenes -> objects, with
kinematics under `state` for both ego and objects.
"""

import argparse
import math
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.utils.categories import to_canonical


NATIVE_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"
FORMAT = "trajzoo_v1"
DATASET_NAME = "v2v4real"


def _to_builtin(value):
    """Recursively convert numpy types in a parsed YAML to built-in types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def read_yaml(path):
    """Read a V2V4Real frame YAML, falling back to the unsafe loader if needed."""
    with open(path, "r") as f:
        try:
            data = yaml.safe_load(f)
        except yaml.constructor.ConstructorError:
            data = None
    if data is None:
        with open(path, "r") as f:
            data = yaml.load(f, Loader=yaml.UnsafeLoader)
    return _to_builtin(data or {})


def numeric_sort_key(path):
    """Sort key ordering frame files numerically by stem when possible."""
    try:
        return 0, int(path.stem), path.stem
    except ValueError:
        return 1, path.stem


def frame_number(stem):
    """Return the integer frame number for a stem, or None if non-numeric."""
    return int(stem) if str(stem).isdigit() else None


def safe_id(value):
    """Sanitize a string for use inside an id."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


# ---------------------------------------------------------------------------- #
# Coordinate transforms                                                        #
# ---------------------------------------------------------------------------- #

def as_matrix(value):
    """Return a 4x4 float matrix from `value`, or None if not convertible."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape == (4, 4):
        return array
    if array.size == 16:
        return array.reshape(4, 4)
    return None


def pose_matrix_from_pose(values):
    """Build a 4x4 pose matrix from a [x, y, z, roll, yaw, pitch] pose (degrees)."""
    if values is None or len(values) < 6:
        return None
    x, y, z, _, yaw_deg, _ = map(float, values[:6])
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    matrix[:3, 3] = [x, y, z]
    return matrix


def ego_to_world_matrix(frame_yaml):
    """Resolve the ego->world transform from a frame's pose fields (identity if none)."""
    for key in ("true_ego_pos", "lidar_pose", "ego_pose"):
        value = frame_yaml.get(key)
        if value is None:
            continue
        matrix = as_matrix(value)
        if matrix is not None:
            return matrix
        if isinstance(value, (list, tuple)):
            matrix = pose_matrix_from_pose(value)
            if matrix is not None:
                return matrix
    return np.eye(4, dtype=np.float64)


def wrap_angle(angle):
    """Wrap an angle to (-pi, pi]."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_matrix(matrix):
    """Extract yaw from a 4x4 transform's rotation."""
    return math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))


def yaw_from_vehicle(vehicle):
    """Return a vehicle's yaw (radians) from its angle field (degrees)."""
    angle = vehicle.get("angle", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0]
    return math.radians(float(angle[1])) if len(angle) >= 2 else 0.0


def transform_point(matrix, x, y, z):
    """Apply a 4x4 transform to a 3D point."""
    out = matrix @ np.array([float(x), float(y), float(z), 1.0], dtype=np.float64)
    return float(out[0]), float(out[1]), float(out[2])


# ---------------------------------------------------------------------------- #
# TrajZoo object / ego / sensor builders                                       #
# ---------------------------------------------------------------------------- #

def build_ego_state(ego_to_world):
    """Build the ego state from a CAV's ego->world transform."""
    x, y, z = map(float, ego_to_world[:3, 3])
    yaw = yaw_from_matrix(ego_to_world)
    return {
        "state": {
            "center": [x, y],
            "heading": yaw,
            "velocity": None,
            "bbox": None,
        },
        "metadata": {"center_z": z},
    }


def build_object(track_id, vehicle, ego_to_world):
    """
    Build a trajzoo_v1 object from a V2V4Real vehicle entry.

    Args:
        track_id (str): Track id local to this CAV scenario.
        vehicle (dict): The vehicle record.
        ego_to_world (np.ndarray): The CAV's ego->world transform.
    Returns:
        dict: A trajzoo_v1 object with kinematics under `state`.
            The `bbox` z value follows TrajZoo convention: center z.
    """
    raw_x, raw_y, raw_z = map(float, (vehicle.get("location") or [0.0, 0.0, 0.0])[:3])
    raw_yaw = yaw_from_vehicle(vehicle)
    extent = vehicle.get("extent")

    x, y, z_center = transform_point(ego_to_world, raw_x, raw_y, raw_z)
    yaw = wrap_angle(yaw_from_matrix(ego_to_world) + raw_yaw)

    bbox = None
    if extent is not None:
        bbox = [
            float(x), float(y), float(z_center),
            2.0 * float(extent[0]),   # length
            2.0 * float(extent[1]),   # width
            2.0 * float(extent[2]),   # height
        ]

    raw_class = str(vehicle.get("obj_type") or vehicle.get("type") or "vehicle")
    return {
        "track_id": str(track_id),
        "agent_class": to_canonical(raw_class, DATASET_NAME),
        "target_agent": True,
        "use_as_context": True,
        "use_as_past": True,
        "metadata": {"raw_class": raw_class},
        "state": {
            "center": [float(x), float(y)],
            "heading": float(yaw),
            "velocity": None,
            "bbox": bbox,
        },
    }


def build_sensors_data(cav_dir, frame_stem, lidar_to_world):
    """
    Build the LiDAR path and world transform for one CAV frame.

    Args:
        cav_dir (Path): Directory containing one CAV's frame files.
        frame_stem (str): Current frame file stem.
        lidar_to_world (np.ndarray): Homogeneous LiDAR-to-world transform.

    Returns:
        dict: Canonical sensor paths and calibration payload.
    """
    pcd = cav_dir / f"{frame_stem}.pcd"
    bin_ = cav_dir / f"{frame_stem}.bin"
    lidar = pcd if pcd.is_file() else (bin_ if bin_.is_file() else pcd)
    return {
        "images": [],
        "lidar": str(lidar),
        "calibration": {
            "lidar_to_world": np.asarray(lidar_to_world, dtype=float).tolist(),
            "camera_to_lidar": [],
            "camera_intrinsics": [],
        },
    }


# ---------------------------------------------------------------------------- #
# Scenario discovery and conversion                                            #
# ---------------------------------------------------------------------------- #

def find_cav_dirs(scenario_dir):
    """Find the CAV subdirectories of a scenario (any dir containing frame YAMLs)."""
    parents = {path.parent for path in scenario_dir.rglob("*.yaml") if path.is_file()}
    return sorted(parents, key=lambda path: path.relative_to(scenario_dir).as_posix())


def cav_frames(cav_dir):
    """Map frame_stem -> yaml path for one CAV directory."""
    frames = {}
    for path in cav_dir.glob("*.yaml"):
        if frame_number(path.stem) is not None:
            frames[path.stem] = path
    return frames


def assign_temporal_velocities(scenes):
    """
    Estimate ego and object velocities from consecutive world positions.

    Args:
        scenes (list[dict]): Chronological scenes for one CAV.

    Returns:
        None: Velocities are written into each state in place. A state observed
            only once keeps `velocity=None`.
    """
    trajectories = {"ego": []}
    for scene in scenes:
        timestamp = float(scene["timestamp_seconds"])
        ego_state = (scene.get("ego_state") or {}).get("state")
        if ego_state is not None:
            trajectories["ego"].append((timestamp, ego_state))
        for obj in scene["objects"]:
            trajectories.setdefault(
                ("object", str(obj["track_id"])), []
            ).append((timestamp, obj["state"]))

    for trajectory in trajectories.values():
        for index, (timestamp, state) in enumerate(trajectory):
            if len(trajectory) < 2:
                state["velocity"] = None
                continue
            if index == 0:
                other_timestamp, other_state = trajectory[1]
                delta_t = other_timestamp - timestamp
                delta_position = np.asarray(
                    other_state["center"], dtype=float
                ) - np.asarray(state["center"], dtype=float)
            elif index == len(trajectory) - 1:
                other_timestamp, other_state = trajectory[-2]
                delta_t = timestamp - other_timestamp
                delta_position = np.asarray(
                    state["center"], dtype=float
                ) - np.asarray(other_state["center"], dtype=float)
            else:
                previous_timestamp, previous_state = trajectory[index - 1]
                next_timestamp, next_state = trajectory[index + 1]
                delta_t = next_timestamp - previous_timestamp
                delta_position = np.asarray(
                    next_state["center"], dtype=float
                ) - np.asarray(previous_state["center"], dtype=float)

            if delta_t <= 0.0:
                state["velocity"] = None
                continue
            velocity = delta_position / delta_t
            state["velocity"] = [float(velocity[0]), float(velocity[1])]


def convert_scenario(scenario_dir, deduplicate=True):
    """
    Convert one raw V2V4Real scenario into one trajzoo_v1 scenario per CAV.

    Args:
        scenario_dir (Path): The raw scenario directory.
        deduplicate (bool): If True, deduplicate cross-CAV objects per frame.

    Returns:
        list[dict]: One trajzoo_v1 scenario per CAV.
    """
    cav_dirs = find_cav_dirs(scenario_dir)
    if not cav_dirs:
        return []

    frames_by_cav = [cav_frames(cav_dir) for cav_dir in cav_dirs]
    covered_ids_by_frame = {}

    scenarios = []
    for cav_index, (cav_dir, frame_map) in enumerate(
        zip(cav_dirs, frames_by_cav)
    ):
        scenes = []
        ordered_frame_stems = sorted(
            frame_map, key=lambda stem: numeric_sort_key(Path(stem))
        )
        first_frame_number = (
            frame_number(ordered_frame_stems[0])
            if ordered_frame_stems else None
        )
        for frame_stem in ordered_frame_stems:
            frame_yaml = read_yaml(frame_map[frame_stem])
            ego_to_world = ego_to_world_matrix(frame_yaml)
            covered = covered_ids_by_frame.setdefault(frame_stem, set())

            objects = []
            vehicles = frame_yaml.get("vehicles", {}) or {}
            for track_id, vehicle in sorted(vehicles.items(), key=lambda item: str(item[0])):
                track_key = str(track_id)
                association_id = vehicle.get("ass_id", -1)
                try:
                    association_key = (
                        None if int(association_id) < 0
                        else str(int(association_id))
                    )
                except (TypeError, ValueError):
                    association_key = None

                if (
                    deduplicate
                    and cav_index > 0
                    and association_key is not None
                    and association_key in covered
                ):
                    continue
                if deduplicate and cav_index == 0:
                    covered.add(track_key)
                objects.append(build_object(track_id, vehicle, ego_to_world))

            current_frame_number = frame_number(frame_stem)
            scenes.append({
                "scene_id": str(current_frame_number),
                "timestamp_seconds": (
                    current_frame_number - first_frame_number
                ) / NATIVE_FPS,
                "ego_state": build_ego_state(ego_to_world),
                "sensors_data": build_sensors_data(
                    cav_dir, frame_stem, ego_to_world
                ),
                "map_data": None,
                "metadata": {"frame_stem": frame_stem},
                "objects": objects,
            })

        if scenes:
            assign_temporal_velocities(scenes)
            cav_name = cav_dir.relative_to(scenario_dir).as_posix()
            scenarios.append({"scenario_id": safe_id(f"{scenario_dir.name}#{cav_name}"), "scenes": scenes})
    return scenarios


def convert_split(dataset_root, output_dir, split):
    """Convert one V2V4Real split to a `trajzoo_v1` pickle."""
    split_dir = Path(dataset_root).expanduser().resolve() / split
    if not split_dir.is_dir():
        print(f"[skip] Missing split: {split_dir}")
        return None

    scenarios = []
    deduplicate = split == "train"
    for scenario_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        try:
            for scenario in convert_scenario(
                scenario_dir,
                deduplicate=deduplicate,
            ):
                scenarios.append(scenario)
                print(f"[ok] {split}/{scenario['scenario_id']} ({len(scenario['scenes'])} scenes)")
        except Exception as exc:
            print(f"[warn] Skipping scenario {scenario_dir.name}: {exc}")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": FORMAT,
        "dataset": DATASET_NAME,
        "split": split,
        "fps": NATIVE_FPS,
        "coordinate_frame": "world",
        "coordinate_units": "meters",
        "scenarios": scenarios,
    }
    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[saved] {output_path} ({len(scenarios)} scenarios)")
    return output_path


def build_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Convert raw V2V4Real to the TrajZoo trajzoo_v1 format.")
    parser.add_argument("dataset_root", type=str, help="Path containing V2V4Real train/valid/test folders.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


if __name__ == "__main__":
    args = build_args()
    for split_name in args.splits:
        convert_split(
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            split=split_name,
        )
