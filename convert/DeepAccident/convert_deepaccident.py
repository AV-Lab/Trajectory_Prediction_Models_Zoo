#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert raw DeepAccident into the nested TrajZoo `trajzoo_v1` format.

DeepAccident is a multi-agent (V2V) dataset: each raw scenario is recorded from
several agents (ego_vehicle, ego_vehicle_behind, other_vehicle,
other_vehicle_behind), each with its own label files and its own sensors. Object
labels are in LiDAR-local coordinates, so this converter transforms them to WORLD
using each frame's `ego_to_world @ lidar_to_ego` calibration chain (falling back
to the ego label pose when calibration is unavailable).

Each agent has its OWN ego pose and its OWN sensors, so each agent becomes its
OWN TrajZoo scenario:

    <scenario>#<ego_vehicle>, <scenario>#<other_vehicle>, ...

Because the agents share a global object id space once transformed to world,
they observe largely the SAME objects. For training only, objects are
DEDUPLICATED across agents PER FRAME, in agent order:

  * <scenario>#<agent1> contains ALL objects agent1 observes in each frame.
  * <scenario>#<agent2> contains, in each frame, ONLY objects not already
    covered by an earlier agent in that SAME frame.

Dedup is per-frame (not global). Validation and test keep every agent's observed
objects for faithful exploration/evaluation. Each agent scenario keeps its own
ego and its own sensor paths. Every agent is emitted as a target. The converter
maps raw class labels to the canonical TrajZoo vocabulary and preserves each
original label under object metadata.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.utils.categories import to_canonical


AGENTS = ("ego_vehicle", "ego_vehicle_behind", "other_vehicle", "other_vehicle_behind")
CAMERA_SENSORS = (
    "Camera_FrontLeft", "Camera_Front", "Camera_FrontRight",
    "Camera_BackLeft", "Camera_Back", "Camera_BackRight",
)
LIDAR_SENSOR = "lidar01"
DEFAULT_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"
FORMAT = "trajzoo_v1"
DATASET_NAME = "deepaccident"

EGO_OBJ_ID = -100
MAX_VALID_OBJ_ID = 20000

_TRAILING_NUMBER = re.compile(r"(\d+)(?!.*\d)")
_EGO_TO_WORLD_KEYS = {
    "egotoworld", "ego2world", "worldfromego",
}
_LIDAR_TO_EGO_KEYS = {
    "lidartoego", "lidar2ego", "egofromlidar",
}
_LOCAL_TO_WORLD_KEYS = {
    "lidartoworld", "lidar2world",
    "sensortoworld", "sensor2world", "cameratoworld", "camera2world",
    "localtoworld", "local2world", "vehicletoworld", "vehicle2world",
    "worldfromlidar", "worldfromsensor", "worldfromlocal",
    "worldfromvehicle",
}
_WORLD_TO_LOCAL_KEYS = {
    "worldtolidar", "world2lidar",
    "worldtosensor", "world2sensor", "worldtolocal", "world2local",
    "worldtovehicle", "world2vehicle", "lidarfromworld",
    "sensorfromworld", "localfromworld", "vehiclefromworld",
}


def _key(value):
    """Normalize a calibration key to lowercase alphanumerics for matching."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def frame_number(stem):
    """Extract the trailing integer from a frame file stem, or None."""
    match = _TRAILING_NUMBER.search(str(stem))
    return int(match.group(1)) if match else None


def safe_id(value):
    """Sanitize a string for use inside an id."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def read_pickle(path):
    """Load a pickle file, or return None if it is missing."""
    if not path.is_file():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------- #
# Label parsing                                                                #
# ---------------------------------------------------------------------------- #

def parse_label_file(label_path):
    """
    Parse a DeepAccident label file into objects and the ego label.

    Args:
        label_path (Path): Path to the label .txt file.

    Returns:
        tuple[list[dict], dict or None, tuple[float, float]]: Parsed objects,
            optional ego label, and ego velocity in world coordinates.

    Raises:
        ValueError: On a malformed label line.
    """
    with open(label_path, "r") as f:
        lines = f.readlines()
    if not lines:
        raise ValueError(f"Empty DeepAccident label file: {label_path}")

    ego_velocity_parts = lines[0].strip().split()
    if len(ego_velocity_parts) < 2:
        raise ValueError(
            f"Malformed ego velocity in the first line of {label_path}."
        )
    ego_velocity = (
        float(ego_velocity_parts[0]),
        float(ego_velocity_parts[1]),
    )

    objects = []
    ego_label = None
    for line_number, line in enumerate(lines[1:], start=2):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) < 11:
            raise ValueError(
                f"Malformed label line {line_number} in {label_path}: "
                f"{line!r}"
            )
        obj = {
            "label": parts[0],
            "x": float(parts[1]),
            "y": float(parts[2]),
            "z": float(parts[3]),
            "length": float(parts[4]),
            "width": float(parts[5]),
            "height": float(parts[6]),
            "yaw": -float(parts[7]),
            "vel_x": float(parts[8]),
            "vel_y": -float(parts[9]),
            "obj_id": int(parts[10]),
        }
        if obj["obj_id"] == EGO_OBJ_ID:
            ego_label = obj
        elif 0 <= obj["obj_id"] < MAX_VALID_OBJ_ID:
            objects.append(obj)
    return objects, ego_label, ego_velocity


# ---------------------------------------------------------------------------- #
# Coordinate transforms (local -> world)                                       #
# ---------------------------------------------------------------------------- #

def as_matrix(value, shape=(4, 4)):
    """Return a float matrix with `shape`, or None if not convertible."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape == shape:
        return array
    if array.size == int(np.prod(shape)):
        return array.reshape(shape)
    return None


def find_matrix_by_keys(value, wanted_keys, shape=(4, 4)):
    """Recursively find a calibration matrix with a matching normalized key."""
    if isinstance(value, dict):
        for key, item in value.items():
            if _key(key) in wanted_keys:
                matrix = as_matrix(item, shape=shape)
                if matrix is not None:
                    return matrix
        for item in value.values():
            matrix = find_matrix_by_keys(item, wanted_keys, shape=shape)
            if matrix is not None:
                return matrix
    elif isinstance(value, (list, tuple)):
        for item in value:
            matrix = find_matrix_by_keys(item, wanted_keys, shape=shape)
            if matrix is not None:
                return matrix
    return None


def pose_matrix(x, y, z, yaw):
    """Build a 4x4 world pose matrix from a 2D position, z, and yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    matrix[:3, 3] = [float(x), float(y), float(z)]
    return matrix


def fallback_transform_from_ego(ego_label):
    """Derive a local->world transform from the ego label pose when calibration is absent."""
    if ego_label is None:
        return np.eye(4, dtype=np.float64), "identity"
    return pose_matrix(
        ego_label.get("x", 0.0), ego_label.get("y", 0.0),
        ego_label.get("z", 0.0), ego_label.get("yaw", 0.0),
    ), "ego_label"


def local_to_world_from_calibration(calibration, ego_label):
    """Resolve the LiDAR-local->world transform for a frame."""
    if calibration is not None:
        matrix = as_matrix(calibration)
        if matrix is not None:
            return matrix, "calibration"

        ego_to_world = find_matrix_by_keys(calibration, _EGO_TO_WORLD_KEYS)
        lidar_to_ego = find_matrix_by_keys(calibration, _LIDAR_TO_EGO_KEYS)
        if ego_to_world is not None and lidar_to_ego is not None:
            return ego_to_world @ lidar_to_ego, "ego_to_world@lidar_to_ego"

        matrix = find_matrix_by_keys(calibration, _LOCAL_TO_WORLD_KEYS)
        if matrix is not None:
            return matrix, "calibration"
        inverse = find_matrix_by_keys(calibration, _WORLD_TO_LOCAL_KEYS)
        if inverse is not None:
            try:
                return np.linalg.inv(inverse), "calibration_inverse"
            except np.linalg.LinAlgError:
                pass
    return fallback_transform_from_ego(ego_label)


def wrap_angle(angle):
    """Wrap an angle to (-pi, pi]."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def rotation_yaw(matrix):
    """Extract yaw from a 4x4 transform's rotation."""
    return math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))


def transform_point(matrix, x, y, z):
    """Apply a 4x4 transform to a 3D point."""
    out = matrix @ np.array([float(x), float(y), float(z), 1.0], dtype=np.float64)
    return float(out[0]), float(out[1]), float(out[2])


def transform_velocity(matrix, vel_x, vel_y):
    """Rotate a 2D velocity by a 4x4 transform's rotation."""
    out = matrix[:2, :2] @ np.array([float(vel_x), float(vel_y)], dtype=np.float64)
    return float(out[0]), float(out[1])


def transform_label(obj, local_to_world):
    """Return a copy of an object label transformed into world coordinates."""
    x, y, z = transform_point(local_to_world, obj["x"], obj["y"], obj["z"])
    yaw = wrap_angle(rotation_yaw(local_to_world) + obj.get("yaw", 0.0))
    vel_x, vel_y = transform_velocity(local_to_world, obj.get("vel_x", 0.0), obj.get("vel_y", 0.0))
    return {**obj, "x": x, "y": y, "z": z, "yaw": yaw, "vel_x": vel_x, "vel_y": vel_y}


# ---------------------------------------------------------------------------- #
# TrajZoo object / ego / sensor builders                                       #
# ---------------------------------------------------------------------------- #

def build_object(obj):
    """Build a trajzoo_v1 object from a world-coordinate label."""
    raw_class = str(obj.get("label") or "vehicle")
    return {
        "track_id": str(obj["obj_id"]),
        "agent_class": to_canonical(raw_class, DATASET_NAME),
        "target_agent": True,
        "use_as_context": True,
        "use_as_past": True,
        "metadata": {"raw_class": raw_class},
        "state": {
            "center": [float(obj["x"]), float(obj["y"])],
            "heading": float(obj["yaw"]),
            "velocity": [float(obj["vel_x"]), float(obj["vel_y"])],
            "bbox": [
                float(obj["x"]), float(obj["y"]), float(obj["z"]),
                float(obj["length"]), float(obj["width"]), float(obj["height"]),
            ],
        },
    }


def build_ego_state(ego_label, ego_velocity, local_to_world):
    """Build the scenario ego state from an agent's ego label (world coords)."""
    if ego_label is None:
        x, y, z = transform_point(local_to_world, 0.0, 0.0, 0.0)
        yaw = rotation_yaw(local_to_world)
        bbox = None
    else:
        ego = transform_label(ego_label, local_to_world)
        x, y, z, yaw = ego["x"], ego["y"], ego["z"], ego["yaw"]
        bbox = [x, y, z, ego["length"], ego["width"], ego["height"]]
    vel_x, vel_y = ego_velocity
    return {
        "state": {
            "center": [x, y],
            "heading": yaw,
            "velocity": [vel_x, vel_y],
            "bbox": bbox,
        }
    }


def build_sensors_data(
    agent_base,
    scenario_folder,
    frame_stem,
    lidar_to_world,
    calibration,
):
    """
    Build the sensor paths for one agent frame.

    Args:
        agent_base (Path): The agent's base directory (…/<agent>).
        scenario_folder (str): The scenario folder name (shared across sensors).
        frame_stem (str): The frame stem.
        lidar_to_world (np.ndarray): Homogeneous LiDAR-to-world transform.
        calibration (dict or np.ndarray or None): Raw DeepAccident calibration
            payload for the frame.

    Returns:
        dict: Canonical sensor paths and calibration payload.
    """
    images = [
        str(agent_base / camera / scenario_folder / f"{frame_stem}.jpg")
        for camera in CAMERA_SENSORS
    ]
    lidar = agent_base / LIDAR_SENSOR / scenario_folder / f"{frame_stem}.npz"

    camera_to_lidar = []
    camera_intrinsics = []
    for camera in CAMERA_SENSORS:
        lidar_to_camera = find_matrix_by_keys(
            calibration,
            {_key(f"lidar_to_{camera}")},
        )
        if lidar_to_camera is None:
            camera_to_lidar.append(None)
        else:
            try:
                camera_to_lidar.append(
                    np.linalg.inv(lidar_to_camera).astype(float).tolist()
                )
            except np.linalg.LinAlgError:
                camera_to_lidar.append(None)

        intrinsic = find_matrix_by_keys(
            calibration,
            {_key(f"intrinsic_{camera}")},
            shape=(3, 3),
        )
        camera_intrinsics.append(
            None if intrinsic is None else intrinsic.astype(float).tolist()
        )

    return {
        "images": images,
        "lidar": str(lidar),
        "calibration": {
            "lidar_to_world": np.asarray(lidar_to_world, dtype=float).tolist(),
            "camera_to_lidar": camera_to_lidar,
            "camera_intrinsics": camera_intrinsics,
        },
    }


# ---------------------------------------------------------------------------- #
# Scenario discovery and conversion                                            #
# ---------------------------------------------------------------------------- #

def scenario_key(split_dir, agent_base, label_scenario_dir):
    """Build the shared scenario id (agent name stripped) so agents group together."""
    rel_parts = agent_base.relative_to(split_dir).parts
    if rel_parts and rel_parts[-1] in AGENTS:
        rel_parts = rel_parts[:-1]
    return "/".join((*rel_parts, label_scenario_dir.name))


def discover_scenarios(split_dir, agents):
    """
    Group per-agent label directories into shared scenarios.

    Returns:
        dict[str, dict[str, tuple[Path, Path]]]:
            scenario_id -> {agent_id: (agent_base, label_scenario_dir)}.
    """
    allowed = set(agents) if agents else None
    scenarios = {}
    for label_root in sorted(split_dir.rglob("label")):
        if not label_root.is_dir():
            continue
        agent_base = label_root.parent
        agent_id = agent_base.name
        if allowed is not None and agent_id not in allowed:
            continue
        for label_scenario_dir in sorted(p for p in label_root.iterdir() if p.is_dir()):
            key = scenario_key(split_dir, agent_base, label_scenario_dir)
            scenarios.setdefault(key, {})[agent_id] = (agent_base, label_scenario_dir)
    return scenarios


def ordered_agents(agent_map):
    """Return agent ids present for a scenario, in the canonical AGENTS order."""
    present = [a for a in AGENTS if a in agent_map]
    present += [a for a in sorted(agent_map) if a not in AGENTS]
    return present


def agent_label_frames(label_scenario_dir):
    """Map frame_number -> label file path for one agent's scenario directory."""
    frames = {}
    for path in label_scenario_dir.glob("*.txt"):
        number = frame_number(path.stem)
        if number is not None:
            frames[number] = path
    return frames


def convert_scenario(scenario_id, agent_map, fps, deduplicate=True):
    """
    Convert one shared scenario into one trajzoo_v1 scenario per agent.

    Args:
        scenario_id (str): The shared scenario id.
        agent_map (dict[str, tuple[Path, Path]]): agent_id -> (agent_base,
            label_scenario_dir).
        fps (float): Frequency represented by consecutive converted scenes.
        deduplicate (bool): If True, deduplicate cross-agent objects per frame.

    Returns:
        list[dict]: One trajzoo_v1 scenario per agent.
    """
    order = ordered_agents(agent_map)
    covered_ids_by_frame = {}

    scenarios = []
    for agent_id in order:
        agent_base, label_scenario_dir = agent_map[agent_id]
        scenario_folder = label_scenario_dir.name
        frame_map = agent_label_frames(label_scenario_dir)

        scenes = []
        frame_numbers = sorted(frame_map)
        first_frame_number = frame_numbers[0] if frame_numbers else None
        for frame_num in frame_numbers:
            label_path = frame_map[frame_num]
            objects_local, ego_label, ego_velocity = parse_label_file(label_path)
            calib_path = agent_base / "calib" / scenario_folder / f"{label_path.stem}.pkl"
            calibration = read_pickle(calib_path)
            local_to_world, _ = local_to_world_from_calibration(
                calibration,
                ego_label,
            )
            covered = covered_ids_by_frame.setdefault(frame_num, set())

            objects = []
            for obj in objects_local:
                key = str(obj["obj_id"])
                if deduplicate and key in covered:
                    continue  # already covered by an earlier agent in this frame
                if deduplicate:
                    covered.add(key)
                objects.append(build_object(transform_label(obj, local_to_world)))

            scenes.append({
                "scene_id": str(frame_num),
                "timestamp_seconds": (
                    frame_num - first_frame_number
                ) / float(fps),
                "ego_state": build_ego_state(
                    ego_label,
                    ego_velocity,
                    local_to_world,
                ),
                "sensors_data": build_sensors_data(
                    agent_base,
                    scenario_folder,
                    label_path.stem,
                    local_to_world,
                    calibration,
                ),
                "map_data": None,
                "metadata": {"frame_number": frame_num},
                "objects": objects,
            })

        if scenes:
            scenarios.append({"scenario_id": safe_id(f"{scenario_id}#{agent_id}"), "scenes": scenes})
    return scenarios


def convert_split(dataset_root, output_dir, split, fps=DEFAULT_FPS, agents=AGENTS):
    """Convert one DeepAccident split to a `trajzoo_v1` pickle."""
    split_dir = Path(dataset_root).expanduser().resolve() / split
    if not split_dir.is_dir():
        print(f"[skip] Missing split: {split_dir}")
        return None

    scenario_map = discover_scenarios(split_dir, agents)
    scenarios = []
    deduplicate = split == "train"
    for scenario_id in sorted(scenario_map):
        try:
            for scenario in convert_scenario(
                scenario_id,
                scenario_map[scenario_id],
                fps,
                deduplicate=deduplicate,
            ):
                scenarios.append(scenario)
                print(f"[ok] {split}/{scenario['scenario_id']} ({len(scenario['scenes'])} scenes)")
        except Exception as exc:
            print(f"[warn] Skipping scenario {scenario_id}: {exc}")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": FORMAT,
        "dataset": DATASET_NAME,
        "split": split,
        "fps": fps,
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
    parser = argparse.ArgumentParser(description="Convert raw DeepAccident to the TrajZoo trajzoo_v1 format.")
    parser.add_argument("dataset_root", type=str, help="Path containing DeepAccident train/valid/test folders.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--agents", nargs="+", default=list(AGENTS))
    return parser.parse_args()


if __name__ == "__main__":
    args = build_args()
    for split_name in args.splits:
        convert_split(
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            split=split_name,
            fps=args.fps,
            agents=tuple(args.agents),
        )
