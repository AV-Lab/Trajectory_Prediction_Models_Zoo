#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
import pickle
import re
from pathlib import Path

import numpy as np


CAMERA_SENSORS = (
    "Camera_FrontLeft",
    "Camera_Front",
    "Camera_FrontRight",
    "Camera_BackLeft",
    "Camera_Back",
    "Camera_BackRight",
)
AGENTS = (
    "ego_vehicle",
    "ego_vehicle_behind",
    "other_vehicle",
    "other_vehicle_behind",
)
LIDAR_SENSOR = "lidar01"
DEFAULT_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"

_TRAILING_NUMBER = re.compile(r"(\d+)(?!.*\d)")

_LOCAL_TO_WORLD_KEYS = {
    "egotoworld",
    "ego2world",
    "lidartoworld",
    "lidar2world",
    "sensortoworld",
    "sensor2world",
    "cameratoworld",
    "camera2world",
    "localtoworld",
    "local2world",
    "vehicletoworld",
    "vehicle2world",
    "worldfromego",
    "worldfromlidar",
    "worldfromsensor",
    "worldfromlocal",
    "worldfromvehicle",
}
_WORLD_TO_LOCAL_KEYS = {
    "worldtoego",
    "world2ego",
    "worldtolidar",
    "world2lidar",
    "worldtosensor",
    "world2sensor",
    "worldtolocal",
    "world2local",
    "worldtovehicle",
    "world2vehicle",
    "egofromworld",
    "lidarfromworld",
    "sensorfromworld",
    "localfromworld",
    "vehiclefromworld",
}


def _key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def numeric_sort_key(path):
    number = frame_number(path.stem)
    if number is None:
        return 1, path.stem
    return 0, number, path.stem


def frame_number(stem):
    match = _TRAILING_NUMBER.search(str(stem))
    if match is None:
        return None
    return int(match.group(1))


def safe_id(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def parse_label_file(label_path):
    objects = []
    ego_state = None

    with open(label_path, "r") as f:
        for line_number, line in enumerate(f.readlines()[1:], start=2):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 11:
                raise ValueError(f"Malformed label line {line_number} in {label_path}: {line!r}")

            obj = {
                "label": parts[0],
                "x": float(parts[1]),
                "y": float(parts[2]),
                "z": float(parts[3]),
                "length": float(parts[4]),
                "width": float(parts[5]),
                "height": float(parts[6]),
                "yaw": float(parts[7]),
                "vel_x": float(parts[8]),
                "vel_y": float(parts[9]),
                "obj_id": int(parts[10]),
            }

            if obj["obj_id"] == -100:
                ego_state = obj
            elif 0 <= obj["obj_id"] < 20000:
                objects.append(obj)

    return objects, ego_state


def read_pickle(path):
    if not path.is_file():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def as_matrix(value):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None

    if array.shape == (4, 4):
        return array
    if array.size == 16:
        return array.reshape(4, 4)
    return None


def find_matrix_by_keys(value, wanted_keys):
    if isinstance(value, dict):
        for key, item in value.items():
            if _key(key) in wanted_keys:
                matrix = as_matrix(item)
                if matrix is not None:
                    return matrix
        for item in value.values():
            matrix = find_matrix_by_keys(item, wanted_keys)
            if matrix is not None:
                return matrix
    elif isinstance(value, (list, tuple)):
        for item in value:
            matrix = find_matrix_by_keys(item, wanted_keys)
            if matrix is not None:
                return matrix
    return None


def pose_matrix(x, y, z, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    matrix[:3, 3] = [float(x), float(y), float(z)]
    return matrix


def fallback_transform_from_ego(ego_state):
    if ego_state is None:
        return np.eye(4, dtype=np.float64), "identity"
    return (
        pose_matrix(
            ego_state.get("x", 0.0),
            ego_state.get("y", 0.0),
            ego_state.get("z", 0.0),
            ego_state.get("yaw", 0.0),
        ),
        "ego_label",
    )


def local_to_world_from_calibration(calibration, ego_state):
    if calibration is not None:
        matrix = as_matrix(calibration)
        if matrix is not None:
            return matrix, "calibration"

        matrix = find_matrix_by_keys(calibration, _LOCAL_TO_WORLD_KEYS)
        if matrix is not None:
            return matrix, "calibration"

        inverse = find_matrix_by_keys(calibration, _WORLD_TO_LOCAL_KEYS)
        if inverse is not None:
            try:
                return np.linalg.inv(inverse), "calibration_inverse"
            except np.linalg.LinAlgError:
                pass

    return fallback_transform_from_ego(ego_state)


def wrap_angle(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def rotation_yaw(matrix):
    return math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))


def transform_point(matrix, x, y, z):
    point = np.array([float(x), float(y), float(z), 1.0], dtype=np.float64)
    out = matrix @ point
    return float(out[0]), float(out[1]), float(out[2])


def transform_velocity(matrix, vel_x, vel_y):
    rotation = matrix[:2, :2]
    out = rotation @ np.array([float(vel_x), float(vel_y)], dtype=np.float64)
    return float(out[0]), float(out[1])


def transform_label(obj, local_to_world):
    x, y, z = transform_point(local_to_world, obj["x"], obj["y"], obj["z"])
    yaw = wrap_angle(rotation_yaw(local_to_world) + obj.get("yaw", 0.0))
    vel_x, vel_y = transform_velocity(local_to_world, obj.get("vel_x", 0.0), obj.get("vel_y", 0.0))
    return {
        **obj,
        "x": x,
        "y": y,
        "z": z,
        "yaw": yaw,
        "vel_x": vel_x,
        "vel_y": vel_y,
    }


def build_ego_state(ego_label, local_to_world):
    if ego_label is None:
        x, y, z = transform_point(local_to_world, 0.0, 0.0, 0.0)
        yaw = rotation_yaw(local_to_world)
        vel_x, vel_y = 0.0, 0.0
    else:
        ego = transform_label(ego_label, local_to_world)
        x, y, z = ego["x"], ego["y"], ego["z"]
        yaw = ego["yaw"]
        vel_x, vel_y = ego["vel_x"], ego["vel_y"]

    return {
        "position": [x, y],
        "z": z,
        "yaw": yaw,
        "velocity": [vel_x, vel_y],
        "speed": math.hypot(vel_x, vel_y),
    }


def build_object(obj):
    speed = math.hypot(obj["vel_x"], obj["vel_y"])
    size = [float(obj["length"]), float(obj["width"]), float(obj["height"])]
    return {
        "track_id": str(obj["obj_id"]),
        "agent_class": str(obj.get("label") or "vehicle"),
        "target_agent": True,
        "use_as_context": True,
        "use_as_past": True,
        "center": [float(obj["x"]), float(obj["y"])],
        "bbox": None,
        "heading": float(obj["yaw"]),
        "velocity": [float(obj["vel_x"]), float(obj["vel_y"])],
        "state": {
            "z": float(obj["z"]),
            "yaw": float(obj["yaw"]),
            "velocity": [float(obj["vel_x"]), float(obj["vel_y"])],
            "speed": speed,
            "size": size,
            "length": size[0],
            "width": size[1],
            "height": size[2],
        },
    }


def relative_scenario_id(split_dir, agent_base, label_scenario_dir):
    rel_parts = agent_base.relative_to(split_dir).parts
    if rel_parts and rel_parts[-1] in AGENTS:
        rel_parts = rel_parts[:-1]
    return "/".join((*rel_parts, label_scenario_dir.name))


def iter_label_scenarios(split_dir, agents):
    allowed_agents = set(agents) if agents else None
    for label_root in sorted(split_dir.rglob("label")):
        if not label_root.is_dir():
            continue
        agent_base = label_root.parent
        agent_id = agent_base.name
        if allowed_agents is not None and agent_id not in allowed_agents:
            continue
        for label_scenario_dir in sorted(path for path in label_root.iterdir() if path.is_dir()):
            yield {
                "scenario_id": relative_scenario_id(split_dir, agent_base, label_scenario_dir),
                "agent_id": agent_id,
                "agent_base": agent_base,
                "label_dir": label_scenario_dir,
                "scenario_folder": label_scenario_dir.name,
            }


def sensor_path(agent_base, sensor_name, scenario_folder, frame_stem, extension):
    return agent_base / sensor_name / scenario_folder / f"{frame_stem}{extension}"


def build_sensor_data(agent_base, scenario_folder, frame_stem, camera_sensors, local_to_world, ego_state):
    images = {
        camera: str(sensor_path(agent_base, camera, scenario_folder, frame_stem, ".jpg"))
        for camera in camera_sensors
    }
    lidar_candidates = [
        sensor_path(agent_base, LIDAR_SENSOR, scenario_folder, frame_stem, ".npz"),
        sensor_path(agent_base, LIDAR_SENSOR, scenario_folder, frame_stem, ".pcd"),
        sensor_path(agent_base, LIDAR_SENSOR, scenario_folder, frame_stem, ".bin"),
    ]
    lidar_path = next((path for path in lidar_candidates if path.is_file()), lidar_candidates[0])
    calib_path = sensor_path(agent_base, "calib", scenario_folder, frame_stem, ".pkl")

    return {
        "images": images,
        "lidar": str(lidar_path),
        "annotation": str(sensor_path(agent_base, "label", scenario_folder, frame_stem, ".txt")),
        "calibration": str(calib_path),
        "ego_state": ego_state,
        "lidar_pose": {
            "position": list(ego_state["position"]),
            "z": ego_state.get("z", 0.0),
            "yaw": ego_state.get("yaw", 0.0),
        },
        "local_to_world": local_to_world.tolist(),
    }


def build_sample(info, label_path, frame_index, fps, camera_sensors):
    objects_local, ego_label = parse_label_file(label_path)
    frame_stem = label_path.stem
    calib_path = sensor_path(info["agent_base"], "calib", info["scenario_folder"], frame_stem, ".pkl")
    calibration = read_pickle(calib_path)
    local_to_world, transform_source = local_to_world_from_calibration(calibration, ego_label)
    ego_state = build_ego_state(ego_label, local_to_world)

    source_scene_id = f"{info['scenario_id']}#{info['agent_id']}"
    objects = [
        build_object(transform_label(obj, local_to_world))
        for obj in objects_local
    ]
    frame_num = frame_number(frame_stem)

    return {
        "sample_id": f"deepaccident_{safe_id(source_scene_id)}_{safe_id(frame_stem)}",
        "scenario_id": source_scene_id,
        "frame": frame_stem,
        "timestamp": frame_index / fps,
        "ego_state": ego_state,
        "sensors_data": build_sensor_data(
            agent_base=info["agent_base"],
            scenario_folder=info["scenario_folder"],
            frame_stem=frame_stem,
            camera_sensors=camera_sensors,
            local_to_world=local_to_world,
            ego_state=ego_state,
        ),
        "map_data": None,
        "metadata": {
            "source_scene_id": source_scene_id,
            "source_scenario_id": info["scenario_id"],
            "source_agent_id": info["agent_id"],
            "frame_index": frame_index,
            "frame_number": frame_num,
            "coordinate_frame": "world",
            "raw_coordinate_frame": "local",
            "transform_source": transform_source,
        },
        "objects": objects,
    }


def convert_split(dataset_root, output_dir, split, fps=DEFAULT_FPS, camera_sensors=CAMERA_SENSORS, agents=AGENTS):
    split_dir = Path(dataset_root).expanduser().resolve() / split
    if not split_dir.is_dir():
        print(f"[skip] Missing split: {split_dir}")
        return None

    samples = []
    scenario_count = 0

    for info in iter_label_scenarios(split_dir, agents):
        label_files = sorted(info["label_dir"].glob("*.txt"), key=numeric_sort_key)
        if not label_files:
            continue

        scenario_count += 1
        before = len(samples)
        for frame_index, label_path in enumerate(label_files):
            try:
                samples.append(
                    build_sample(
                        info=info,
                        label_path=label_path,
                        frame_index=frame_index,
                        fps=fps,
                        camera_sensors=camera_sensors,
                    )
                )
            except Exception as exc:
                print(f"[warn] Skipping malformed frame {label_path}: {exc}")

        print(
            f"[ok] {split}/{info['scenario_id']}#{info['agent_id']}: "
            f"{len(samples) - before} frames"
        )

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": "trajzoo_frames_v1",
        "dataset": "deepaccident",
        "split": split,
        "fps": fps,
        "samples": samples,
    }

    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[saved] {output_path} ({len(samples)} samples, {scenario_count} agent-scenes)")
    return output_path


def build_args():
    parser = argparse.ArgumentParser(description="Convert raw DeepAccident to TrajZoo pickle format.")
    parser.add_argument("dataset_root", type=str, help="Path containing DeepAccident train/valid/test folders.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--camera_sensors", nargs="+", default=list(CAMERA_SENSORS))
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
            camera_sensors=tuple(args.camera_sensors),
            agents=tuple(args.agents),
        )
