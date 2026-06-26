#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
import pickle
import re
from pathlib import Path

import numpy as np
import yaml


DEFAULT_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"


def _to_builtin(value):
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
    try:
        return 0, int(path.stem), path.stem
    except ValueError:
        return 1, path.stem


def safe_id(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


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


def pose_matrix_from_pose(values):
    if values is None or len(values) < 6:
        return None

    x, y, z, roll_deg, yaw_deg, pitch_deg = map(float, values[:6])
    yaw = math.radians(yaw_deg)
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
    matrix[:3, 3] = [x, y, z]
    return matrix


def ego_to_world_matrix(frame_yaml):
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
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_matrix(matrix):
    return math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))


def yaw_from_vehicle(vehicle):
    angle = vehicle.get("angle", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0]
    if len(angle) >= 2:
        return math.radians(float(angle[1]))
    return 0.0


def transform_point(matrix, x, y, z):
    point = np.array([float(x), float(y), float(z), 1.0], dtype=np.float64)
    out = matrix @ point
    return float(out[0]), float(out[1]), float(out[2])


def transform_velocity(matrix, vel_x, vel_y):
    out = matrix[:2, :2] @ np.array([float(vel_x), float(vel_y)], dtype=np.float64)
    return float(out[0]), float(out[1])


def build_ego_state(frame_yaml, ego_to_world):
    x, y, z = map(float, ego_to_world[:3, 3])
    yaw = yaw_from_matrix(ego_to_world)
    speed = float(frame_yaml.get("ego_speed", 0.0))
    velocity = [speed * math.cos(yaw), speed * math.sin(yaw)]
    return {
        "position": [x, y],
        "z": z,
        "yaw": yaw,
        "speed": speed,
        "velocity": velocity,
    }


def vehicle_size(vehicle):
    extent = vehicle.get("extent")
    if extent is None:
        return None
    return [
        2.0 * float(extent[0]),
        2.0 * float(extent[1]),
        2.0 * float(extent[2]),
    ]


def vehicle_position(vehicle, ego_to_world, vehicle_frame):
    x, y, z = map(float, vehicle.get("location", [0.0, 0.0, 0.0])[:3])
    if vehicle_frame == "local":
        return transform_point(ego_to_world, x, y, z)
    return x, y, z


def vehicle_yaw(vehicle, ego_to_world, vehicle_frame):
    yaw = yaw_from_vehicle(vehicle)
    if vehicle_frame == "local":
        yaw = yaw_from_matrix(ego_to_world) + yaw
    return wrap_angle(yaw)


def vehicle_velocity(vehicle, yaw, ego_to_world, vehicle_frame):
    speed = float(vehicle.get("speed", vehicle.get("velocity", 0.0)) or 0.0)
    local_vx = speed * math.cos(yaw if vehicle_frame == "global" else yaw_from_vehicle(vehicle))
    local_vy = speed * math.sin(yaw if vehicle_frame == "global" else yaw_from_vehicle(vehicle))
    if vehicle_frame == "local":
        return transform_velocity(ego_to_world, local_vx, local_vy)
    return float(local_vx), float(local_vy)


def build_object(track_id, vehicle, ego_to_world, vehicle_frame):
    x, y, z = vehicle_position(vehicle, ego_to_world, vehicle_frame)
    yaw = vehicle_yaw(vehicle, ego_to_world, vehicle_frame)
    vel_x, vel_y = vehicle_velocity(vehicle, yaw, ego_to_world, vehicle_frame)
    size = vehicle_size(vehicle)
    speed = math.hypot(vel_x, vel_y)

    return {
        "track_id": str(track_id),
        "agent_class": str(vehicle.get("obj_type") or vehicle.get("type") or "vehicle"),
        "target_agent": True,
        "use_as_context": True,
        "use_as_past": True,
        "center": [float(x), float(y)],
        "bbox": None,
        "heading": float(yaw),
        "velocity": [float(vel_x), float(vel_y)],
        "state": {
            "z": float(z),
            "yaw": float(yaw),
            "velocity": [float(vel_x), float(vel_y)],
            "speed": speed,
            "size": size,
        },
    }


def build_objects(frame_yaml, ego_to_world, vehicle_frame):
    vehicles = frame_yaml.get("vehicles", {}) or {}
    return [
        build_object(track_id, vehicle, ego_to_world, vehicle_frame)
        for track_id, vehicle in sorted(vehicles.items(), key=lambda item: str(item[0]))
    ]


def find_agent_dirs(scenario_dir):
    parents = {
        path.parent
        for path in scenario_dir.rglob("*.yaml")
        if path.is_file()
    }
    return sorted(parents, key=lambda path: path.relative_to(scenario_dir).as_posix())


def agent_id_from_dir(scenario_dir, agent_dir):
    return agent_dir.relative_to(scenario_dir).as_posix()


def resolve_lidar_path(agent_dir, frame_stem):
    candidates = [
        agent_dir / f"{frame_stem}.pcd",
        agent_dir / f"{frame_stem}.bin",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def build_sensor_data(agent_dir, yaml_path, ego_state, ego_to_world):
    lidar_path = resolve_lidar_path(agent_dir, yaml_path.stem)
    pcd_path = agent_dir / f"{yaml_path.stem}.pcd"
    bin_path = agent_dir / f"{yaml_path.stem}.bin"
    return {
        "images": {},
        "lidar": str(lidar_path),
        "lidar_pcd": str(pcd_path) if pcd_path.is_file() else "",
        "lidar_bin": str(bin_path) if bin_path.is_file() else "",
        "annotation": str(yaml_path),
        "ego_state": ego_state,
        "lidar_pose": {
            "position": list(ego_state["position"]),
            "z": ego_state.get("z", 0.0),
            "yaw": ego_state.get("yaw", 0.0),
        },
        "calibration": {
            "ego_to_world": ego_to_world.tolist(),
            "world_to_ego": np.linalg.inv(ego_to_world).tolist(),
            "lidar_to_ego": np.eye(4, dtype=np.float64).tolist(),
            "ego_to_lidar": np.eye(4, dtype=np.float64).tolist(),
        },
    }


def build_sample(scenario_id, agent_id, agent_dir, yaml_path, frame_index, fps, vehicle_frame):
    frame_yaml = read_yaml(yaml_path)
    ego_to_world = ego_to_world_matrix(frame_yaml)
    ego_state = build_ego_state(frame_yaml, ego_to_world)
    source_scene_id = f"{scenario_id}#{agent_id}"

    return {
        "sample_id": f"v2v4real_{safe_id(source_scene_id)}_{safe_id(yaml_path.stem)}",
        "scenario_id": source_scene_id,
        "frame": yaml_path.stem,
        "timestamp": frame_index / fps,
        "ego_state": ego_state,
        "sensors_data": build_sensor_data(
            agent_dir=agent_dir,
            yaml_path=yaml_path,
            ego_state=ego_state,
            ego_to_world=ego_to_world,
        ),
        "map_data": None,
        "metadata": {
            "source_scene_id": source_scene_id,
            "source_scenario_id": scenario_id,
            "source_agent_id": agent_id,
            "frame_index": frame_index,
            "frame_number": int(yaml_path.stem) if yaml_path.stem.isdigit() else None,
            "coordinate_frame": "world",
            "raw_vehicle_frame": vehicle_frame,
        },
        "objects": build_objects(frame_yaml, ego_to_world, vehicle_frame),
    }


def convert_split(dataset_root, output_dir, split, fps=DEFAULT_FPS, vehicle_frame="global"):
    split_dir = Path(dataset_root).expanduser().resolve() / split
    if not split_dir.is_dir():
        print(f"[skip] Missing split: {split_dir}")
        return None

    samples = []
    agent_scene_count = 0

    for scenario_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        scenario_id = scenario_dir.name
        agent_dirs = find_agent_dirs(scenario_dir)
        if not agent_dirs:
            print(f"[warn] No YAML agent dirs in {split}/{scenario_id}")
            continue

        for agent_dir in agent_dirs:
            agent_id = agent_id_from_dir(scenario_dir, agent_dir)
            yaml_files = sorted(agent_dir.glob("*.yaml"), key=numeric_sort_key)
            if not yaml_files:
                continue

            agent_scene_count += 1
            before = len(samples)
            for frame_index, yaml_path in enumerate(yaml_files):
                try:
                    samples.append(
                        build_sample(
                            scenario_id=scenario_id,
                            agent_id=agent_id,
                            agent_dir=agent_dir,
                            yaml_path=yaml_path,
                            frame_index=frame_index,
                            fps=fps,
                            vehicle_frame=vehicle_frame,
                        )
                    )
                except Exception as exc:
                    print(f"[warn] Skipping malformed frame {yaml_path}: {exc}")

            print(f"[ok] {split}/{scenario_id}#{agent_id}: {len(samples) - before} frames")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": "trajzoo_frames_v1",
        "dataset": "v2v4real",
        "split": split,
        "fps": fps,
        "samples": samples,
    }

    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[saved] {output_path} ({len(samples)} samples, {agent_scene_count} agent-scenes)")
    return output_path


def build_args():
    parser = argparse.ArgumentParser(description="Convert raw V2V4Real to TrajZoo pickle format.")
    parser.add_argument("dataset_root", type=str, help="Path containing V2V4Real train/valid/test folders.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--vehicle_frame",
        choices=["global", "local"],
        default="global",
        help="Frame of YAML vehicle locations. Use local only for YAML variants storing boxes in ego/LiDAR frame.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = build_args()
    for split_name in args.splits:
        convert_split(
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            split=split_name,
            fps=args.fps,
            vehicle_frame=args.vehicle_frame,
        )
