#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
import pickle
from pathlib import Path

import yaml


CAMERA_SENSORS = ("camera0", "camera1", "camera2", "camera3")
DEFAULT_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"


def read_yaml(path):
    with open(path, "r") as f:
        try:
            return yaml.safe_load(f) or {}
        except yaml.constructor.ConstructorError:
            pass

    with open(path, "r") as f:
        return yaml.load(f, Loader=yaml.UnsafeLoader) or {}


def numeric_sort_key(path):
    try:
        return 0, int(path.stem)
    except ValueError:
        return 1, path.stem


def build_sensor_data(vehicle_dir, frame_stem, camera_sensors):
    images = {}
    for camera in camera_sensors:
        images[camera] = str(vehicle_dir / f"{frame_stem}_{camera}.png")

    return {
        "images": images,
        "lidar": str(vehicle_dir / f"{frame_stem}.pcd"),
        "annotation": str(vehicle_dir / f"{frame_stem}.yaml"),
    }


def build_ego_state(frame_yaml):
    ego_pos = frame_yaml.get("true_ego_pos")
    if ego_pos is None:
        return None

    x, y, z, roll, yaw_deg, pitch = ego_pos
    yaw = math.radians(float(yaw_deg))
    speed = float(frame_yaml.get("ego_speed", 0.0))

    return {
        "position": [float(x), float(y)],
        "z": float(z),
        "roll": float(roll),
        "yaw": yaw,
        "pitch": float(pitch),
        "speed": speed,
        "velocity": [
            speed * math.cos(yaw),
            speed * math.sin(yaw),
        ],
    }


def build_lidar_pose(frame_yaml):
    lidar_pose = frame_yaml.get("lidar_pose")
    if lidar_pose is None:
        return None

    x, y, z, roll_deg, yaw_deg, pitch_deg = lidar_pose
    return {
        "position": [float(x), float(y)],
        "z": float(z),
        "roll": math.radians(float(roll_deg)),
        "yaw": math.radians(float(yaw_deg)),
        "pitch": math.radians(float(pitch_deg)),
    }


def build_objects(frame_yaml):
    objects = []
    vehicles = frame_yaml.get("vehicles", {}) or {}

    for obj_id, vehicle in vehicles.items():
        x, y, z = map(float, vehicle["location"])
        roll_deg, yaw_deg, pitch_deg = map(float, vehicle["angle"])
        speed = float(vehicle.get("speed", 0.0))
        yaw = math.radians(yaw_deg)

        extent = vehicle.get("extent")
        size = None
        if extent is not None:
            size = [
                2.0 * float(extent[0]),
                2.0 * float(extent[1]),
                2.0 * float(extent[2]),
            ]

        objects.append({
            "track_id": str(obj_id),
            "agent_class": "vehicle",
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "center": [x, y],
            "bbox": None,
            "heading": yaw,
            "velocity": [
                speed * math.cos(yaw),
                speed * math.sin(yaw),
            ],
            "state": {
                "z": z,
                "roll": math.radians(roll_deg),
                "yaw": yaw,
                "pitch": math.radians(pitch_deg),
                "speed": speed,
                "velocity": [
                    speed * math.cos(yaw),
                    speed * math.sin(yaw),
                ],
                "size": size,
            },
        })

    return objects


def build_frame(vehicle_dir, yaml_path, frame_index, fps, camera_sensors):
    frame_yaml = read_yaml(yaml_path)
    frame_stem = yaml_path.stem
    ego_state = build_ego_state(frame_yaml)
    lidar_pose = build_lidar_pose(frame_yaml)
    sensors_data = build_sensor_data(vehicle_dir, frame_stem, camera_sensors)
    sensors_data["ego_state"] = ego_state
    if lidar_pose is not None:
        sensors_data["lidar_pose"] = lidar_pose

    return {
        "frame": frame_stem,
        "timestamp": frame_index / fps,
        "ego_state": ego_state,
        "sensors_data": sensors_data,
        "map_data": None,
        "objects": build_objects(frame_yaml),
    }


def build_sample(scenario_id, agent_id, vehicle_dir, yaml_path, frame_index, fps, camera_sensors):
    frame = build_frame(vehicle_dir, yaml_path, frame_index, fps, camera_sensors)
    source_scene_id = f"{scenario_id}#{agent_id}"

    return {
        "sample_id": f"opv2v_{source_scene_id}_{frame['frame']}",
        "scenario_id": source_scene_id,
        "frame": frame["frame"],
        "timestamp": frame["timestamp"],
        "ego_state": frame["ego_state"],
        "sensors_data": frame["sensors_data"],
        "map_data": frame["map_data"],
        "metadata": {
            "source_scene_id": source_scene_id,
            "source_scenario_id": scenario_id,
            "source_agent_id": agent_id,
            "frame_index": frame_index,
        },
        "objects": frame["objects"],
    }


def convert_split(dataset_root, output_dir, split, fps=DEFAULT_FPS, camera_sensors=CAMERA_SENSORS):
    split_dir = Path(dataset_root).expanduser().resolve() / split
    if not split_dir.is_dir():
        print(f"[skip] Missing split: {split_dir}")
        return None

    samples = []

    for scenario_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        scenario_id = scenario_dir.name
        vehicle_dirs = sorted(path for path in scenario_dir.iterdir() if path.is_dir())

        for vehicle_dir in vehicle_dirs:
            agent_id = vehicle_dir.name
            yaml_files = sorted(vehicle_dir.glob("*.yaml"), key=numeric_sort_key)
            if not yaml_files:
                continue

            frame_samples = [
                build_sample(
                    scenario_id=scenario_id,
                    agent_id=agent_id,
                    vehicle_dir=vehicle_dir,
                    yaml_path=yaml_path,
                    frame_index=idx,
                    fps=fps,
                    camera_sensors=camera_sensors,
                )
                for idx, yaml_path in enumerate(yaml_files)
            ]
            samples.extend(frame_samples)

        print(f"[ok] {split}/{scenario_id}")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": "trajzoo_frames_v1",
        "dataset": "opv2v",
        "split": split,
        "fps": fps,
        "samples": samples,
    }

    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[saved] {output_path} ({len(samples)} samples)")
    return output_path


def build_args():
    parser = argparse.ArgumentParser(description="Convert raw OPV2V to TrajZoo pickle format.")
    parser.add_argument("dataset_root", type=str, help="Path containing OPV2V train/valid/test folders.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--camera_sensors", nargs="+", default=list(CAMERA_SENSORS))
    return parser.parse_args()


if __name__ == "__main__":
    args = build_args()
    for split_name in args.splits:
        convert_split(
            dataset_root=args.dataset_root,
            output_dir=DEFAULT_OUTPUT_DIR,
            split=split_name,
            fps=args.fps,
            camera_sensors=tuple(args.camera_sensors),
        )
