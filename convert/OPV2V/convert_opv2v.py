#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Convert raw OPV2V into the nested TrajZoo `trajzoo_v1` format.

OPV2V is a multi-vehicle (V2V) dataset: each raw scenario is recorded from
several connected autonomous vehicles (CAVs), each stored as its own folder of
per-frame YAML files. Each CAV has its OWN ego pose and its OWN sensors, so each
CAV becomes its OWN TrajZoo scenario:

    <scenario>#<cav1>, <scenario>#<cav2>, ...

Because all CAVs share a global coordinate frame and a global object id space,
they observe largely the SAME physical agents. For training only, objects are
DEDUPLICATED across CAVs PER FRAME, in CAV order:

  * <scenario>#<cav1> contains ALL objects cav1 observes in each frame.
  * <scenario>#<cav2> contains, in each frame, ONLY objects not already covered
    by an earlier CAV in that SAME frame.
  * ...and so on for further CAVs.

Dedup is per-frame (not global), so an agent that cav1 sees only briefly is
still emitted by cav2 in the frames where cav1 did not cover it. Validation and
test keep every CAV's observed objects for faithful exploration/evaluation.

    Each CAV scenario keeps its own ego (from `true_ego_pos`) and its own sensor
    metadata (cameras + lidar path + lidar pose). Every agent is emitted as a
    target. Raw classes are passed through as-is; the dataset maps them to the
    canonical vocabulary at read time.

Output conforms to `trajzoo_v1`: dataset -> scenarios -> scenes -> objects, with
kinematics under `state` for both ego and objects.
"""

import argparse
import math
import pickle
from pathlib import Path

import yaml


CAMERA_SENSORS = ("camera0", "camera1", "camera2", "camera3")
DEFAULT_FPS = 10.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "converted"
FORMAT = "trajzoo_v1"
DATASET_NAME = "opv2v"


def read_yaml(path):
    """Read an OPV2V frame YAML, falling back to the unsafe loader if needed."""
    with open(path, "r") as f:
        try:
            return yaml.safe_load(f) or {}
        except yaml.constructor.ConstructorError:
            pass
    with open(path, "r") as f:
        return yaml.load(f, Loader=yaml.UnsafeLoader) or {}


def numeric_sort_key(path):
    """Sort key that orders frame files numerically by stem when possible."""
    try:
        return 0, int(path.stem)
    except ValueError:
        return 1, path.stem


def build_object(obj_id, vehicle):
    """
    Build one trajzoo_v1 object from an OPV2V vehicle entry.

    Args:
        obj_id (str): The global object id.
        vehicle (dict): The OPV2V vehicle record ("location", "angle", "speed",
            "extent").

    Returns:
        dict: A trajzoo_v1 object with kinematics under `state`.
    """
    x, y, z = map(float, vehicle["location"])
    _, yaw_deg, _ = map(float, vehicle["angle"])
    yaw = math.radians(yaw_deg)
    speed = float(vehicle.get("speed", 0.0))

    extent = vehicle.get("extent")
    bbox = None
    z_center = z
    if extent is not None:
        z_center = z + float(extent[2])
        # OPV2V extent is a half-size; double it for full length/width/height.
        bbox = [
            x, y, z_center,
            2.0 * float(extent[0]),   # length
            2.0 * float(extent[1]),   # width
            2.0 * float(extent[2]),   # height
        ]

    return {
        "track_id": str(obj_id),
        "agent_class": "vehicle",     # OPV2V agents are vehicles (raw label)
        "target_agent": True,
        "use_as_context": True,
        "use_as_past": True,
        "state": {
            "center": [x, y],
            "heading": yaw,
            "velocity": [speed * math.cos(yaw), speed * math.sin(yaw)],
            "bbox": bbox,
            "z": z_center,
        },
    }


def build_ego_state(frame_yaml):
    """Build the ego state from a CAV's own pose (`true_ego_pos`)."""
    ego_pos = frame_yaml.get("true_ego_pos")
    if ego_pos is None:
        return None
    x, y, z, _, yaw_deg, _ = ego_pos
    yaw = math.radians(float(yaw_deg))
    speed = float(frame_yaml.get("ego_speed", 0.0))
    return {
        "state": {
            "center": [float(x), float(y)],
            "heading": yaw,
            "velocity": [speed * math.cos(yaw), speed * math.sin(yaw)],
            "z": float(z),
        }
    }


def build_sensors_data(cav_dir, frame_stem, camera_sensors, frame_yaml):
    """Build the sensor metadata (cameras + lidar path/pose) for one CAV frame."""
    images = {camera: str(cav_dir / f"{frame_stem}_{camera}.png") for camera in camera_sensors}
    return {
        "images": images,
        "lidar": str(cav_dir / f"{frame_stem}.pcd"),
        "lidar_pose": frame_yaml.get("lidar_pose"),
    }


def cav_frames(cav_dir):
    """Map frame_stem -> yaml path for one CAV directory (numerically ordered)."""
    yaml_files = sorted(cav_dir.glob("*.yaml"), key=numeric_sort_key)
    return {path.stem: path for path in yaml_files}


def convert_scenario(scenario_dir, camera_sensors, deduplicate=True):
    """
    Convert one raw OPV2V scenario into one trajzoo_v1 scenario per CAV.

    When deduplication is enabled, objects are deduplicated across CAVs per
    frame (in CAV order): a later CAV omits, in each frame, any object id
    already emitted by an earlier CAV in that same frame.

    Args:
        scenario_dir (Path): The raw scenario directory (contains CAV folders).
        camera_sensors (tuple[str]): Camera channel names.
        deduplicate (bool): If True, deduplicate cross-CAV objects per frame.

    Returns:
        list[dict]: One trajzoo_v1 scenario per CAV.
    """
    cav_dirs = sorted(path for path in scenario_dir.iterdir() if path.is_dir())
    if not cav_dirs:
        return []

    frames_by_cav = [cav_frames(cav_dir) for cav_dir in cav_dirs]

    # Track, per frame stem, which object ids earlier CAVs already emitted.
    covered_ids_by_frame = {}

    scenarios = []
    for cav_dir, frame_map in zip(cav_dirs, frames_by_cav):
        scenes = []
        for scene_index, frame_stem in enumerate(sorted(frame_map, key=lambda s: numeric_sort_key(Path(s)))):
            frame_yaml = read_yaml(frame_map[frame_stem])
            covered = covered_ids_by_frame.setdefault(frame_stem, set())

            objects = []
            vehicles = frame_yaml.get("vehicles", {}) or {}
            for obj_id, vehicle in vehicles.items():
                key = str(obj_id)
                if deduplicate and key in covered:
                    continue  # already covered by an earlier CAV in this frame
                if deduplicate:
                    covered.add(key)
                objects.append(build_object(obj_id, vehicle))

            scenes.append({
                "scene_id": str(frame_stem),
                "ego_state": build_ego_state(frame_yaml),
                "sensors_data": build_sensors_data(cav_dir, frame_stem, camera_sensors, frame_yaml),
                "map_data": None,
                "metadata": {"scene_index": scene_index},
                "objects": objects,
            })

        if scenes:
            scenarios.append({"scenario_id": f"{scenario_dir.name}#{cav_dir.name}", "scenes": scenes})
    return scenarios


def convert_split(dataset_root, output_dir, split, fps=DEFAULT_FPS, camera_sensors=CAMERA_SENSORS):
    """Convert one OPV2V split to a `trajzoo_v1` pickle."""
    split_dir = Path(dataset_root).expanduser().resolve() / split
    if not split_dir.is_dir():
        print(f"[skip] Missing split: {split_dir}")
        return None

    scenarios = []
    deduplicate = split == "train"
    for scenario_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        for scenario in convert_scenario(scenario_dir, camera_sensors, deduplicate=deduplicate):
            scenarios.append(scenario)
            print(f"[ok] {split}/{scenario['scenario_id']} ({len(scenario['scenes'])} scenes)")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.pkl"

    data = {
        "format": FORMAT,
        "dataset": DATASET_NAME,
        "split": split,
        "fps": fps,
        "scenarios": scenarios,
    }
    with open(output_path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[saved] {output_path} ({len(scenarios)} scenarios)")
    return output_path


def build_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Convert raw OPV2V to the TrajZoo trajzoo_v1 format.")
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
