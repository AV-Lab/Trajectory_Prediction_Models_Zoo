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
    target. The converter maps raw classes to the canonical TrajZoo vocabulary
    and preserves each original class under object metadata.

Output conforms to `trajzoo_v1`: dataset -> scenarios -> scenes -> objects, with
kinematics under `state` for both ego and objects.
"""

import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.utils.categories import to_canonical


CAMERA_SENSORS = ("camera0", "camera1", "camera2", "camera3")
DEFAULT_FPS = 10.0
OUTPUT_DIR = Path(__file__).resolve().parent / "converted"
FORMAT = "trajzoo_v1"
DATASET_NAME = "opv2v"
SUPPORTED_SPLITS = ("train", "valid", "test")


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


def frame_id(frame_stem):
    """
    Parse the numeric OPV2V frame identifier used for temporal alignment.

    Args:
        frame_stem (str): Frame filename stem, such as `000042`.

    Returns:
        int: Numeric frame identifier.

    Raises:
        ValueError: If the frame stem is not numeric.
    """
    try:
        return int(frame_stem)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"OPV2V frame filename must have a numeric stem, got "
            f"{frame_stem!r}."
        ) from error


def rotation_matrix(roll_deg, yaw_deg, pitch_deg):
    """
    Build CARLA's local-to-world rotation from OPV2V angles in degrees.

    CARLA's left-handed axes give pitch and roll the opposite signs from
    a standard right-handed Euler matrix. This follows Transform::GetMatrix.

    Args:
        roll_deg (float): Roll angle in degrees.
        yaw_deg (float): Yaw angle in degrees.
        pitch_deg (float): Pitch angle in degrees.

    Returns:
        np.ndarray: Rotation matrix with shape [3, 3].
    """
    roll, yaw, pitch = map(
        math.radians,
        (float(roll_deg), float(yaw_deg), float(pitch_deg)),
    )
    cr, sr = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ],
        dtype=float,
    )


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
    location = np.asarray(vehicle["location"], dtype=float).reshape(3)
    roll_deg, yaw_deg, pitch_deg = map(float, vehicle["angle"])
    yaw = math.radians(yaw_deg)
    speed_mps = float(vehicle.get("speed", 0.0)) / 3.6

    bbox_center = location.copy()
    center_offset = vehicle.get("center")
    if center_offset is not None:
        center_offset = np.asarray(center_offset, dtype=float).reshape(3)
        # OPV2V stores the bounding-box center relative to the vehicle origin.
        # Rotate that local offset into the world frame and add it to the
        # vehicle pose.
        bbox_center += rotation_matrix(
            roll_deg,
            yaw_deg,
            pitch_deg,
        ) @ center_offset

    extent = vehicle.get("extent")
    bbox = None
    if extent is not None:
        extent = np.asarray(extent, dtype=float).reshape(3)
        if center_offset is None:
            bbox_center[2] += extent[2]
        # OPV2V extent is a half-size; double it for full length/width/height.
        bbox = [
            *bbox_center.tolist(),
            2.0 * extent[0],   # length
            2.0 * extent[1],   # width
            2.0 * extent[2],   # height
        ]

    raw_class = "vehicle"
    return {
        "track_id": str(obj_id),
        "agent_class": to_canonical(raw_class, DATASET_NAME),
        "target_agent": True,
        "use_as_context": True,
        "use_as_past": True,
        "state": {
            "center": bbox_center[:2].tolist(),
            "heading": yaw,
            "velocity": [
                speed_mps * math.cos(yaw),
                speed_mps * math.sin(yaw),
            ],
            "bbox": bbox,
        },
        "metadata": {
            "raw_class": raw_class,
        },
    }


def build_ego_state(frame_yaml):
    """Build the ego state from a CAV's own pose (`true_ego_pos`)."""
    ego_pos = frame_yaml.get("true_ego_pos")
    if ego_pos is None:
        return None
    x, y, z, _, yaw_deg, _ = ego_pos
    yaw = math.radians(float(yaw_deg))
    speed_mps = float(frame_yaml.get("ego_speed", 0.0)) / 3.6
    return {
        "state": {
            "center": [float(x), float(y)],
            "heading": yaw,
            "velocity": [
                speed_mps * math.cos(yaw),
                speed_mps * math.sin(yaw),
            ],
            "bbox": None,
        }
    }


def _matrix(value, shape):
    """
    Convert a raw calibration value into a finite matrix of the requested shape.

    Args:
        value: Raw nested or flattened matrix value.
        shape (tuple[int, int]): Required matrix shape.

    Returns:
        np.ndarray or None: Converted matrix, or None when unavailable/invalid.
    """
    if value is None:
        return None
    try:
        matrix = np.asarray(value, dtype=float).reshape(shape)
    except (TypeError, ValueError):
        return None
    return matrix if np.isfinite(matrix).all() else None


def _pose_matrix(values):
    """
    Build a 4x4 transform from [x, y, z, roll, yaw, pitch] in degrees.

    Args:
        values (Sequence[float] or None): Six-degree-of-freedom pose.

    Returns:
        np.ndarray or None: Homogeneous transform, or None for invalid input.
    """
    matrix = _matrix(values, (4, 4))
    if matrix is not None:
        return matrix
    if values is None or len(values) < 6:
        return None
    try:
        x, y, z, roll, yaw, pitch = [float(value) for value in values[:6]]
    except (TypeError, ValueError):
        return None
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation_matrix(roll, yaw, pitch)
    transform[:3, 3] = [x, y, z]
    return transform


def build_sensors_data(cav_dir, frame_stem, camera_sensors, frame_yaml):
    """
    Build ordered sensor paths and available OPV2V calibration matrices.

    Args:
        cav_dir (Path): Directory containing one CAV's frame files.
        frame_stem (str): Current frame file stem.
        camera_sensors (Sequence[str]): Camera names in canonical list order.
        frame_yaml (dict): Parsed OPV2V frame metadata.

    Returns:
        dict: Canonical sensor paths and calibration payload.
    """
    images = [
        str(cav_dir / f"{frame_stem}_{camera}.png")
        for camera in camera_sensors
    ]
    lidar_to_world = _pose_matrix(frame_yaml.get("lidar_pose"))
    camera_to_lidar = []
    camera_intrinsics = []
    for camera in camera_sensors:
        camera_data = frame_yaml.get(camera) or {}
        camera_to_lidar.append(
            None
            if (matrix := _matrix(camera_data.get("extrinsic"), (4, 4))) is None
            else matrix.tolist()
        )
        camera_intrinsics.append(
            None
            if (matrix := _matrix(camera_data.get("intrinsic"), (3, 3))) is None
            else matrix.tolist()
        )

    has_calibration = (
        lidar_to_world is not None
        or any(matrix is not None for matrix in camera_to_lidar)
        or any(matrix is not None for matrix in camera_intrinsics)
    )
    return {
        "images": images,
        "lidar": str(cav_dir / f"{frame_stem}.pcd"),
        "calibration": (
            {
                "lidar_to_world": (
                    lidar_to_world.tolist() if lidar_to_world is not None else None
                ),
                "camera_to_lidar": camera_to_lidar,
                "camera_intrinsics": camera_intrinsics,
            }
            if has_calibration
            else None
        ),
    }


def cav_frames(cav_dir):
    """Map frame_stem -> yaml path for one CAV directory (numerically ordered)."""
    yaml_files = sorted(cav_dir.glob("*.yaml"), key=numeric_sort_key)
    return {path.stem: path for path in yaml_files}


def convert_scenario(scenario_dir, camera_sensors, fps, deduplicate=True):
    """
    Convert one raw OPV2V scenario into one trajzoo_v1 scenario per CAV.

    When deduplication is enabled, objects are deduplicated across CAVs per
    frame (in CAV order): a later CAV omits, in each frame, any object id
    already emitted by an earlier CAV in that same frame.

    Args:
        scenario_dir (Path): The raw scenario directory (contains CAV folders).
        camera_sensors (tuple[str]): Camera channel names.
        fps (float): Frequency represented by consecutive converted scenes.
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
        frame_stems = sorted(
            frame_map,
            key=lambda stem: numeric_sort_key(Path(stem)),
        )
        if not frame_stems:
            continue
        first_frame_id = frame_id(frame_stems[0])
        scenes = []
        for frame_stem in frame_stems:
            current_frame_id = frame_id(frame_stem)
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
                "timestamp_seconds": (
                    current_frame_id - first_frame_id
                ) / float(fps),
                "ego_state": build_ego_state(frame_yaml),
                "sensors_data": build_sensors_data(cav_dir, frame_stem, camera_sensors, frame_yaml),
                "map_data": None,
                "metadata": {"frame_id": current_frame_id},
                "objects": objects,
            })

        if scenes:
            scenarios.append({"scenario_id": f"{scenario_dir.name}#{cav_dir.name}", "scenes": scenes})
    return scenarios


def convert_split(dataset_root, split, fps=DEFAULT_FPS, camera_sensors=CAMERA_SENSORS):
    """Convert one OPV2V split to a `trajzoo_v1` pickle."""
    split_dir = Path(dataset_root).expanduser().resolve() / split
    if not split_dir.is_dir():
        print(f"[skip] Missing split: {split_dir}")
        return None

    scenarios = []
    deduplicate = split == "train"
    for scenario_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        for scenario in convert_scenario(
            scenario_dir,
            camera_sensors,
            fps,
            deduplicate=deduplicate,
        ):
            scenarios.append(scenario)
            print(f"[ok] {split}/{scenario['scenario_id']} ({len(scenario['scenes'])} scenes)")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{split}.pkl"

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
    parser = argparse.ArgumentParser(description="Convert raw OPV2V to the TrajZoo trajzoo_v1 format.")
    parser.add_argument(
        "dataset_root",
        type=str,
        help="Path containing OPV2V train/validate/test folders.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SUPPORTED_SPLITS,
        default=list(SUPPORTED_SPLITS),
    )
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--camera_sensors", nargs="+", default=list(CAMERA_SENSORS))
    return parser.parse_args()


if __name__ == "__main__":
    args = build_args()
    for split_name in args.splits:
        convert_split(
            dataset_root=args.dataset_root,
            split=split_name,
            fps=args.fps,
            camera_sensors=tuple(args.camera_sensors),
        )
