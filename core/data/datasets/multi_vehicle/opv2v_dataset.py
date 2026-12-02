#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Read native OPV2V annotations into canonical trajectory scenes.

Each physical recording contains one YAML sequence per connected autonomous
vehicle (CAV). A recording is selected as a whole before its CAV views are
parsed, so training deduplication always considers every observer in the same
recording. Parsing and trajectory-window construction stay in this module.
"""

from collections import OrderedDict
import math
from pathlib import Path

import numpy as np
import yaml

from core.data.coordinates import configure_coordinates, to_common_scene
from core.utils.categories import to_canonical
from ..base_dataset import BaseDataset


CAMERA_SENSORS = ("camera0", "camera1", "camera2", "camera3")
DEFAULT_FPS = 10.0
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


class OPV2VDataset(BaseDataset):
    """Load OPV2V's native split/scenario/CAV YAML recordings.

    One physical scenario is one source group. Each CAV retains its own ego,
    sensors, and scenario ID; training removes duplicate object observations
    across all CAVs per frame. Native CARLA coordinates remain unchanged unless
    ``common_coordinates`` is enabled. Physical recordings are cached while
    the sample index stores only references to eligible windows.
    """

    DATASET_NAME = DATASET_NAME
    NATIVE_FPS = DEFAULT_FPS
    SOURCE_PROFILE = "opv2v"
    coordinate_frame = "world"
    coordinate_units = "meters"

    def __init__(
        self,
        root,
        split,
        obs_len,
        pred_len,
        native_fps,
        sample_fps,
        max_scenarios,
        load_map,
        common_coordinates=False,
        recording_cache_size=1,
        recording_ids=None,
        discover_only=False,
        camera_sensors=CAMERA_SENSORS,
        **kwargs,
    ):
        """Select physical sources, then index native OPV2V scene windows."""
        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        self.dataset_name = self.DATASET_NAME
        self.camera_sensors = tuple(camera_sensors)
        fixed_fps = float(self.NATIVE_FPS)
        if native_fps is not None and not math.isclose(float(native_fps), fixed_fps):
            raise ValueError(
                f"{self.dataset_name} native_fps is fixed at {fixed_fps}."
            )
        if sample_fps is not None and not math.isclose(float(sample_fps), fixed_fps):
            raise ValueError(
                f"{self.dataset_name} does not yet resample native scenes; "
                f"sample_fps must be null or {fixed_fps}."
            )
        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=fixed_fps,
            sample_fps=fixed_fps,
            recording_ids=recording_ids,
            discover_only=discover_only,
            **kwargs,
        )
        self.max_scenarios = None if max_scenarios is None else int(max_scenarios)
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive when provided.")
        self.load_map = bool(load_map)
        self.recording_cache_size = int(recording_cache_size)
        if self.recording_cache_size < 1:
            raise ValueError("recording_cache_size must be positive.")
        self._source_coordinate_profile = self.SOURCE_PROFILE
        configure_coordinates(self, common_coordinates, self.SOURCE_PROFILE)

        sources = self._discover_sources()
        identifiers = [source["source_id"] for source in sources]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Native source IDs must be unique.")
        sources = self.select_sources(
            sources,
            identifiers,
            group_ids=[source["group_id"] for source in sources],
        )
        sources = self.select_fraction(sources)
        self.source_group_ids = {}
        self._sources = {source["source_id"]: source for source in sources}
        self._recording_cache = OrderedDict()
        self.samples = self._build_index(sources)

    def _discover_sources(self):
        """List physical recordings with YAML annotations."""
        if self.split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported OPV2V split {self.split!r}; "
                f"expected one of {SUPPORTED_SPLITS}."
            )
        split_dir = self.root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"OPV2V split directory does not exist: {split_dir}")

        sources = []
        for scenario_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            if not any(
                any(cav_dir.glob("*.yaml"))
                for cav_dir in scenario_dir.iterdir()
                if cav_dir.is_dir()
            ):
                continue
            sources.append({
                "source_id": scenario_dir.name,
                "group_id": scenario_dir.name,
                "scenario_dir": scenario_dir,
            })
        return sources

    def _read_source(self, source):
        """Parse every observer together, preserving legacy native scene values."""
        return convert_scenario(
            source["scenario_dir"],
            self.camera_sensors,
            self.native_fps,
            deduplicate=self.split == "train",
        )

    @staticmethod
    def _check_native_scenes(scenario):
        """Reject ambiguous frame order or invalid numeric annotation states."""
        scene_ids = set()
        previous_time = None
        for scene in scenario["scenes"]:
            scene_id = scene["scene_id"]
            if scene_id in scene_ids:
                raise ValueError(
                    f"Duplicate scene_id {scene_id!r} in scenario "
                    f"{scenario['scenario_id']!r}."
                )
            scene_ids.add(scene_id)
            timestamp = scene["timestamp_seconds"]
            if not math.isfinite(timestamp):
                raise ValueError("OPV2V timestamps must be finite.")
            if previous_time is not None and timestamp <= previous_time:
                raise ValueError(
                    f"Scenes in scenario {scenario['scenario_id']!r} must have "
                    "strictly increasing timestamp_seconds values."
                )
            previous_time = timestamp
            track_ids = [obj["track_id"] for obj in scene["objects"]]
            if len(track_ids) != len(set(track_ids)):
                raise ValueError(f"Duplicate track_id in OPV2V scene {scene_id!r}.")
            states = [obj["state"] for obj in scene["objects"]]
            if scene["ego_state"] is not None:
                states.append(scene["ego_state"]["state"])
            for state in states:
                for field, values in state.items():
                    if values is not None and not np.isfinite(values).all():
                        raise ValueError(
                            f"OPV2V {field} must be finite in scene {scene_id!r}."
                        )

    def _common_timeline_scenes(self, scenes):
        """Repair only the historical 20 Hz-counter/10 Hz-time signature."""
        if len(scenes) < 2 or not math.isclose(self.native_fps, 10.0):
            return scenes
        frame_ids = [(scene.get("metadata") or {}).get("frame_id") for scene in scenes]
        if any(type(value) is not int or value % 2 for value in frame_ids):
            return scenes
        if any(right - left < 2 for left, right in zip(frame_ids, frame_ids[1:])):
            return scenes
        first_frame = frame_ids[0]
        if not all(math.isclose(
            float(scene["timestamp_seconds"]), (frame - first_frame) / 10.0,
            rel_tol=1e-6, abs_tol=1e-9,
        ) for scene, frame in zip(scenes, frame_ids)):
            return scenes
        return [{
            **scene,
            "timestamp_seconds": (frame - first_frame) / 20.0,
            "metadata": {
                **scene["metadata"],
                "source_timestamp_seconds": scene["timestamp_seconds"],
                "timestamp_correction": "opv2v_20hz_counter_v1",
            },
        } for scene, frame in zip(scenes, frame_ids)]

    def _load_source(self, source_id):
        """Cache all CAV views together so training dedup sees every observer."""
        if source_id in self._recording_cache:
            self._recording_cache.move_to_end(source_id)
            return self._recording_cache[source_id]
        source = self._sources[source_id]
        views = {}
        for scenario in self._read_source(source):
            self._check_native_scenes(scenario)
            scenario_id = scenario["scenario_id"]
            if scenario_id in views:
                raise ValueError(f"Duplicate observer scenario ID {scenario_id!r}.")
            scenes = scenario["scenes"]
            if self.common_coordinates:
                scenes = self._common_timeline_scenes(scenes)
                scenes = [to_common_scene(scene, self.SOURCE_PROFILE) for scene in scenes]
            objects = [
                {obj["track_id"]: obj for obj in scene["objects"]}
                for scene in scenes
            ]
            views[scenario_id] = (scenario, scenes, objects)
            self.source_group_ids[scenario_id] = source["group_id"]
        self._recording_cache[source_id] = views
        while len(self._recording_cache) > self.recording_cache_size:
            self._recording_cache.popitem(last=False)
        return views

    def _build_index(self, sources):
        """Retain lightweight window references, discarding temporary samples."""
        references, seen = [], set()
        scenario_count = 0
        for source in sources:
            source_id = source["source_id"]
            for scenario_id, (scenario, scenes, objects) in self._load_source(source_id).items():
                if scenario_id in seen:
                    raise ValueError(f"Duplicate scenario ID {scenario_id!r}.")
                seen.add(scenario_id)
                scenario_references = []
                for current_index in self.current_scene_indices(len(scenes)):
                    sample = self._build_sample(scenario, scenes, objects, current_index)
                    if sample is not None:
                        scenario_references.append({
                            "source_id": source_id,
                            "scenario_id": scenario_id,
                            "scene_id": sample["scene_id"],
                            "sample_id": sample["sample_id"],
                            "current_index": current_index,
                        })
                if scenario_references:
                    references.extend(scenario_references)
                    scenario_count += 1
                    if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                        return references
        return references

    def _build_sample(self, scenario, scenes, objects_by_track, current_index):
        """Assemble one canonical window using each object's consecutive track."""
        past_indices = self.past_scene_indices(current_index)
        future_indices = self.future_scene_indices(len(scenes), current_index)
        if future_indices is None:
            return None
        scene = scenes[current_index]
        objects = []
        for obj in scene["objects"]:
            window = self._build_object(
                objects_by_track, obj["track_id"], past_indices,
                current_index, future_indices,
            )
            if window is not None:
                objects.append(window)
        if not objects:
            return None
        return {
            "sample_id": f"{self.dataset_name}_{self.split}_"
                         f"{scenario['scenario_id']}_{scene['scene_id']}",
            "scenario_id": scenario["scenario_id"],
            "scene_id": scene["scene_id"],
            "ego_state": scene["ego_state"],
            "sensors_data": scene.get("sensors_data"),
            "map_data": scene["map_data"] if self.load_map else None,
            "metadata": {
                "dataset": self.dataset_name,
                "timestamp_seconds": scene["timestamp_seconds"],
                **(scene["metadata"] or {}),
            },
            "objects": objects,
        }

    def _build_object(self, objects_by_track, track_id, past_indices,
                      current_index, future_indices):
        """Keep the consecutive past suffix and future prefix for one agent."""
        current_objects = objects_by_track[current_index]
        if track_id not in current_objects:
            return None
        kept_past = self.consecutive_agent_past_indices(
            past_indices, lambda index: track_id in objects_by_track[index],
        )
        if kept_past is None:
            return None
        kept_future = self.consecutive_agent_future_indices(
            future_indices, lambda index: track_id in objects_by_track[index],
        )
        if len(kept_future) < self.required_pred_len:
            return None
        current = current_objects[track_id]
        past = [objects_by_track[index][track_id]["state"] for index in kept_past]
        future = [objects_by_track[index][track_id]["state"] for index in kept_future]
        state = current["state"]
        return {
            "track_id": current["track_id"],
            "agent_class": current["agent_class"],
            "target_agent": current["target_agent"],
            "use_as_context": current["use_as_context"],
            "use_as_past": current["use_as_past"],
            "past_traj": [value["center"] for value in past],
            "past_heading": [value.get("heading") for value in past],
            "past_velocity": [value.get("velocity") for value in past],
            "current_state": {
                "center": state["center"],
                "heading": state.get("heading"),
                "velocity": state.get("velocity"),
                "bbox": state.get("bbox"),
            },
            "future_traj": [value["center"] for value in future],
            "future_heading": [value.get("heading") for value in future],
            "future_velocity": [value.get("velocity") for value in future],
            "metadata": dict(current["metadata"]),
        }

    def __getitem__(self, index):
        """Resolve a sample reference through the bounded recording cache."""
        reference = self.samples[int(index)]
        views = self._load_source(reference["source_id"])
        scenario, scenes, objects = views[reference["scenario_id"]]
        sample = self._build_sample(
            scenario, scenes, objects, reference["current_index"],
        )
        if sample is None:
            raise RuntimeError("Indexed native sample no longer has eligible objects.")
        return sample
