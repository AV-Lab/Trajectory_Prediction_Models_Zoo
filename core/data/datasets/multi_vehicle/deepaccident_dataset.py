#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Read raw DeepAccident scenes without an intermediate converted split.

Each physical recording groups all observer agents before selecting sources or
windowing. Its observer scenarios retain the historical converter's world
positions, headings, velocities, sensor calibration, and training-only per-frame
deduplication. The dataset builds windows directly from its native scenes and
applies common-coordinate repairs before forming those windows.

Source discovery locates observer annotation directories; sensor payloads
are never loaded by this reader.
"""

import math
import pickle
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..base_dataset import BaseDataset
from core.data.coordinates import configure_coordinates, to_common_scene
from core.utils.categories import to_canonical


AGENTS = ("ego_vehicle", "ego_vehicle_behind", "other_vehicle", "other_vehicle_behind")
CAMERA_SENSORS = (
    "Camera_FrontLeft", "Camera_Front", "Camera_FrontRight",
    "Camera_BackLeft", "Camera_Back", "Camera_BackRight",
)
LIDAR_SENSOR = "lidar01"
DEFAULT_FPS = 10.0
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



class DeepAccidentDataset(BaseDataset):
    """Native DeepAccident reader with observer-aware physical source groups.

    Raw layout is ``root/<split>/.../<agent>/label/<recording>/*.txt``.
    Optional calibration is read from the matching
    ``<agent>/calib/<recording>/*.pkl`` directory. Images and LiDAR remain paths
    in the returned sensor metadata.
    """

    DATASET_NAME = DATASET_NAME
    SOURCE_PROFILE = "deepaccident"
    NATIVE_FPS = DEFAULT_FPS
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
        agents=AGENTS,
        **kwargs,
    ):
        """Reserve physical recordings, then index eligible native windows."""
        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        self.dataset_name = self.DATASET_NAME
        self.agents = None if agents is None else tuple(agents)
        fixed_fps = float(self.NATIVE_FPS)
        if native_fps is not None and not math.isclose(float(native_fps), fixed_fps):
            raise ValueError(f"DeepAccident native_fps is fixed at {fixed_fps}.")
        if sample_fps is not None and not math.isclose(float(sample_fps), fixed_fps):
            raise ValueError(
                "DeepAccident does not yet resample native scenes; "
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
            raise ValueError("DeepAccident source IDs must be unique.")
        sources = self.select_sources(
            sources,
            identifiers,
            group_ids=[source["group_id"] for source in sources],
        )
        sources = self.select_fraction(sources)
        # Exported samples use observer scenario IDs rather than source IDs.
        self.source_group_ids = {}
        self._sources = {source["source_id"]: source for source in sources}
        self._recording_cache = OrderedDict()
        self.samples = self._build_index(sources)

    def _discover_sources(self):
        """Find physical recordings and their observer annotation directories."""
        split_dir = self.root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing DeepAccident split: {split_dir}")
        scenario_map = discover_scenarios(split_dir, self.agents)
        sources = []
        for scenario_id in sorted(scenario_map):
            sources.append({
                "source_id": scenario_id,
                "group_id": safe_id(scenario_id),
                "agent_map": scenario_map[scenario_id],
            })
        return sources

    def _read_source(self, source):
        """Read all observers together, retaining training deduplication order."""
        return convert_scenario(
            source["source_id"],
            source["agent_map"],
            self.native_fps,
            deduplicate=self.split == "train",
        )

    @staticmethod
    def _index_scene_objects(scenario_id, scenes):
        """Check native timelines/kinematics and index stable object IDs."""
        scene_ids = set()
        previous_timestamp = None
        indexed = []
        for scene in scenes:
            scene_id = scene["scene_id"]
            if scene_id in scene_ids:
                raise ValueError(
                    f"Duplicate DeepAccident scene ID {scene_id!r} in {scenario_id!r}."
                )
            scene_ids.add(scene_id)
            timestamp = float(scene["timestamp_seconds"])
            if not math.isfinite(timestamp) or (
                previous_timestamp is not None and timestamp <= previous_timestamp
            ):
                raise ValueError(
                    f"DeepAccident timestamps must be finite and increasing in {scenario_id!r}."
                )
            previous_timestamp = timestamp
            objects = {obj["track_id"]: obj for obj in scene["objects"]}
            if len(objects) != len(scene["objects"]):
                raise ValueError(
                    f"Duplicate DeepAccident track ID in {scenario_id!r}, scene {scene_id!r}."
                )
            states = [obj["state"] for obj in scene["objects"]]
            if scene["ego_state"] is not None:
                states.append(scene["ego_state"]["state"])
            for state in states:
                for field in ("center", "velocity", "bbox"):
                    values = state.get(field)
                    if values is not None and not all(math.isfinite(value) for value in values):
                        raise ValueError(
                            f"Nonfinite DeepAccident {field} in {scenario_id!r}, scene {scene_id!r}."
                        )
                heading = state.get("heading")
                if heading is not None and not math.isfinite(heading):
                    raise ValueError(
                        f"Nonfinite DeepAccident heading in {scenario_id!r}, scene {scene_id!r}."
                    )
            indexed.append(objects)
        return indexed

    def _load_source(self, source_id):
        """Reuse all observer scenes from one bounded physical-recording cache."""
        if source_id in self._recording_cache:
            self._recording_cache.move_to_end(source_id)
            return self._recording_cache[source_id]
        source = self._sources[source_id]
        views = {}
        for scenario in self._read_source(source):
            scenario_id = scenario["scenario_id"]
            if scenario_id in views:
                raise ValueError(f"Duplicate DeepAccident observer scenario ID {scenario_id!r}.")
            scenes = scenario["scenes"]
            if self.common_coordinates:
                scenes = [to_common_scene(scene, self.SOURCE_PROFILE) for scene in scenes]
            objects = self._index_scene_objects(scenario_id, scenes)
            views[scenario_id] = (scenario, scenes, objects)
            self.source_group_ids[scenario_id] = source["group_id"]
        self._recording_cache[source_id] = views
        while len(self._recording_cache) > self.recording_cache_size:
            self._recording_cache.popitem(last=False)
        return views

    def _build_index(self, sources):
        """Parse selected labels once to retain only eligible window references."""
        samples = []
        seen_scenarios = set()
        scenario_count = 0
        for source in sources:
            source_id = source["source_id"]
            for scenario_id, (scenario, scenes, objects) in self._load_source(source_id).items():
                if scenario_id in seen_scenarios:
                    raise ValueError(f"Duplicate DeepAccident scenario ID {scenario_id!r}.")
                seen_scenarios.add(scenario_id)
                references = []
                for current_index in self.current_scene_indices(len(scenes)):
                    sample = self._build_sample(scenario, scenes, objects, current_index)
                    if sample is not None:
                        references.append({
                            "source_id": source_id,
                            "scenario_id": scenario_id,
                            "scene_id": sample["scene_id"],
                            "sample_id": sample["sample_id"],
                            "current_index": current_index,
                        })
                if references:
                    samples.extend(references)
                    scenario_count += 1
                    if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                        return samples
        return samples

    def _build_sample(self, scenario, scenes, scene_objects_by_track, current_index):
        """Build a native prediction sample with the current state separate."""
        past_indices = self.past_scene_indices(current_index)
        future_indices = self.future_scene_indices(len(scenes), current_index)
        if past_indices is None or future_indices is None:
            return None
        current_scene = scenes[current_index]
        objects = []
        for obj in current_scene["objects"]:
            built = self._build_object(
                scene_objects_by_track,
                obj["track_id"],
                past_indices,
                current_index,
                future_indices,
            )
            if built is not None:
                objects.append(built)
        if not objects:
            return None
        return {
            "sample_id": f"{self.dataset_name}_{self.split}_"
                         f"{scenario['scenario_id']}_{current_scene['scene_id']}",
            "scenario_id": scenario["scenario_id"],
            "scene_id": current_scene["scene_id"],
            "ego_state": current_scene["ego_state"],
            "sensors_data": current_scene["sensors_data"],
            "map_data": current_scene["map_data"] if self.load_map else None,
            "metadata": {
                "dataset": self.dataset_name,
                "timestamp_seconds": current_scene["timestamp_seconds"],
                **(current_scene["metadata"] or {}),
            },
            "objects": objects,
        }

    def _build_object(self, scene_objects_by_track, track_id, past_indices, current_index, future_indices):
        """Keep a track's consecutive past suffix and consecutive future prefix."""
        past = self.consecutive_agent_past_indices(
            past_indices, lambda index: track_id in scene_objects_by_track[index],
        )
        if past is None:
            return None
        future = self.consecutive_agent_future_indices(
            future_indices, lambda index: track_id in scene_objects_by_track[index],
        )
        if len(future) < self.required_pred_len:
            return None
        current = scene_objects_by_track[current_index][track_id]
        past_states = [scene_objects_by_track[index][track_id]["state"] for index in past]
        future_states = [scene_objects_by_track[index][track_id]["state"] for index in future]
        state = current["state"]
        return {
            "track_id": current["track_id"],
            "agent_class": current["agent_class"],
            "target_agent": current["target_agent"],
            "use_as_context": current["use_as_context"],
            "use_as_past": current["use_as_past"],
            "past_traj": [item["center"] for item in past_states],
            "past_heading": [item.get("heading") for item in past_states],
            "past_velocity": [item.get("velocity") for item in past_states],
            "current_state": {
                "center": state["center"],
                "heading": state.get("heading"),
                "velocity": state.get("velocity"),
                "bbox": state.get("bbox"),
            },
            "future_traj": [item["center"] for item in future_states],
            "future_heading": [item.get("heading") for item in future_states],
            "future_velocity": [item.get("velocity") for item in future_states],
            "metadata": dict(current["metadata"]),
        }

    def __getitem__(self, index):
        """Materialize one indexed native window, loading its recording as needed."""
        reference = self.samples[int(index)]
        scenario, scenes, objects = self._load_source(reference["source_id"])[reference["scenario_id"]]
        sample = self._build_sample(scenario, scenes, objects, reference["current_index"])
        if sample is None:
            raise RuntimeError("An indexed DeepAccident trajectory window is no longer available.")
        return sample
