#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import os
import struct
from collections import OrderedDict
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from .categories import to_canonical


DATASET_NAME = "waymo"
DEFAULT_FPS = 10.0
DEFAULT_SCENARIO_CACHE_SIZE = 8
WAYMO_PROTO_INSTALL_COMMAND = "python -m pip install --no-deps waymo-open-dataset-tf-2-12-0"

# Split -> raw layout. sequence_len is the number of scenes (timesteps) per
# scenario and is fixed by the dataset, but windowing still reads the actual
# per-scenario step count so shorter/variable scenarios are handled safely.
SPLIT_INFO = {
    "train": {"dir": "scenario/training_20s", "pattern": "training_20s.tfrecord-*", "has_future": True},
    "training": {"dir": "training", "pattern": "training.tfrecord-*", "has_future": True},
    "training_20s": {"dir": "scenario/training_20s", "pattern": "training_20s.tfrecord-*", "has_future": True},
    "val": {"dir": "scenario/validation", "pattern": "validation.tfrecord-*", "has_future": True},
    "valid": {"dir": "scenario/validation", "pattern": "validation.tfrecord-*", "has_future": True},
    "validation": {"dir": "scenario/validation", "pattern": "validation.tfrecord-*", "has_future": True},
    "test": {"dir": "scenario/testing", "pattern": "testing.tfrecord-*", "has_future": False},
    "testing": {"dir": "scenario/testing", "pattern": "testing.tfrecord-*", "has_future": False},
}
TRAIN_TARGET_FALLBACK_SPLITS = {"train", "training", "training_20s"}


def load_scenario_pb2():
    """
    Import the Waymo scenario protobuf module.

    Args:
        None

    Returns:
        module: waymo_open_dataset.protos.scenario_pb2.

    Raises:
        ImportError: If the Waymo Open Dataset protobufs are not installed.
    """
    try:
        from waymo_open_dataset.protos import scenario_pb2
    except ImportError as exc:
        raise ImportError(
            "WaymoMotionDataset requires the official Waymo Open Dataset protobufs. "
            f"Install them with:\n  {WAYMO_PROTO_INSTALL_COMMAND}"
        ) from exc
    return scenario_pb2


def iter_tfrecord_offsets(path):
    """
    Yield the byte offset of every record in a TFRecord file.

    This lets scenarios be indexed and read individually (random access) without
    a full TensorFlow input pipeline.

    Args:
        path (str or Path): Path to the TFRecord shard.

    Yields:
        int: Byte offset of each record's start.

    Raises:
        ValueError: If a record header is truncated.
    """
    path = Path(path)
    offset = 0
    with open(path, "rb") as f:
        while True:
            header = f.read(12)
            if not header:
                return
            if len(header) != 12:
                raise ValueError(f"Truncated TFRecord header in {path} at offset {offset}")
            length = struct.unpack("<Q", header[:8])[0]
            yield offset
            f.seek(length + 4, os.SEEK_CUR)  # skip payload + 4-byte trailing CRC
            offset += 12 + length + 4


def read_tfrecord_record(path, offset):
    """
    Read the raw payload bytes of a single TFRecord record.

    Args:
        path (str or Path): Path to the TFRecord shard.
        offset (int): Byte offset of the record's start.

    Returns:
        bytes: The record payload (a serialized Scenario proto).

    Raises:
        ValueError: If the record is truncated.
    """
    path = Path(path)
    with open(path, "rb") as f:
        f.seek(int(offset))
        header = f.read(12)
        if len(header) != 12:
            raise ValueError(f"Truncated TFRecord header in {path} at offset {offset}")
        length = struct.unpack("<Q", header[:8])[0]
        data = f.read(length)
        if len(data) != length:
            raise ValueError(f"Truncated TFRecord payload in {path} at offset {offset}")
        f.read(4)  # trailing CRC, unused
        return data


def object_velocity(state):
    """Return [vx, vy] from an object state proto."""
    return [float(getattr(state, "velocity_x", 0.0)), float(getattr(state, "velocity_y", 0.0))]


def point_xy(point):
    """Return [x, y] from a map point proto, or None if non-finite."""
    if point is None:
        return None
    x = float(getattr(point, "x", 0.0))
    y = float(getattr(point, "y", 0.0))
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return [x, y]


def points_from_proto(points):
    """Convert a repeated map point proto into a list of [x, y]."""
    out = []
    for point in points:
        xy = point_xy(point)
        if xy is not None:
            out.append(xy)
    return out


def scenario_num_steps(scenario):
    """
    Return the number of scenes (timesteps) in a scenario.

    Args:
        scenario: A Waymo Scenario proto.

    Returns:
        int: Number of timesteps (from timestamps if present, else the longest
            track state list).
    """
    if scenario.timestamps_seconds:
        return len(scenario.timestamps_seconds)
    lengths = [len(track.states) for track in scenario.tracks]
    return max(lengths) if lengths else 0


class WaymoMotionDataset(BaseTrajectoryDataset):
    """
    Native reader for Waymo Open Motion scenario TFRecords.

    Reads Scenario protobufs directly from TFRecord shards (indexed by byte
    offset for lazy random access) and maps them to the TrajZoo unified sample
    contract. Scenarios have a per-file step count that is read from the proto,
    so window centers are computed per scenario.

    Agent handling
    --------------
    Every track in a Waymo scenario is a dynamic agent (Waymo does not store
    static infrastructure as tracks), so all tracks are emitted; none are
    dropped as static. Each agent's class is mapped to the shared canonical
    vocabulary via `to_canonical`; Waymo's TYPE_OTHER / TYPE_UNKNOWN resolve to
    "unknown" but are still emitted. The dataset-native type is preserved in
    metadata as `raw_class`.

    Agent flags follow the same convention as the other datasets. When Waymo
    provides official targets, they are the tracks in the scenario's
    `tracks_to_predict` list. Some training shards leave that list empty; for
    those training-only samples, all valid non-SDC agents become training
    targets. A target is used for past supervision; every agent (target or not,
    including unknown-class agents) is usable as context:

        target agent         : target_agent=True,  use_as_context=True,  use_as_past=True
        non-target agent     : target_agent=False, use_as_context=True,  use_as_past=False

    The self-driving car (SDC) track is not emitted as an object; it becomes
    `ego_state`. Ego uses the same `state` shape as objects.

    Categories can be filtered downstream (loader/preprocessor) to train or
    evaluate a category-specific predictor without dropping other agents from
    the scene context.
    """

    SPLIT_INFO = SPLIT_INFO

    def __init__(
        self,
        root,
        split,
        obs_len,
        pred_len,
        scenario_ids=None,
        max_scenarios=None,
        load_map=False,
        scenario_cache_size=DEFAULT_SCENARIO_CACHE_SIZE,
        **kwargs,
    ):
        """
        Index a Waymo Motion split for lazy reading.

        Args:
            root (str or Path): Dataset root (contains the scenario/ folders).
            split (str): One of the keys in SPLIT_INFO (e.g. "train", "val",
                "test").
            obs_len (int): Full observation length in scenes (see base class).
            pred_len (int): Prediction horizon in scenes (see base class).
            scenario_ids (Iterable[str] or None): Restrict to these scenario ids.
            max_scenarios (int or None): Optional cap on indexed scenarios.
            load_map (bool): If True, attach map data (carried as-is for now).
            scenario_cache_size (int): Number of parsed scenarios to keep in an
                LRU cache (speeds up repeated access to the same scenario).
            **kwargs: Forwarded to `BaseTrajectoryDataset`.

        Returns:
            None

        Raises:
            ValueError: If `split` is unknown.
            FileNotFoundError: If the split directory or shards are missing.
        """
        super().__init__(obs_len=obs_len, pred_len=pred_len, **kwargs)

        self.split = split.lower()
        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Waymo Motion split: {split}")

        self.root = Path(root).expanduser()
        self.split_info = self.SPLIT_INFO[self.split]
        self.has_future = bool(self.split_info["has_future"])
        self.load_map = bool(load_map)
        self.max_scenarios = self._resolve_max_scenarios(max_scenarios)

        self.scenario_pb2 = load_scenario_pb2()
        self.scenario_cache_size = max(0, int(scenario_cache_size or 0))
        self._scenario_cache = OrderedDict()

        self.tfrecord_paths = self._resolve_tfrecord_paths()
        self.samples = self._build_index(scenario_ids)

    @staticmethod
    def _resolve_max_scenarios(max_scenarios):
        """
        Validate the optional cap on number of indexed scenarios.

        Args:
            max_scenarios (int or None): Requested cap, or None for no cap.

        Returns:
            int or None: The validated positive cap, or None.

        Raises:
            ValueError: If a non-positive cap is given.
        """
        if max_scenarios is None:
            return None
        max_scenarios = int(max_scenarios)
        if max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive.")
        return max_scenarios

    # ------------------------------------------------------------------ #
    # Shard resolution and indexing                                      #
    # ------------------------------------------------------------------ #

    def _split_dir(self):
        """
        Resolve the split directory, tolerating a root that already points at
        the `scenario/` folder.

        Args:
            None

        Returns:
            Path: The split directory.

        Raises:
            FileNotFoundError: If the directory cannot be found.
        """
        direct = self.root / self.split_info["dir"]
        if direct.is_dir():
            return direct
        if self.root.name == "scenario":
            relative = Path(self.split_info["dir"])
            if relative.parts and relative.parts[0] == "scenario":
                candidate = self.root.joinpath(*relative.parts[1:])
                if candidate.is_dir():
                    return candidate
        raise FileNotFoundError(f"Missing Waymo Motion split directory: {direct}")

    def _resolve_tfrecord_paths(self):
        """
        Return the sorted list of TFRecord shard paths for the split.

        Args:
            None

        Returns:
            list[Path]: Shard paths.

        Raises:
            FileNotFoundError: If no shards match the split pattern.
        """
        split_dir = self._split_dir()
        paths = sorted(split_dir.glob(self.split_info["pattern"]))
        if not paths:
            raise FileNotFoundError(
                f"No Waymo TFRecord shards in {split_dir} matching {self.split_info['pattern']}"
            )
        return paths

    def _build_index(self, scenario_ids):
        """
        Build the lazy sample index: one reference per (scenario, window center).

        Each scenario is parsed once here to read its step count (needed for
        windowing) and, when filtering, its id.

        Args:
            scenario_ids (Iterable[str] or None): Restrict to these scenario ids,
                or None for all scenarios.

        Returns:
            list[dict]: Sample references with "path", "offset", "scenario_id",
                and "current_index".
        """
        wanted_ids = {str(s) for s in scenario_ids} if scenario_ids is not None else None
        early_limit = self.max_scenarios if self.sample_fraction >= 1.0 else None

        refs = []
        for path in self.tfrecord_paths:
            for offset in iter_tfrecord_offsets(path):
                scenario = self._load_scenario(path, offset)
                scenario_id = str(scenario.scenario_id)
                if wanted_ids is not None and scenario_id not in wanted_ids:
                    continue
                refs.append((path, offset, scenario_id, scenario_num_steps(scenario)))
                if early_limit is not None and len(refs) >= early_limit:
                    break
            if early_limit is not None and len(refs) >= early_limit:
                break

        refs = self.select_fraction(refs)
        if self.max_scenarios is not None:
            refs = refs[: self.max_scenarios]

        samples = []
        for path, offset, scenario_id, num_steps in refs:
            for current_index in self._scene_window_centers(num_steps):
                samples.append({
                    "path": path,
                    "offset": int(offset),
                    "scenario_id": scenario_id,
                    "current_index": current_index,
                })
        return samples

    def _scene_window_centers(self, num_scenes):
        """
        Window-center indices for a scenario of `num_scenes` scenes.

        Args:
            num_scenes (int): Number of scenes in the scenario.

        Returns:
            list[int]: Valid current-scene indices.
        """
        if self.has_future:
            return self.window_current_indices(num_scenes)
        if num_scenes < self.sample_obs_len:
            return []
        return list(range(self.num_past, num_scenes, self.sliding_window))

    # ------------------------------------------------------------------ #
    # Scenario loading (LRU cached)                                      #
    # ------------------------------------------------------------------ #

    def _load_scenario(self, path, offset):
        """
        Parse (or fetch from cache) the Scenario proto at a shard offset.

        Args:
            path (str or Path): Shard path.
            offset (int): Record byte offset.

        Returns:
            Scenario: The parsed Waymo Scenario proto.
        """
        key = (str(path), int(offset))
        cached = self._scenario_cache.get(key)
        if cached is not None:
            self._scenario_cache.move_to_end(key)
            return cached

        scenario = self.scenario_pb2.Scenario()
        scenario.ParseFromString(read_tfrecord_record(path, offset))
        if self.scenario_cache_size > 0:
            self._scenario_cache[key] = scenario
            while len(self._scenario_cache) > self.scenario_cache_size:
                self._scenario_cache.popitem(last=False)
        return scenario

    # ------------------------------------------------------------------ #
    # Sample construction                                                #
    # ------------------------------------------------------------------ #

    def _agent_type_name(self, object_type):
        """
        Return the Waymo object-type name (without the TYPE_ prefix).

        Args:
            object_type (int): The proto ObjectType enum value.

        Returns:
            str: The type name, e.g. "VEHICLE", "OTHER".
        """
        try:
            name = self.scenario_pb2.Track.ObjectType.Name(object_type)
        except ValueError:
            return str(object_type)
        return name[5:] if name.startswith("TYPE_") else name

    @staticmethod
    def _target_track_indices(scenario):
        """
        Return the set of official target track indices (tracks_to_predict).

        Args:
            scenario: A Waymo Scenario proto.

        Returns:
            set[int]: Track indices marked as official prediction targets.
        """
        return {int(t.track_index) for t in getattr(scenario, "tracks_to_predict", [])}

    def _uses_train_target_fallback(self):
        return self.split in TRAIN_TARGET_FALLBACK_SPLITS

    def _train_fallback_target_indices(self, scenario, sdc_index, past_idx, current_index, future_idx):
        """
        Return valid non-SDC training targets when Waymo omits tracks_to_predict.

        The fallback is intentionally train-only. Validation/test should keep
        official Waymo target semantics so evaluation remains faithful.
        """
        target_indices = set()
        required_idx = list(past_idx) + [current_index]
        for track_index, track in enumerate(scenario.tracks):
            if track_index == sdc_index:
                continue
            if not all(self._state_valid(track, index) for index in required_idx):
                continue
            if self.has_future and not any(self._state_valid(track, index) for index in future_idx):
                continue
            target_indices.add(track_index)
        return target_indices

    @staticmethod
    def _state_center(state):
        """Return [x, y] from an object state proto."""
        return [float(getattr(state, "center_x", 0.0)), float(getattr(state, "center_y", 0.0))]

    @staticmethod
    def _state_valid(track, index):
        """Return whether a track has a valid state at `index`."""
        return 0 <= index < len(track.states) and bool(track.states[index].valid)

    def _build_sample(self, sample_ref):
        """
        Build the output sample for one window of one scenario.

        Args:
            sample_ref (dict): A sample reference (see `_build_index`).

        Returns:
            dict: The unified output sample.
        """
        scenario = self._load_scenario(sample_ref["path"], sample_ref["offset"])
        num_scenes = scenario_num_steps(scenario)
        current_index = sample_ref["current_index"]

        past_idx = self.past_indices(current_index)
        future_idx = self.future_indices(num_scenes, current_index) if self.has_future else []
        if self.has_future and future_idx is None:
            future_idx = []

        sdc_index = int(getattr(scenario, "sdc_track_index", -1))
        official_target_indices = self._target_track_indices(scenario)
        target_indices = official_target_indices
        target_source = "tracks_to_predict"
        if not target_indices and self._uses_train_target_fallback():
            target_indices = self._train_fallback_target_indices(
                scenario,
                sdc_index,
                past_idx,
                current_index,
                future_idx,
            )
            target_source = "train_all_valid_non_sdc"

        objects = []
        for track_index, track in enumerate(scenario.tracks):
            if track_index == sdc_index:
                continue  # the SDC becomes ego_state, not an object
            obj = self._build_object(scenario, track, track_index, past_idx, current_index, future_idx, target_indices)
            if obj is not None:
                objects.append(obj)

        return {
            "sample_id": f"waymo_{self.split}_{scenario.scenario_id}_{current_index:03d}",
            "scenario_id": str(scenario.scenario_id),
            "scene_id": str(current_index),
            "ego_state": self._ego_state(scenario, current_index),
            "sensors_data": None,
            "map_data": self._build_map_data(scenario) if self.load_map else None,
            "metadata": {
                "dataset": DATASET_NAME,
                "source_tfrecord": str(sample_ref["path"]),
                "tfrecord_offset": int(sample_ref["offset"]),
                "sdc_track_index": sdc_index,
                "official_target_count": len(official_target_indices),
                "target_source": target_source,
            },
            "objects": objects,
        }

    def _build_object(self, scenario, track, track_index, past_idx, current_index, future_idx, target_indices):
        """
        Build one output object from a track's states across the window.

        Args:
            scenario: The Waymo Scenario proto.
            track: The track proto.
            track_index (int): The track's index within the scenario.
            past_idx (list[int]): Past-scene indices (current excluded).
            current_index (int): Current-scene index.
            future_idx (list[int]): Candidate future-scene indices.
            target_indices (set[int]): Official target track indices.

        Returns:
            dict or None: The output object, or None if the track lacks a valid
                past/current state. Future is truncated at the first invalid
                state.
        """
        # Past and current validity are mandatory.
        for index in past_idx + [current_index]:
            if not self._state_valid(track, index):
                return None

        # Keep future up to the first invalid state.
        kept_future = []
        for index in future_idx:
            if not self._state_valid(track, index):
                break
            kept_future.append(index)

        raw_class = self._agent_type_name(track.object_type)
        target_agent = track_index in target_indices
        current_state = track.states[current_index]

        return {
            "track_id": f"{scenario.scenario_id}#{track.id}",
            "agent_class": to_canonical(raw_class, DATASET_NAME),
            "target_agent": target_agent,
            "use_as_context": True,        # every agent is usable as context
            "use_as_past": target_agent,   # only a target's history is past-supervised
            "past_traj": [self._state_center(track.states[i]) for i in past_idx],
            "past_heading": [float(getattr(track.states[i], "heading", 0.0)) for i in past_idx],
            "past_velocity": [object_velocity(track.states[i]) for i in past_idx],
            "current_state": {
                "center": self._state_center(current_state),
                "heading": float(getattr(current_state, "heading", 0.0)),
                "velocity": object_velocity(current_state),
                "bbox": [
                    float(getattr(current_state, "center_x", 0.0)),
                    float(getattr(current_state, "center_y", 0.0)),
                    float(getattr(current_state, "center_z", 0.0)),
                    float(getattr(current_state, "length", 0.0)),
                    float(getattr(current_state, "width", 0.0)),
                    float(getattr(current_state, "height", 0.0)),
                ],
            },
            "future_traj": [self._state_center(track.states[i]) for i in kept_future],
            "future_heading": [float(getattr(track.states[i], "heading", 0.0)) for i in kept_future],
            "future_velocity": [object_velocity(track.states[i]) for i in kept_future],
            "metadata": {
                "raw_class": raw_class,
                "waymo_track_id": int(track.id),
                "track_index": int(track_index),
            },
        }

    def _ego_state(self, scenario, current_index):
        """
        Build the ego state from the SDC track at the current scene.

        Ego uses the same `state` shape as objects, accessed via
        `ego_state["state"]["center"]`.

        Args:
            scenario: The Waymo Scenario proto.
            current_index (int): Current-scene index.

        Returns:
            dict or None: {"state": {"center", "heading", "velocity"}}, or None
                if the SDC track is missing or invalid at the current scene.
        """
        sdc_index = int(getattr(scenario, "sdc_track_index", -1))
        if sdc_index < 0 or sdc_index >= len(scenario.tracks):
            return None
        track = scenario.tracks[sdc_index]
        if not self._state_valid(track, current_index):
            return None
        state = track.states[current_index]
        return {
            "state": {
                "center": self._state_center(state),
                "heading": float(getattr(state, "heading", 0.0)),
                "velocity": object_velocity(state),
            }
        }

    # ------------------------------------------------------------------ #
    # Map handling                                                       #
    # ------------------------------------------------------------------ #

    def _build_map_data(self, scenario):
        """Build the unified map_data block from the scenario's map_features."""
        lanes, polygons, polylines = [], [], []

        for feature in getattr(scenario, "map_features", []):
            feature_id = str(getattr(feature, "id", ""))
            feature_type = feature.WhichOneof("feature_data")
            if feature_type is None:
                continue
            data = getattr(feature, feature_type)

            if feature_type == "lane":
                polyline = points_from_proto(getattr(data, "polyline", []))
                if len(polyline) >= 2:
                    lanes.append({
                        "id": feature_id,
                        "centerline": polyline,
                        "predecessors": [str(v) for v in getattr(data, "entry_lanes", [])],
                        "successors": [str(v) for v in getattr(data, "exit_lanes", [])],
                        "left_neighbor": None,
                        "right_neighbor": None,
                        "is_intersection": None,
                        "has_traffic_control": None,
                        "turn_direction": None,
                    })
            elif feature_type == "crosswalk":
                polygon = points_from_proto(getattr(data, "polygon", []))
                if len(polygon) >= 2:
                    polygons.append({
                        "id": feature_id,
                        "type": "crosswalk",
                        "polygon": polygon,
                    })
            elif feature_type in {"road_line", "road_edge"}:
                polyline = points_from_proto(getattr(data, "polyline", []))
                if len(polyline) >= 2:
                    polylines.append({
                        "id": feature_id,
                        "type": "road_line" if feature_type == "road_line" else "road_edge",
                        "polyline": polyline,
                    })

        return {
            "available": any((lanes, polygons, polylines)),
            "coordinate_frame": "world",
            "lanes": lanes,
            "polygons": polygons,
            "polylines": polylines,
            "source": {
                "dataset": DATASET_NAME,
                "scenario_id": str(scenario.scenario_id),
            },
        }

    # ------------------------------------------------------------------ #
    # Dataset protocol                                                   #
    # ------------------------------------------------------------------ #

    def __getitem__(self, index):
        """
        Read and build the sample at `index`.

        Args:
            index (int): Sample index in [0, len(self)).

        Returns:
            dict: The unified output sample.
        """
        sample = self._build_sample(self.samples[index])
        return self._apply_trajectory_tags(sample)
