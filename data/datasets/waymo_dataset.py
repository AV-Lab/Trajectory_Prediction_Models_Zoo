#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import os
import struct
from collections import OrderedDict
from pathlib import Path

from torch.utils.data import Dataset


DEFAULT_FPS = 10.0
DEFAULT_SCENARIO_CACHE_SIZE = 8
WAYMO_PROTO_INSTALL_COMMAND = "python -m pip install --no-deps waymo-open-dataset-tf-2-12-0"
SUPPORTED_AGENT_TYPES = ("VEHICLE", "PEDESTRIAN", "CYCLIST")

SPLIT_INFO = {
    "train": {
        "dir": "scenario/training_20s",
        "pattern": "training_20s.tfrecord-*",
        "sequence_len": 200,
        "has_future": True,
    },
    "training": {
        "dir": "training",
        "pattern": "training.tfrecord-*",
        "sequence_len": 91,
        "has_future": True,
    },
    "training_20s": {
        "dir": "scenario/training_20s",
        "pattern": "training_20s.tfrecord-*",
        "sequence_len": 200,
        "has_future": True,
    },
    "val": {
        "dir": "scenario/validation",
        "pattern": "validation.tfrecord-*",
        "sequence_len": 91,
        "has_future": True,
    },
    "valid": {
        "dir": "scenario/validation",
        "pattern": "validation.tfrecord-*",
        "sequence_len": 91,
        "has_future": True,
    },
    "validation": {
        "dir": "scenario/validation",
        "pattern": "validation.tfrecord-*",
        "sequence_len": 91,
        "has_future": True,
    },
    "test": {
        "dir": "scenario/testing",
        "pattern": "testing.tfrecord-*",
        "sequence_len": 91,
        "has_future": False,
    },
    "testing": {
        "dir": "scenario/testing",
        "pattern": "testing.tfrecord-*",
        "sequence_len": 91,
        "has_future": False,
    },
}


def load_scenario_pb2():
    try:
        from waymo_open_dataset.protos import scenario_pb2
    except ImportError as exc:
        raise ImportError(
            "WaymoMotionDataset requires the official Waymo Open Dataset protobufs. "
            "Install them in this Python environment with:\n"
            f"  {WAYMO_PROTO_INSTALL_COMMAND}"
        ) from exc
    return scenario_pb2


def read_tfrecord_record(path, offset):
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

        checksum = f.read(4)
        if len(checksum) != 4:
            raise ValueError(f"Truncated TFRecord checksum in {path} at offset {offset}")
        return data


def iter_tfrecord_offsets(path):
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
            f.seek(length + 4, os.SEEK_CUR)
            offset += 12 + length + 4


def clean_object_type(scenario_pb2, object_type):
    try:
        name = scenario_pb2.Track.ObjectType.Name(object_type)
    except ValueError:
        return str(object_type)
    if name.startswith("TYPE_"):
        return name[5:]
    return name


def object_size(state):
    return [
        max(float(getattr(state, "length", 0.0)), 0.0),
        max(float(getattr(state, "width", 0.0)), 0.0),
        max(float(getattr(state, "height", 0.0)), 0.0),
    ]


def object_velocity(state):
    return [
        float(getattr(state, "velocity_x", 0.0)),
        float(getattr(state, "velocity_y", 0.0)),
    ]


def point_xy(point):
    if point is None:
        return None
    x = float(getattr(point, "x", 0.0))
    y = float(getattr(point, "y", 0.0))
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return [x, y]


def points_from_proto(points):
    out = []
    for point in points:
        xy = point_xy(point)
        if xy is not None:
            out.append(xy)
    return out


def map_bounds(points):
    if not points:
        return None, None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    center = [(min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5]
    radius = max(
        math.hypot(point[0] - center[0], point[1] - center[1])
        for point in points
    )
    return center, max(float(radius), 1.0)


def scenario_target_indices(scenario):
    return {
        int(track_to_predict.track_index)
        for track_to_predict in getattr(scenario, "tracks_to_predict", [])
    }


def scenario_num_steps(scenario):
    if scenario.timestamps_seconds:
        return len(scenario.timestamps_seconds)
    lengths = [len(track.states) for track in scenario.tracks]
    return max(lengths) if lengths else 0


def scenario_timestamp(scenario, frame_index):
    if frame_index < len(scenario.timestamps_seconds):
        return float(scenario.timestamps_seconds[frame_index])
    return frame_index / DEFAULT_FPS


class WaymoMotionDataset(Dataset):
    """
    Native reader for Waymo Motion Scenario TFRecords.

    It reads raw Scenario protobuf records directly from TFRecord shards and
    returns the same unified scene sample dict used by the rest of TrajZoo.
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
        sliding_window=1,
        load_map=False,
        agent_types=SUPPORTED_AGENT_TYPES,
        target_mode="tracks_to_predict",
        scenario_cache_size=DEFAULT_SCENARIO_CACHE_SIZE,
        sample_obs_len=None,
        allow_partial_future=False,
        min_future_len=1,
    ):
        self.root = Path(root).expanduser()
        self.split = split.lower()
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.sample_obs_len = self._resolve_sample_obs_len(sample_obs_len)
        self.min_obs = self.sample_obs_len - 1
        self.allow_partial_future = bool(allow_partial_future)
        self.min_future_len = self._resolve_min_future_len(min_future_len)
        self.max_scenarios = self._resolve_max_scenarios(max_scenarios)
        self.sliding_window = self._resolve_sliding_window(sliding_window)
        self.load_map = bool(load_map)
        self.agent_types = set(agent_types) if agent_types else None
        self.target_mode = target_mode
        self.scenario_pb2 = load_scenario_pb2()
        self.scenario_cache_size = max(0, int(scenario_cache_size or 0))
        self._scenario_cache = OrderedDict()
        self._map_data_cache = OrderedDict()

        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Waymo Motion split: {split}")

        self.split_info = self.SPLIT_INFO[self.split]
        self.has_future = bool(self.split_info["has_future"])
        self.tfrecord_paths = self._resolve_tfrecord_paths()
        self.samples = self._build_index(scenario_ids)

    @staticmethod
    def _resolve_max_scenarios(max_scenarios):
        if max_scenarios is None:
            max_scenarios = os.environ.get("TRAJZOO_MAX_SCENARIOS")
        if max_scenarios in (None, ""):
            return None
        max_scenarios = int(max_scenarios)
        if max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive.")
        return max_scenarios

    @staticmethod
    def _resolve_sliding_window(sliding_window):
        sliding_window = int(sliding_window)
        if sliding_window <= 0:
            raise ValueError("sliding_window must be positive.")
        return sliding_window

    def _resolve_sample_obs_len(self, sample_obs_len):
        if sample_obs_len is None:
            sample_obs_len = self.obs_len
        sample_obs_len = int(sample_obs_len)
        if sample_obs_len < 2:
            raise ValueError("sample_obs_len must be at least 2.")
        if sample_obs_len > self.obs_len:
            raise ValueError("sample_obs_len cannot be greater than obs_len.")
        return sample_obs_len

    def _resolve_min_future_len(self, min_future_len):
        min_future_len = int(min_future_len)
        if min_future_len < 1:
            raise ValueError("min_future_len must be at least 1.")
        if min_future_len > self.pred_len:
            raise ValueError("min_future_len cannot be greater than pred_len.")
        return min_future_len

    def _split_dir(self):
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
        split_dir = self._split_dir()
        paths = sorted(split_dir.glob(self.split_info["pattern"]))
        if not paths:
            raise FileNotFoundError(
                f"No Waymo TFRecord shards found in {split_dir} matching {self.split_info['pattern']}"
            )
        return paths

    def _window_current_indices(self, num_steps):
        if num_steps < self.sample_obs_len:
            return []

        if self.has_future:
            required_future_len = self.min_future_len if self.allow_partial_future else self.pred_len
            if num_steps < self.sample_obs_len + required_future_len:
                return []
            last_current_idx = num_steps - required_future_len - 1
        else:
            last_current_idx = num_steps - 1

        return range(self.min_obs, last_current_idx + 1, self.sliding_window)

    def _build_index(self, scenario_ids=None):
        scenario_ids = {str(value) for value in scenario_ids} if scenario_ids is not None else None
        samples = []
        scenario_count = 0

        for tfrecord_path in self.tfrecord_paths:
            for offset in iter_tfrecord_offsets(tfrecord_path):
                scenario = self._load_scenario(tfrecord_path, offset)
                scenario_id = str(scenario.scenario_id)
                if scenario_ids is not None and scenario_id not in scenario_ids:
                    continue

                num_steps = scenario_num_steps(scenario)
                current_indices = list(self._window_current_indices(num_steps))
                for window_id, current_idx in enumerate(current_indices):
                    samples.append({
                        "path": tfrecord_path,
                        "offset": int(offset),
                        "scenario_id": scenario_id,
                        "current_idx": int(current_idx),
                        "window_id": int(window_id),
                    })

                scenario_count += 1
                if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                    return samples

        return samples

    @staticmethod
    def _sample_cache_key(tfrecord_path, offset):
        return str(Path(tfrecord_path)), int(offset)

    def _load_scenario(self, tfrecord_path, offset):
        cache_key = self._sample_cache_key(tfrecord_path, offset)
        cached = self._scenario_cache.get(cache_key)
        if cached is not None:
            self._scenario_cache.move_to_end(cache_key)
            return cached

        scenario = self.scenario_pb2.Scenario()
        scenario.ParseFromString(read_tfrecord_record(tfrecord_path, offset))
        if self.scenario_cache_size > 0:
            self._scenario_cache[cache_key] = scenario
            while len(self._scenario_cache) > self.scenario_cache_size:
                self._scenario_cache.popitem(last=False)
        return scenario

    def _track_agent_type(self, track):
        return clean_object_type(self.scenario_pb2, track.object_type)

    def _track_allowed(self, track):
        if self.agent_types is None:
            return True
        return self._track_agent_type(track) in self.agent_types

    def _target_indices(self, scenario):
        targets = scenario_target_indices(scenario)
        if self.target_mode == "tracks_to_predict" and not targets:
            return None
        return targets

    def _is_target_track(self, track_index, target_indices):
        if self.target_mode == "all" or target_indices is None:
            return True
        return int(track_index) in target_indices

    def _state_center(self, state):
        return [
            float(getattr(state, "center_x", 0.0)),
            float(getattr(state, "center_y", 0.0)),
        ]

    def _state_valid(self, track, index):
        return 0 <= index < len(track.states) and bool(track.states[index].valid)

    def _build_ego_state(self, scenario, current_idx):
        sdc_idx = int(getattr(scenario, "sdc_track_index", -1))
        if sdc_idx < 0 or sdc_idx >= len(scenario.tracks):
            return None

        track = scenario.tracks[sdc_idx]
        if not self._state_valid(track, current_idx):
            return None

        state = track.states[current_idx]
        velocity = object_velocity(state)
        heading = float(getattr(state, "heading", 0.0))
        center = self._state_center(state)
        return {
            "position": center,
            "center": center,
            "z": float(getattr(state, "center_z", 0.0)),
            "z_is_bottom": False,
            "heading": heading,
            "yaw": heading,
            "velocity": velocity,
            "speed": float(math.hypot(*velocity)),
            "size": object_size(state),
        }

    def _build_object(self, scenario, track, track_index, past_indices, current_idx, future_indices, target_indices):
        needed_indices = list(past_indices) + [current_idx]
        if any(not self._state_valid(track, idx) for idx in needed_indices):
            return None
        future_indices = self._object_future_indices(track, future_indices)
        if future_indices is None:
            return None

        current_state = track.states[current_idx]
        agent_type = self._track_agent_type(track)
        heading = float(getattr(current_state, "heading", 0.0))
        velocity = object_velocity(current_state)
        size = object_size(current_state)
        target_agent = self._is_target_track(track_index, target_indices)

        return {
            "track_id": f"{scenario.scenario_id}#{track.id}",
            "agent_class": agent_type.lower(),
            "target_agent": bool(target_agent),
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [self._state_center(track.states[idx]) for idx in past_indices],
            "past_heading": [float(getattr(track.states[idx], "heading", 0.0)) for idx in past_indices],
            "past_velocity": [object_velocity(track.states[idx]) for idx in past_indices],
            "current_state": {
                "center": self._state_center(current_state),
                "bbox": None,
                "heading": heading,
                "velocity": velocity,
                "z": float(getattr(current_state, "center_z", 0.0)),
                "z_is_bottom": False,
                "size": size,
                "state": {
                    "z": float(getattr(current_state, "center_z", 0.0)),
                    "z_is_bottom": False,
                    "heading": heading,
                    "yaw": heading,
                    "velocity": velocity,
                    "speed": float(math.hypot(*velocity)),
                    "size": size,
                    "track_index": int(track_index),
                },
            },
            "future_traj": [self._state_center(track.states[idx]) for idx in future_indices],
            "future_heading": [float(getattr(track.states[idx], "heading", 0.0)) for idx in future_indices],
            "future_velocity": [object_velocity(track.states[idx]) for idx in future_indices],
            "metadata": {
                "class": agent_type.lower(),
                "waymo_track_id": int(track.id),
                "track_index": int(track_index),
            },
        }

    def _build_map_data(self, scenario, cache_key=None):
        if not self.load_map:
            return None
        if cache_key is not None:
            cached = self._map_data_cache.get(cache_key)
            if cached is not None:
                self._map_data_cache.move_to_end(cache_key)
                return cached

        lanes = []
        road_lines = []
        road_edges = []
        crosswalks = []
        speed_bumps = []
        driveways = []
        stop_signs = []
        driveable_areas = []
        all_points = []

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
                        "polyline": polyline,
                        "lane_type": str(getattr(data, "type", "")),
                        "speed_limit_mph": float(getattr(data, "speed_limit_mph", 0.0)),
                        "interpolating": bool(getattr(data, "interpolating", False)),
                        "entry_lanes": [int(value) for value in getattr(data, "entry_lanes", [])],
                        "exit_lanes": [int(value) for value in getattr(data, "exit_lanes", [])],
                        "lane_width_meters": None,
                    })
                    all_points.extend(polyline)
            elif feature_type == "crosswalk":
                polygon = points_from_proto(getattr(data, "polygon", []))
                if len(polygon) >= 2:
                    crosswalks.append({"id": feature_id, "polygon": polygon})
                    all_points.extend(polygon)
            elif feature_type in {"road_line", "road_edge"}:
                polyline = points_from_proto(getattr(data, "polyline", []))
                if len(polyline) >= 2:
                    target = road_lines if feature_type == "road_line" else road_edges
                    target.append({
                        "id": feature_id,
                        "polyline": polyline,
                        "map_feature_type": feature_type,
                        "line_type": str(getattr(data, "type", "")),
                    })
                    all_points.extend(polyline)
            elif feature_type in {"speed_bump", "driveway"}:
                polygon = points_from_proto(getattr(data, "polygon", []))
                if len(polygon) >= 2:
                    target = speed_bumps if feature_type == "speed_bump" else driveways
                    target.append({
                        "id": feature_id,
                        "polygon": polygon,
                        "map_feature_type": feature_type,
                    })
                    all_points.extend(polygon)
            elif feature_type == "stop_sign":
                position = point_xy(getattr(data, "position", None))
                if position is not None:
                    stop_signs.append({
                        "id": feature_id,
                        "position": position,
                        "lanes": [int(value) for value in getattr(data, "lane", [])],
                    })
                    all_points.append(position)

        center, radius = map_bounds(all_points)
        map_data = {
            "available": bool(
                lanes or road_lines or road_edges or crosswalks
                or speed_bumps or driveways or stop_signs or driveable_areas
            ),
            "coordinate_frame": "world",
            "center": center,
            "radius": radius,
            "vector": {
                "lanes": lanes,
                "road_lines": road_lines,
                "road_edges": road_edges,
                "crosswalks": crosswalks,
                "speed_bumps": speed_bumps,
                "driveways": driveways,
                "stop_signs": stop_signs,
                "driveable_areas": driveable_areas,
            },
            "source": {
                "dataset": "waymo",
                "scenario_id": scenario.scenario_id,
                "vector_map": "waymo_motion_scenario",
            },
        }
        if cache_key is not None and self.scenario_cache_size > 0:
            self._map_data_cache[cache_key] = map_data
            while len(self._map_data_cache) > self.scenario_cache_size:
                self._map_data_cache.popitem(last=False)
        return map_data

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_ref = self.samples[idx]
        cache_key = self._sample_cache_key(sample_ref["path"], sample_ref["offset"])
        scenario = self._load_scenario(sample_ref["path"], sample_ref["offset"])
        current_idx = int(sample_ref["current_idx"])
        past_indices = range(current_idx - self.min_obs, current_idx)
        if self.has_future:
            num_steps = scenario_num_steps(scenario)
            future_stop = min(num_steps, current_idx + self.pred_len + 1)
            future_indices = range(current_idx + 1, future_stop)
        else:
            # Test labels are hidden. Keep GUI/model plumbing usable by repeating
            # the current frame as a placeholder future while has_future=False
            # prevents local metric evaluation.
            future_indices = [current_idx for _ in range(self.pred_len)]

        target_indices = self._target_indices(scenario)
        sdc_track_index = int(getattr(scenario, "sdc_track_index", -1))
        objects = []
        for track_index, track in enumerate(scenario.tracks):
            if int(track_index) == sdc_track_index:
                continue
            if not self._track_allowed(track):
                continue
            obj = self._build_object(
                scenario=scenario,
                track=track,
                track_index=track_index,
                past_indices=past_indices,
                current_idx=current_idx,
                future_indices=future_indices,
                target_indices=target_indices,
            )
            if obj is not None:
                objects.append(obj)

        frame_id = current_idx
        return {
            "sample_id": f"waymo_{self.split}_{scenario.scenario_id}_{frame_id:03d}",
            "scenario_id": scenario.scenario_id,
            "frame": frame_id,
            "timestamp": scenario_timestamp(scenario, current_idx),
            "ego_state": self._build_ego_state(scenario, current_idx),
            "sensors_data": {
                "waymo_scenario_id": scenario.scenario_id,
                "source_tfrecord": str(sample_ref["path"]),
                "tfrecord_offset": int(sample_ref["offset"]),
            },
            "map_data": self._build_map_data(scenario, cache_key=cache_key),
            "has_future": self.has_future,
            "metadata": {
                "dataset": "waymo_motion",
                "source_scene_id": scenario.scenario_id,
                "source_agent_id": "sdc",
                "frame_index": current_idx,
                "current_time_index": int(getattr(scenario, "current_time_index", 0)),
                "sdc_track_index": int(getattr(scenario, "sdc_track_index", -1)),
                "source_tfrecord": str(sample_ref["path"]),
                "tfrecord_offset": int(sample_ref["offset"]),
            },
            "objects": objects,
        }

    def _object_future_indices(self, track, candidate_indices):
        if not self.has_future:
            return list(candidate_indices)

        if not self.allow_partial_future:
            future_indices = list(candidate_indices)
            if len(future_indices) != self.pred_len:
                return None
            if any(not self._state_valid(track, idx) for idx in future_indices):
                return None
            return future_indices

        future_indices = []
        for idx in candidate_indices:
            if not self._state_valid(track, idx):
                break
            future_indices.append(idx)
            if len(future_indices) >= self.pred_len:
                break
        if len(future_indices) < self.min_future_len:
            return None
        return future_indices
