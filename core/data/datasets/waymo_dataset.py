#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import os
import struct
from collections import OrderedDict
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from core.data.coordinates import configure_coordinates, to_common_sample
from core.utils.cache import get_lru, put_lru
from core.utils.categories import to_canonical


# Split -> raw Waymo Motion layout.
SPLIT_INFO = {
    "train_9s": {
        "dir": "training",
        "pattern": "training.tfrecord-*",
        "has_future": True,
        "indexing": "official",
    },
    "train_20s": {
        "dir": "scenario/training_20s",
        "pattern": "training_20s.tfrecord-*",
        "has_future": True,
        "indexing": "windowed",
    },
    "val": {
        "dir": "scenario/validation",
        "pattern": "validation.tfrecord-*",
        "has_future": True,
        "indexing": "official",
    },
    "test": {
        "dir": "scenario/testing",
        "pattern": "testing.tfrecord-*",
        "has_future": False,
        "indexing": "official",
    },
}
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
            "WaymoMotionDataset requires the "
            "'waymo-open-dataset-tf-2-12-0' package."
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
        trailing_crc = f.read(4)
        if len(trailing_crc) != 4:
            raise ValueError(
                f"Truncated TFRecord footer in {path} at offset {offset}"
            )
        return data


def object_velocity(state):
    """Return planar velocity from a Waymo object state.

    Args:
        state: Waymo object-state proto.

    Returns:
        list[float]: Velocity as `[vx, vy]`.
    """
    return [
        float(getattr(state, "velocity_x", 0.0)),
        float(getattr(state, "velocity_y", 0.0)),
    ]


def point_xy(point):
    """Convert one finite Waymo map point to planar coordinates.

    Args:
        point: Waymo map-point proto or None.

    Returns:
        list[float] or None: Point as `[x, y]`, or None when unavailable or
            non-finite.
    """
    if point is None:
        return None
    x = float(getattr(point, "x", 0.0))
    y = float(getattr(point, "y", 0.0))
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return [x, y]


def points_from_proto(points):
    """Convert repeated Waymo map points to finite planar coordinates.

    Args:
        points: Iterable of Waymo map-point protos.

    Returns:
        list[list[float]]: Finite points represented as `[x, y]`.
    """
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
    contract. The 20-second training split produces sliding temporal windows.
    The 9-second training, validation, and test splits produce one sample at
    Waymo's `current_time_index` and use the associated `tracks_to_predict` list.

    Agent handling
    --------------
    Every track in a Waymo scenario is a dynamic agent (Waymo does not store
    static infrastructure as tracks), so no track is dropped merely because of
    its class. Tracks that lack the configured consecutive observation history
    are omitted. Each retained agent's class is mapped to the shared canonical
    vocabulary via `to_canonical`; Waymo's TYPE_OTHER / TYPE_UNSET resolve to
    "unknown" but are still emitted. The dataset-native type is preserved in
    metadata as `raw_class`.

    Agent flags follow the same convention as the other datasets. When Waymo
    provides official targets, they are used by the 9-second training,
    validation, and test splits. The 20-second training split instead has no
    native roles, so it emits only non-SDC agents satisfying both configured
    observation and future requirements. Official-split context tracks remain
    available independently of target supervision:

        target agent         : target_agent=True,  use_as_context=True,  use_as_past=True
        non-target agent     : target_agent=False, use_as_context=True,  use_as_past=True

    The self-driving car (SDC) track is not emitted as an object; it becomes
    `ego_state`. Ego uses the same `state` shape as objects.

    Categories can be filtered downstream (loader/preprocessor) to train or
    evaluate a category-specific predictor without dropping other agents from
    the scene context.
    """

    SPLIT_INFO = SPLIT_INFO

    coordinate_frame = "global"
    coordinate_units = "meters"

    def __init__(
        self,
        root,
        category_mapping,
        split,
        obs_len,
        pred_len,
        native_fps,
        min_obs_len,
        min_pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        max_scenarios,
        load_map,
        scenario_cache_size,
        common_coordinates=False,
        source_selection=None,
    ):
        """
        Index a Waymo Motion split for lazy reading.

        Args:
            root (str or Path): Dataset root (contains the scenario/ folders).
            category_mapping (str): XML category-mapping filename stem.
            split (str): One of `train_9s`, `train_20s`, `val`, or `test`.
            obs_len (int): Full observation length in scenes (see base class).
            pred_len (int): Prediction horizon in scenes (see base class).
            native_fps (float): Frequency of native trajectory states.
            min_obs_len (int): Minimum accepted observation length.
            min_pred_len (int): Minimum accepted future length.
            sliding_window (int): Stride between 20-second training anchors;
                must be 1 for official-anchor splits.
            sample_fraction (float): Deterministic fraction of scenarios retained.
            sample_seed (int): Seed used for deterministic scenario subsampling.
            max_scenarios (int or None): Optional cap on indexed scenarios.
            load_map (bool): If True, convert and attach Waymo vector-map data.
            scenario_cache_size (int): Number of parsed scenarios to keep in an
                LRU cache (speeds up repeated access to the same scenario).
            common_coordinates (bool): Enforce the common coordinate and
                heading convention without changing the global-frame origin.

        Returns:
            None

        Raises:
            ValueError: If `split` is unknown.
            FileNotFoundError: If the split directory or shards are missing.
        """
        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=native_fps,
            sample_fps=native_fps,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            source_selection=source_selection,
        )

        self.split = split.lower()
        self.root = Path(root).expanduser()
        self.category_mapping = str(category_mapping)
        self.load_map = bool(load_map)
        configure_coordinates(self, common_coordinates, "waymo")
        self.max_scenarios = (
            None if max_scenarios is None else int(max_scenarios)
        )
        self.scenario_cache_size = int(scenario_cache_size)
        self._validate_parameters()

        self.split_info = self.SPLIT_INFO[self.split]
        self.has_future = bool(self.split_info["has_future"])

        self.scenario_pb2 = load_scenario_pb2()
        self._scenario_cache = OrderedDict()

        self.tfrecord_paths = self._resolve_tfrecord_paths()
        self.samples = self._build_index()

    def _validate_parameters(self):
        """Validate configured Waymo parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Waymo Motion split: {self.split}")
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive.")
        if self.scenario_cache_size <= 0:
            raise ValueError("scenario_cache_size must be positive.")
        if (
            self.SPLIT_INFO[self.split]["indexing"] == "official"
            and self.sliding_window != 1
        ):
            raise ValueError(
                f"Waymo split {self.split!r} uses one official anchor per "
                "scenario; sliding_window must be 1."
            )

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

    def _build_index(self):
        """
        Build lazy temporal-window references for retained Waymo scenarios.

        Scenarios are parsed once to obtain their identifier and length.
        `train_20s` indexes every valid temporal window; all other splits index
        only `scenario.current_time_index`.

        Args:
            None.

        Returns:
            list[dict]: References containing TFRecord location, scenario
                identity, and current index.
        """
        early_limit = (
            self.max_scenarios
            if self.sample_fraction >= 1.0 and self.source_selection is None
            else None
        )

        refs = []
        for path in self.tfrecord_paths:
            for offset in iter_tfrecord_offsets(path):
                scenario = self._load_scenario(path, offset)
                refs.append((
                    path,
                    int(offset),
                    str(scenario.scenario_id),
                    scenario_num_steps(scenario),
                    int(scenario.current_time_index),
                ))
                if early_limit is not None and len(refs) >= early_limit:
                    break
            if early_limit is not None and len(refs) >= early_limit:
                break

        refs = self.select_sources(
            refs, [ref[2] for ref in refs], source_paths=[ref[0] for ref in refs],
        )
        refs = self.select_fraction(refs)
        if self.max_scenarios is not None:
            refs = refs[: self.max_scenarios]
        samples = []
        for path, offset, scenario_id, num_steps, official_index in refs:
            current_indices = self._scenario_current_indices(
                scenario_id,
                num_steps,
                official_index,
            )

            for current_index in current_indices:
                samples.append({
                    "path": path,
                    "offset": offset,
                    "scenario_id": scenario_id,
                    "scene_id": str(current_index),
                    "current_index": current_index,
                })
        return samples

    def _scenario_current_indices(self, scenario_id, num_steps, official_index):
        """Return sample anchors required by the selected Waymo split.

        Args:
            scenario_id (str): Scenario identifier used in validation errors.
            num_steps (int): Number of trajectory states in the scenario.
            official_index (int): Waymo `current_time_index`.

        Returns:
            list[int]: Sliding anchors for `train_20s`, otherwise the single
                official anchor.

        Raises:
            ValueError: If an official split cannot satisfy the configured
                observation or future requirements at `current_time_index`.
        """
        if self.split_info["indexing"] == "windowed":
            return self.current_scene_indices(num_steps)

        if official_index < 0 or official_index >= num_steps:
            raise ValueError(
                f"Waymo scenario {scenario_id!r} has invalid "
                f"current_time_index={official_index} for {num_steps} scenes."
            )
        if self.past_scene_indices(official_index) is None:
            raise ValueError(
                f"Waymo scenario {scenario_id!r} cannot provide "
                f"required_obs_len={self.required_obs_len} at "
                f"current_time_index={official_index}."
            )
        if (
            self.has_future
            and self.future_scene_indices(num_steps, official_index) is None
        ):
            raise ValueError(
                f"Waymo scenario {scenario_id!r} cannot provide "
                f"required_pred_len={self.required_pred_len} at "
                f"current_time_index={official_index}."
            )
        return [official_index]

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
        cached = get_lru(self._scenario_cache, key)
        if cached is not None:
            return cached

        scenario = self.scenario_pb2.Scenario()
        scenario.ParseFromString(read_tfrecord_record(path, offset))
        put_lru(
            self._scenario_cache,
            key,
            scenario,
            self.scenario_cache_size,
        )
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

    def _consecutive_past_indices(self, track, past_idx, current_index):
        """Return the valid history suffix required for one track.

        Args:
            track: Waymo track proto.
            past_idx (list[int]): Candidate past-scene indices.
            current_index (int): Current-scene index.

        Returns:
            list[int] or None: Consecutive past indices immediately before the
                current state, or None when the current state is invalid or the
                track does not satisfy `required_obs_len`.
        """
        if not self._state_valid(track, current_index):
            return None

        return self.consecutive_agent_past_indices(
            past_idx,
            lambda index: self._state_valid(track, index),
        )

    def _valid_target_indices(
        self,
        scenario,
        sdc_index,
        past_idx,
        current_index,
        future_idx,
    ):
        """Return valid non-SDC targets for a general temporal anchor.

        Args:
            scenario: Waymo Scenario proto.
            sdc_index (int): Index of the self-driving-car track.
            past_idx (list[int]): Candidate past-state indices.
            current_index (int): Current temporal anchor.
            future_idx (list[int]): Candidate future-state indices.

        Returns:
            set[int]: Non-SDC track indices eligible for supervision.
        """
        target_indices = set()
        for track_index, track in enumerate(scenario.tracks):
            if track_index == sdc_index:
                continue
            if self._consecutive_past_indices(
                track,
                past_idx,
                current_index,
            ) is None:
                continue
            if self.has_future:
                kept_future = self.consecutive_agent_future_indices(
                    future_idx,
                    lambda index: self._state_valid(track, index),
                )
                if len(kept_future) < self.required_pred_len:
                    continue
            target_indices.add(track_index)
        return target_indices

    @staticmethod
    def _state_center(state):
        """Return planar position from a Waymo object state.

        Args:
            state: Waymo object-state proto.

        Returns:
            list[float]: Position as `[x, y]`.
        """
        return [
            float(getattr(state, "center_x", 0.0)),
            float(getattr(state, "center_y", 0.0)),
        ]

    @staticmethod
    def _state_valid(track, index):
        """Check whether a track contains a valid state at one index.

        Args:
            track: Waymo track proto.
            index (int): State index.

        Returns:
            bool: True when the state exists and Waymo marks it valid.
        """
        return 0 <= index < len(track.states) and bool(track.states[index].valid)

    def _build_sample(self, sample_ref):
        """
        Build the canonical sample at one indexed temporal anchor.

        Args:
            sample_ref (dict): A sample reference (see `_build_index`).

        Returns:
            dict: The unified output sample.

        Raises:
            ValueError: If the indexed anchor is invalid or cannot satisfy the
                configured observation or future requirements.
        """
        scenario = self._load_scenario(sample_ref["path"], sample_ref["offset"])
        num_scenes = scenario_num_steps(scenario)
        current_index = int(sample_ref["current_index"])

        if current_index < 0 or current_index >= num_scenes:
            raise ValueError(
                f"Waymo scenario {scenario.scenario_id!r} has invalid indexed "
                f"current_index={current_index} for {num_scenes} scenes."
            )

        past_idx = self.past_scene_indices(current_index)
        if past_idx is None:
            raise ValueError(
                f"Waymo scenario {scenario.scenario_id!r} cannot provide "
                f"required_obs_len={self.required_obs_len} at "
                f"current_index={current_index}."
            )

        future_idx = (
            self.future_scene_indices(num_scenes, current_index)
            if self.has_future
            else []
        )
        if self.has_future and future_idx is None:
            raise ValueError(
                f"Waymo scenario {scenario.scenario_id!r} cannot provide "
                f"required_pred_len={self.required_pred_len} at "
                f"current_index={current_index}."
            )

        sdc_index = int(getattr(scenario, "sdc_track_index", -1))
        if self.split_info["indexing"] == "windowed":
            target_indices = self._valid_target_indices(
                scenario,
                sdc_index,
                past_idx,
                current_index,
                future_idx,
            )
        else:
            target_indices = self._target_track_indices(scenario)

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
            "map_data": (
                self._build_map_data(scenario)
                if self.load_map
                else None
            ),
            "metadata": {
                "dataset": "waymo",
                "source_tfrecord": str(sample_ref["path"]),
                "tfrecord_offset": int(sample_ref["offset"]),
                "sdc_track_index": sdc_index,
                **self._sampling_metadata(),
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
            target_indices (set[int]): Selected target track indices.

        Returns:
            dict or None: The output object, or None if the track lacks a valid
                current state, does not satisfy `required_obs_len`, or is not an
                eligible target in the role-free 20-second split. Annotated
                splits also require `required_pred_len` consecutive future
                states. Observation-only test tracks do not require future.
        """
        kept_past = self._consecutive_past_indices(
            track,
            past_idx,
            current_index,
        )
        if kept_past is None:
            return None

        if (
            self.split_info["indexing"] == "windowed"
            and track_index not in target_indices
        ):
            return None

        kept_future = self.consecutive_agent_future_indices(
            future_idx,
            lambda index: self._state_valid(track, index),
        )
        if self.has_future and len(kept_future) < self.required_pred_len:
            return None

        raw_class = self._agent_type_name(track.object_type)
        target_agent = track_index in target_indices
        current_state = track.states[current_index]

        return {
            "track_id": f"{scenario.scenario_id}#{track.id}",
            "agent_class": to_canonical(raw_class, self.category_mapping),
            "target_agent": target_agent,
            "use_as_context": True,        # every agent is usable as context
            "use_as_past": True,           # every emitted track has verified past
            "past_traj": [
                self._state_center(track.states[i]) for i in kept_past
            ],
            "past_heading": [
                float(getattr(track.states[i], "heading", 0.0))
                for i in kept_past
            ],
            "past_velocity": [
                object_velocity(track.states[i]) for i in kept_past
            ],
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
                "bbox": [
                    float(getattr(state, "center_x", 0.0)),
                    float(getattr(state, "center_y", 0.0)),
                    float(getattr(state, "center_z", 0.0)),
                    float(getattr(state, "length", 0.0)),
                    float(getattr(state, "width", 0.0)),
                    float(getattr(state, "height", 0.0)),
                ],
            }
        }

    # ------------------------------------------------------------------ #
    # Map handling                                                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _primary_lane_neighbor(neighbors):
        """Select the neighbor covering the longest part of a Waymo lane.

        Args:
            neighbors: Repeated Waymo lane-neighbor records.

        Returns:
            str or None: Selected neighboring lane identifier.
        """
        candidates = list(neighbors or [])
        if not candidates:
            return None
        neighbor = max(
            candidates,
            key=lambda item: (
                int(getattr(item, "self_end_index", 0))
                - int(getattr(item, "self_start_index", 0))
            ),
        )
        return str(neighbor.feature_id)

    @staticmethod
    def _stop_control_lane_ids(scenario):
        """Collect lanes associated with static Waymo stop signs.

        Args:
            scenario: Waymo Scenario proto.

        Returns:
            set[str]: Stop-controlled lane identifiers.
        """
        lane_ids = set()
        for feature in getattr(scenario, "map_features", []):
            if feature.WhichOneof("feature_data") != "stop_sign":
                continue
            lane_ids.update(
                str(lane_id)
                for lane_id in getattr(feature.stop_sign, "lane", [])
            )

        return lane_ids

    def _build_map_data(self, scenario):
        """Convert one scenario's map features to the canonical map contract.

        Args:
            scenario: Waymo Scenario proto.

        Returns:
            dict: Canonical map data containing lanes, polygons, and polylines.
        """
        lanes, polygons, polylines = [], [], []
        controlled_lanes = self._stop_control_lane_ids(scenario)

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
                        "left_neighbor": self._primary_lane_neighbor(
                            getattr(data, "left_neighbors", [])
                        ),
                        "right_neighbor": self._primary_lane_neighbor(
                            getattr(data, "right_neighbors", [])
                        ),
                        "is_intersection": None,
                        "has_traffic_control": feature_id in controlled_lanes,
                        "turn_direction": None,
                    })
            elif feature_type == "crosswalk":
                polygon = points_from_proto(getattr(data, "polygon", []))
                if len(polygon) >= 3:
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

        retained_lane_ids = {lane["id"] for lane in lanes}
        for lane in lanes:
            lane["predecessors"] = [
                lane_id
                for lane_id in lane["predecessors"]
                if lane_id in retained_lane_ids
            ]
            lane["successors"] = [
                lane_id
                for lane_id in lane["successors"]
                if lane_id in retained_lane_ids
            ]
            if lane["left_neighbor"] not in retained_lane_ids:
                lane["left_neighbor"] = None
            if lane["right_neighbor"] not in retained_lane_ids:
                lane["right_neighbor"] = None

        return {
            "available": any((lanes, polygons, polylines)),
            "coordinate_frame": "global",
            "lanes": lanes,
            "polygons": polygons,
            "polylines": polylines,
            "source": {
                "dataset": "waymo",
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
        if self.common_coordinates:
            return to_common_sample(sample, "waymo")
        return sample
