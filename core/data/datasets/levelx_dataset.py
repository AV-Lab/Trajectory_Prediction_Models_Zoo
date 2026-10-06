#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Recording-based readers for the LevelX, highD, and hetroD datasets."""

import csv
import math
import random
import xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .base_dataset import BaseTrajectoryDataset
from core.data.coordinates import configure_coordinates, to_common_sample
from core.utils.cache import get_lru, put_lru
from core.utils.categories import to_canonical
from core.utils.map_geometry import resample_polyline


LEVELX_LANE_DIRECTION_CORRECTIONS = {
    "ind": {
        "location2.osm": frozenset({
            "1088", "1090", "1093", "1170", "1171", "1180", "1181",
            "1182", "1188", "1209",
        }),
        "location3.osm": frozenset({"1082", "1083", "1084"}),
        "location4.osm": frozenset({"1034", "1037"}),
    },
    "roundd": {
        "location0.osm": frozenset({
            "3788", "3789", "3790", "3791", "3792", "3793", "3794",
            "3795", "3804", "3815", "3816", "3817", "3833", "3835",
            "3839", "3840", "3844", "3846", "3849", "3852", "3853",
            "3856", "3857", "3858", "3871",
        }),
        "location1.osm": frozenset({
            "1021", "1026", "1027", "1039", "1040", "1042", "1051",
            "1052", "1053", "1063", "1064", "1065", "1084",
        }),
        "location2.osm": frozenset({"1007", "1082"}),
    },
    "unid": {
        "location0.osm": frozenset({"1003"}),
    },
    "hetrod": {
        "3.osm": frozenset({
            "1138", "1139", "1140", "1141", "1142", "1143", "1144",
            "1145", "1216", "1217", "1219", "1220", "1221", "1222",
            "1223", "1224", "1225", "1226", "1298", "1299", "1300", "1301",
            "1303", "1304", "1305",
        }),
        "4.osm": frozenset({"1011", "1013", "1015", "1036", "1070"}),
        "5.osm": frozenset({
            "1003", "1004", "1031", "1034", "1043", "1052", "1064",
            "1066", "1091", "1095", "1100",
        }),
    },
}


class LevelXDataset(BaseTrajectoryDataset):
    """Unified lazy reader for four map-equipped LevelX trajectory datasets.

    Recording metadata and sample anchors are indexed eagerly, but the large
    trajectory CSV files are parsed only when a sample from that recording is
    requested. A bounded LRU cache keeps recently used recordings in memory.
    Dataset splits are assigned at recording level, so overlapping windows
    from one recording can never leak between train, validation, and test.

    Their Lanelet2 maps are converted into the unified map contract when map
    loading is requested.
    """

    # The same recording-local metric convention is inherited by highD and
    # hetroD. This label does not imply one shared origin across recordings.
    coordinate_frame = "local_metric"
    coordinate_units = "meters"

    VARIANTS = {
        "ind": "ind",
        "round": "roundd",
        "roundd": "roundd",
        "unid": "unid",
        "exid": "exid",
    }

    def _canonical_class(self, raw_class):
        """Map one exact native LevelX category through ``levelx.xml``.

        Args:
            raw_class: Native LevelX category string.

        Returns:
            Canonical TrajZoo category string.
        """
        return to_canonical(raw_class, self.category_mapping)

    def __init__(
        self,
        root,
        category_mapping,
        split,
        obs_len,
        pred_len,
        native_fps,
        sample_fps,
        split_seed,
        split_ratios,
        recording_cache_size,
        scene_origins,
        min_obs_len,
        min_pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        load_map,
        common_coordinates=False,
        source_selection=None,
    ):
        """Index recordings, split them, and build lazy sample references.

        Args:
            root: Dataset directory containing ``data`` and optional ``maps``.
            category_mapping: XML category-mapping filename stem.
            split: Recording-level partition name.
            obs_len: Full observation length including the current state.
            pred_len: Number of sampled future states.
            native_fps: Native trajectory frequency, or None when read from
                recording metadata.
            sample_fps: Frequency returned by the dataset.
            split_seed: Seed for deterministic recording-level partitioning.
            split_ratios: Train, validation, and test recording fractions.
            recording_cache_size: Number of parsed recording CSVs retained.
            scene_origins: Dataset/recording-specific coordinate origins.
            min_obs_len: Minimum accepted observation length.
            min_pred_len: Minimum accepted future length.
            sliding_window: Stride between consecutive sample anchors.
            sample_fraction: Deterministic fraction of selected recordings.
            sample_seed: Seed used for deterministic recording subsampling.
            load_map: Whether samples include converted Lanelet2 geometry.
            common_coordinates: Return the common metric, right-handed
                convention while preserving recording-local origins.

        Returns:
            None.
        """
        root = Path(root)
        self._initialize_recording_dataset(
            root=root,
            category_mapping=category_mapping,
            variant=self._detect_variant(root),
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=native_fps,
            sample_fps=sample_fps,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            split_seed=split_seed,
            split_ratios=split_ratios,
            recording_cache_size=recording_cache_size,
            load_map=load_map,
            common_coordinates=common_coordinates,
            source_profile="levelx",
            source_selection=source_selection,
        )
        self.scene_origins = list(scene_origins or [])
        self._validate_parameters()
        self._prepare_map_sources()
        self._index_recordings(self.root / "data")

    def _initialize_recording_dataset(
        self,
        root,
        category_mapping,
        variant,
        split,
        obs_len,
        pred_len,
        native_fps,
        sample_fps,
        min_obs_len,
        min_pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        split_seed,
        split_ratios,
        recording_cache_size,
        load_map,
        common_coordinates,
        source_profile,
        source_selection=None,
    ):
        """Initialize fields shared by LevelX-family recording datasets.

        Args:
            root: Native dataset root.
            category_mapping: XML category-mapping filename stem.
            variant: Normalized dataset variant name.
            split: Recording-level partition name.
            obs_len: Full observation length including the current state.
            pred_len: Maximum future length.
            native_fps: Fixed native frequency, or None for per-recording FPS.
            sample_fps: Frequency returned by the dataset.
            min_obs_len: Minimum accepted observation length.
            min_pred_len: Minimum accepted future length.
            sliding_window: Stride between consecutive sample anchors.
            sample_fraction: Deterministic fraction of selected recordings.
            sample_seed: Seed used for recording subsampling.
            split_seed: Seed used for recording-level partitioning.
            split_ratios: Train, validation, and test recording fractions.
            recording_cache_size: Number of parsed recordings retained.
            load_map: Whether map geometry may be loaded.
            common_coordinates: Whether to normalize completed samples.
            source_profile: Native coordinate convention for this reader.

        Returns:
            None.
        """
        self.root = Path(root)
        self.category_mapping = str(category_mapping)
        self.variant = str(variant)
        BaseTrajectoryDataset.__init__(
            self,
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=native_fps,
            sample_fps=sample_fps,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            source_selection=source_selection,
        )
        self.split = str(split)
        self.split_seed = int(split_seed)
        self.split_ratios = tuple(float(value) for value in split_ratios)
        self.recording_cache_size = int(recording_cache_size)
        self.load_map = bool(load_map)
        self.has_future = True
        self._recording_cache = OrderedDict()
        self._map_cache = {}
        configure_coordinates(self, common_coordinates, source_profile)

    def _prepare_map_sources(self):
        """Index configured scene origins and available map files once.

        Args:
            None.

        Returns:
            None.
        """
        self.scene_origin_by_recording = {}
        for entry in self.scene_origins:
            variants = {str(value).lower() for value in entry["variants"]}
            if self.variant not in variants:
                continue
            origin = [float(value) for value in entry["origin"]]
            for recording_id in entry["recordings"]:
                self.scene_origin_by_recording[int(recording_id)] = origin

        self._available_map_paths = (
            tuple(sorted((self.root / "maps").glob("**/*.osm")))
            if self.load_map
            else ()
        )

    def _index_recordings(self, data_path):
        """Discover, partition, subsample, and index native recordings.

        Args:
            data_path: Directory containing recording CSV files.

        Returns:
            None.
        """
        self.data_path = Path(data_path)
        if not self.data_path.is_dir():
            raise FileNotFoundError(
                f"{self.variant} recording directory not found: {self.data_path}"
            )
        recordings = self._discover_recordings()
        recordings = self._partition_recordings(recordings)
        # Include the available shared vector-map bundle regardless of whether
        # the current model loads maps. highD has no vector-map input.
        map_paths = (
            sorted((self.root / "maps").glob("**/*.osm"))
            if self.source_selection is not None and self.variant != "highd"
            else []
        )
        recordings = self.select_sources(
            recordings,
            [f"{self.variant}_{item['recording_id']}" for item in recordings],
            source_paths=[
                [
                    self.data_path / f"{item['prefix']}_recordingMeta.csv",
                    self.data_path / f"{item['prefix']}_tracksMeta.csv",
                    item["tracks_path"],
                    *map_paths,
                ]
                for item in recordings
            ],
        )
        recordings = self.select_fraction(recordings)
        self.recordings = {item["recording_id"]: item for item in recordings}
        self.samples = self._build_sample_references(recordings)

    @classmethod
    def _detect_variant(cls, root):
        """Infer the LevelX release variant from its dataset-root name.

        Args:
            root: Root directory supplied through ``data_path``.

        Returns:
            Normalized variant identifier used for schema and map handling.
        """
        directory_name = root.name.strip().lower().replace("-", "").replace("_", "")
        try:
            return cls.VARIANTS[directory_name]
        except KeyError as exc:
            raise ValueError(
                "Could not identify the LevelX dataset from directory "
                f"{root!s}. Expected inD, round/rounD, uniD, or exiD."
            ) from exc

    def _validate_recording_parameters(self):
        """Validate parameters shared by recording-based datasets.

        Args:
            None.

        Returns:
            None.
        """
        BaseTrajectoryDataset._validate_parameters(self)
        if self.split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test.")
        if len(self.split_ratios) != 3:
            raise ValueError("split_ratios must contain train, val, and test ratios.")
        if any(ratio <= 0.0 for ratio in self.split_ratios):
            raise ValueError("split_ratios values must be positive.")
        if not math.isclose(sum(self.split_ratios), 1.0):
            raise ValueError("split_ratios must sum to one.")
        if self.recording_cache_size <= 0:
            raise ValueError("recording_cache_size must be positive.")

    def _validate_parameters(self):
        """Validate shared recording and LevelX map parameters.

        Args:
            None.

        Returns:
            None.
        """
        self._validate_recording_parameters()
        for entry in getattr(self, "scene_origins", []):
            if not isinstance(entry, dict):
                raise ValueError("scene_origins entries must be dictionaries.")
            required = {"variants", "recordings", "origin"}
            if not required.issubset(entry):
                raise ValueError(
                    "scene_origins entries require variants, recordings, and origin."
                )
            origin = entry["origin"]
            if not isinstance(origin, (list, tuple)) or len(origin) != 2:
                raise ValueError("scene origin must contain exactly two coordinates.")

    def _scene_origin(self, recording_id):
        """Resolve the configured fixed coordinate origin for one recording.

        Args:
            recording_id: Numeric LevelX recording identifier.

        Returns:
            Two-coordinate origin list, or ``None`` when no fixed origin is
            configured for this dataset variant and recording.
        """
        origin = getattr(self, "scene_origin_by_recording", {}).get(
            int(recording_id)
        )
        return None if origin is None else list(origin)

    @staticmethod
    def _read_single_row(path):
        """Read the only data row from a recording metadata CSV.

        Args:
            path: Metadata CSV path.

        Returns:
            Dictionary containing the first data row.
        """
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            row = next(csv.DictReader(file), None)
        if row is None:
            raise ValueError(f"Recording metadata file is empty: {path}")
        return row

    @staticmethod
    def _read_rows(path):
        """Read all dictionaries from a small metadata CSV.

        Args:
            path: CSV path.

        Returns:
            List of row dictionaries.
        """
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def _discover_recordings(self):
        """Discover complete recording quartets and their track metadata.

        Args:
            None.

        Returns:
            Recording dictionaries ordered by numeric identifier.
        """
        recordings = []
        for metadata_path in sorted(self.data_path.glob("*_recordingMeta.csv")):
            prefix = metadata_path.name.split("_", 1)[0]
            tracks_path = self.data_path / f"{prefix}_tracks.csv"
            tracks_meta_path = self.data_path / f"{prefix}_tracksMeta.csv"
            if not tracks_path.is_file() or not tracks_meta_path.is_file():
                raise FileNotFoundError(
                    f"Incomplete LevelX recording {prefix} under {self.data_path}."
                )
            recording_meta = self._read_single_row(metadata_path)
            track_meta = self._parse_track_metadata(tracks_meta_path)
            raw_classes = {item["raw_class"] for item in track_meta}
            for raw_class in sorted(raw_classes):
                self._canonical_class(raw_class)
            recording_id = int(recording_meta.get("recordingId", recording_meta.get("id")))
            recording = {
                "recording_id": recording_id,
                "prefix": prefix,
                "tracks_path": tracks_path,
                "recording_meta": recording_meta,
                "track_meta": track_meta,
            }
            if self.load_map:
                recording["map_path"] = self._find_map_path(recording)
            recordings.append(recording)
        if not recordings:
            raise FileNotFoundError(
                f"No LevelX recording metadata found under {self.data_path}."
            )
        return sorted(recordings, key=lambda item: item["recording_id"])

    def _parse_track_metadata(self, path):
        """Normalize one standard LevelX track-metadata file.

        Args:
            path: ``tracksMeta.csv`` path.

        Returns:
            Track metadata dictionaries with common field names.
        """
        records = []
        for row in self._read_rows(path):
            records.append({
                "track_id": int(row["trackId"]),
                "initial_frame": int(row["initialFrame"]),
                "final_frame": int(row["finalFrame"]),
                "raw_class": row["class"].strip(),
                "length": float(row["length"]),
                "width": float(row["width"]),
            })
        return records

    def _partition_recordings(self, recordings):
        """Select one deterministic recording-level dataset partition.

        Args:
            recordings: Complete ordered recording dictionaries.

        Returns:
            Recording dictionaries belonging to ``self.split``.
        """
        shuffled = list(recordings)
        random.Random(self.split_seed).shuffle(shuffled)
        count = len(shuffled)
        train_ratio, val_ratio, _ = self.split_ratios
        train_stop = max(1, int(count * train_ratio))
        val_count = max(1, int(count * val_ratio))
        val_stop = min(count, train_stop + val_count)
        partitions = {
            "train": shuffled[:train_stop],
            "val": shuffled[train_stop:val_stop],
            "test": shuffled[val_stop:],
        }
        selected = partitions[self.split]
        if not selected:
            raise ValueError(
                f"Recording ratios leave the {self.split!r} split empty."
            )
        return sorted(selected, key=lambda item: item["recording_id"])

    def _build_sample_references(self, recordings):
        """Index sample anchors that contain at least one supervised target.

        Args:
            recordings: Selected recording dictionaries.

        Returns:
            Scene-index dictionaries containing the recording and frame IDs.
        """
        references = []
        required_past = self.required_obs_len - 1
        for recording in recordings:
            tracks = recording["track_meta"]
            native_fps, _ = self._recording_fps(recording)
            sample_times = self._recording_sample_times(recording)
            for current_index in self.current_scene_indices(len(sample_times)):
                current_time = float(sample_times[current_index])
                past_start = float(sample_times[current_index - required_past])
                required_end = float(
                    sample_times[current_index + self.required_pred_len]
                )
                eligible = [
                    item for item in tracks
                    if item["initial_frame"] / native_fps <= past_start + 1e-9
                    and item["final_frame"] / native_fps >= required_end - 1e-9
                ]
                recording_id = recording["recording_id"]
                if eligible:
                    references.append({
                        "scenario_id": f"{self.variant}_{recording_id}",
                        "scene_id": str(current_index),
                        "recording_id": recording_id,
                        "current_index": current_index,
                        "current_time": current_time,
                    })
        return references

    def _recording_fps(self, recording):
        """Resolve native and sampled frequencies for one recording.

        Args:
            recording: Recording dictionary containing `frameRate` metadata.

        Returns:
            tuple[float, float]: Resolved native and sampled frequencies.
        """
        return self._resolve_fps(
            float(recording["recording_meta"]["frameRate"])
        )

    def _recording_sample_times(self, recording):
        """Build the exact sampled timeline spanning one recording.

        Args:
            recording: Recording dictionary with track and frame-rate metadata.

        Returns:
            np.ndarray: Uniform sample timestamps in seconds.
        """
        native_fps, _ = self._recording_fps(recording)
        tracks = recording["track_meta"]
        first_frame = min(item["initial_frame"] for item in tracks)
        final_frame = max(item["final_frame"] for item in tracks)
        native_times = np.arange(
            first_frame,
            final_frame + 1,
            dtype=float,
        ) / native_fps
        return self._resampled_timestamps(native_times, native_fps=native_fps)

    def _load_recording_tracks(self, recording):
        """Load one large tracks CSV into compact per-track NumPy arrays.

        Args:
            recording: Recording descriptor containing the trajectory path.

        Returns:
            Dictionary keyed by integer track identifier.
        """
        recording_id = recording["recording_id"]
        cached = get_lru(self._recording_cache, recording_id)
        if cached is not None:
            return cached

        columns = {}
        with recording["tracks_path"].open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            for row in csv.DictReader(file):
                state = self._parse_track_state(row)
                track = columns.setdefault(
                    state["track_id"],
                    {
                        "frames": [],
                        "centers": [],
                        "headings": [],
                        "velocities": [],
                        "accelerations": [],
                    },
                )
                track["frames"].append(state["frame"])
                track["centers"].append(state["center"])
                track["headings"].append(state["heading"])
                track["velocities"].append(state["velocity"])
                track["accelerations"].append(state.get("acceleration"))

        parsed = {}
        for track_id, track in columns.items():
            order = np.argsort(np.asarray(track["frames"], dtype=np.int64))
            parsed[track_id] = {
                "frames": np.asarray(track["frames"], dtype=np.int64)[order],
                "centers": np.asarray(track["centers"], dtype=np.float64)[order],
                "headings": np.asarray(track["headings"], dtype=np.float64)[order],
                "velocities": np.asarray(track["velocities"], dtype=np.float64)[order],
                "accelerations": [
                    track["accelerations"][index] for index in order
                ],
            }
        put_lru(
            self._recording_cache,
            recording_id,
            parsed,
            self.recording_cache_size,
        )
        return parsed

    def _parse_track_state(self, row):
        """Normalize one standard LevelX trajectory row.

        Args:
            row: Raw CSV dictionary.

        Returns:
            Common state dictionary containing frame, position, heading, and
            velocity.
        """
        return {
            "track_id": int(row["trackId"]),
            "frame": int(row["frame"]),
            "center": [float(row["xCenter"]), float(row["yCenter"])],
            "heading": math.atan2(
                math.sin(math.radians(float(row["heading"]))),
                math.cos(math.radians(float(row["heading"]))),
            ),
            "velocity": [float(row["xVelocity"]), float(row["yVelocity"])],
            "acceleration": [
                float(row["xAcceleration"]),
                float(row["yAcceleration"]),
            ],
        }

    def _states_at(self, track, sample_times, native_fps):
        """Interpolate a track at requested sampled timestamps.

        Args:
            track: Parsed native trajectory arrays.
            sample_times: Requested timestamps in seconds.
            native_fps: Native frequency of the recording.

        Returns:
            list[dict or None]: Interpolated states. Times outside the track's
                lifetime return None and are never extrapolated.
        """
        sample_times = np.asarray(sample_times, dtype=float)
        states = [None for _ in sample_times]
        source_times = track["frames"].astype(float) / native_fps
        valid_indices = [
            index for index, sample_time in enumerate(sample_times)
            if source_times[0] - 1e-9 <= sample_time <= source_times[-1] + 1e-9
        ]
        if not valid_indices:
            return states

        valid_times = sample_times[valid_indices]
        centers = self._resample_positions(
            source_times,
            track["centers"],
            valid_times,
        )
        headings = self._resample_headings(
            source_times,
            track["headings"],
            valid_times,
        )
        velocities = self.resample_vector_features(
            source_times,
            track["velocities"],
            valid_times,
        )
        accelerations = self.resample_vector_features(
            source_times,
            track["accelerations"],
            valid_times,
        )
        for offset, output_index in enumerate(valid_indices):
            states[output_index] = {
                "center": centers[offset].tolist(),
                "heading": headings[offset],
                "velocity": velocities[offset],
                "acceleration": accelerations[offset],
            }
        return states

    def _build_object(
        self,
        metadata,
        track,
        current_time,
        native_fps,
        sample_fps,
    ):
        """Build one unified agent with verified complete observation history.

        Args:
            metadata: Normalized track metadata.
            track: Parsed trajectory arrays.
            current_time: Sample anchor timestamp in seconds.
            native_fps: Native frequency of the recording.
            sample_fps: Frequency of the sampled trajectory.

        Returns:
            Unified object dictionary, or ``None`` if the required observation
            or future data is incomplete.
        """
        past_times = [
            current_time - offset / sample_fps
            for offset in range(self.obs_len - 1, 0, -1)
        ]
        future_times = [
            current_time + offset / sample_fps
            for offset in range(1, self.pred_len + 1)
        ]
        requested_times = [*past_times, current_time, *future_times]
        states = self._states_at(track, requested_times, native_fps)
        past_candidates = states[: self.obs_len - 1]
        current_state = states[self.obs_len - 1]
        if current_state is None:
            return None

        kept_past = self.consecutive_agent_past_indices(
            range(len(past_candidates)),
            lambda index: past_candidates[index] is not None,
        )
        if kept_past is None:
            return None
        past_states = [past_candidates[index] for index in kept_past]

        future_candidates = states[self.obs_len:]
        kept_future = self.consecutive_agent_future_indices(
            range(len(future_candidates)),
            lambda index: future_candidates[index] is not None,
        )
        future_states = [future_candidates[index] for index in kept_future]
        if len(future_states) < self.required_pred_len:
            return None

        center = current_state["center"]
        return {
            "track_id": str(metadata["track_id"]),
            "agent_class": self._canonical_class(metadata["raw_class"]),
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [state["center"] for state in past_states],
            "past_heading": [state["heading"] for state in past_states],
            "past_velocity": [state["velocity"] for state in past_states],
            "past_acceleration": [state["acceleration"] for state in past_states],
            "current_state": {
                "center": center,
                "heading": current_state["heading"],
                "velocity": current_state["velocity"],
                "acceleration": current_state["acceleration"],
                "bbox": [
                    center[0],
                    center[1],
                    0.0,
                    metadata["length"],
                    metadata["width"],
                    0.0,
                ],
            },
            "future_traj": [state["center"] for state in future_states],
            "future_heading": [state["heading"] for state in future_states],
            "future_velocity": [state["velocity"] for state in future_states],
            "future_acceleration": [state["acceleration"] for state in future_states],
            "metadata": {"raw_class": metadata["raw_class"]},
        }

    def __getitem__(self, index):
        """Materialize one indexed LevelX trajectory window.

        Args:
            index: Dataset sample index.

        Returns:
            Unified, tagged scene sample.
        """
        reference = self.samples[index]
        recording_id = reference["recording_id"]
        current_index = reference["current_index"]
        current_time = reference["current_time"]
        recording = self.recordings[recording_id]
        native_fps, sample_fps = self._recording_fps(recording)
        tracks = self._load_recording_tracks(recording)
        objects = []
        for metadata in recording["track_meta"]:
            if metadata["initial_frame"] / native_fps > current_time + 1e-9:
                continue
            track = tracks.get(metadata["track_id"])
            if track is None:
                continue
            obj = self._build_object(
                metadata,
                track,
                current_time,
                native_fps,
                sample_fps,
            )
            if obj is not None:
                objects.append(obj)
        objects.sort(key=lambda item: int(item["track_id"]))
        sample = {
            "sample_id": f"{self.variant}_{recording_id}_{current_index}",
            "scenario_id": f"{self.variant}_{recording_id}",
            "scene_id": str(current_index),
            "ego_state": None,
            "sensors_data": None,
            "map_data": self._map_data(recording) if self.load_map else None,
            "metadata": {
                "dataset": self.variant,
                "split": self.split,
                "recording_id": recording_id,
                "location_id": int(recording["recording_meta"]["locationId"]),
                "sample_index": current_index,
                "source_frame": current_time * native_fps,
                "timestamp_seconds": current_time,
                **self._sampling_metadata(native_fps),
                "scene_origin": self._scene_origin(recording_id),
            },
            "objects": objects,
        }
        if self.common_coordinates:
            return to_common_sample(sample, self.coordinate_source_profile)
        return sample

    def _map_data(self, recording):
        """Load and cache the Lanelet2 map aligned to one recording origin.

        Args:
            recording: Recording descriptor with location and UTM metadata.

        Returns:
            Unified map dictionary.
        """
        map_path = recording["map_path"]
        metadata = recording["recording_meta"]
        cache_key = (
            str(map_path),
            float(metadata["xUtmOrigin"]),
            float(metadata["yUtmOrigin"]),
        )
        if cache_key not in self._map_cache:
            self._map_cache[cache_key] = self._parse_lanelet_map(
                map_path,
                float(metadata["xUtmOrigin"]),
                float(metadata["yUtmOrigin"]),
            )
        return self._map_cache[cache_key]

    def _find_map_path(self, recording):
        """Resolve the Lanelet2 file for a recording location and variant.

        Args:
            recording: Recording descriptor.

        Returns:
            Matching OSM map path.
        """
        location_id = int(recording["recording_meta"]["locationId"])
        candidates = self._available_map_paths
        matching = []
        for path in candidates:
            parent_prefix = path.parent.name.split("_", 1)[0]
            stem_digits = "".join(character for character in path.stem if character.isdigit())
            if parent_prefix.isdigit() and int(parent_prefix) == location_id:
                matching.append(path)
            elif stem_digits and int(stem_digits) == location_id:
                matching.append(path)
        if self.variant == "ind" and location_id == 1:
            construction = 11 <= recording["recording_id"] <= 17
            matching = [
                path for path in matching
                if ("construction" in str(path).lower()) == construction
            ]
        if len(matching) != 1:
            raise FileNotFoundError(
                f"Expected one Lanelet2 map for {self.variant} location "
                f"{location_id}, found {matching}."
            )
        return matching[0]

    def _parse_lanelet_map(self, path, x_origin, y_origin):
        """Convert one geodetic Lanelet2 OSM file to the unified map contract.

        Args:
            path: Lanelet2 OSM path.
            x_origin: Recording UTM x origin in metres.
            y_origin: Recording UTM y origin in metres.

        Returns:
            Unified map dictionary aligned with metric trajectory coordinates.
        """
        try:
            from pyproj import Transformer
        except ImportError as exc:
            raise ImportError(
                "Loading LevelX maps requires pyproj for WGS84-to-UTM conversion."
            ) from exc

        root = ET.parse(path).getroot()
        raw_nodes = {
            element.get("id"): (
                float(element.get("lon")),
                float(element.get("lat")),
            )
            for element in root.findall("node")
        }
        mean_lon = sum(value[0] for value in raw_nodes.values()) / len(raw_nodes)
        mean_lat = sum(value[1] for value in raw_nodes.values()) / len(raw_nodes)
        zone = int((mean_lon + 180.0) // 6.0) + 1
        epsg = (32600 if mean_lat >= 0.0 else 32700) + zone
        transformer = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{epsg}", always_xy=True
        )
        nodes = {}
        for node_id, (longitude, latitude) in raw_nodes.items():
            x_coord, y_coord = transformer.transform(longitude, latitude)
            nodes[node_id] = [x_coord - x_origin, y_coord - y_origin]

        ways = {}
        for element in root.findall("way"):
            node_ids = [child.get("ref") for child in element.findall("nd")]
            points = [nodes[node_id] for node_id in node_ids if node_id in nodes]
            tags = {
                child.get("k"): child.get("v")
                for child in element.findall("tag")
            }
            ways[element.get("id")] = {
                "node_ids": node_ids,
                "points": points,
                "tags": tags,
            }

        relations = []
        controlled_lanelets = set()
        for element in root.findall("relation"):
            tags = {
                child.get("k"): child.get("v")
                for child in element.findall("tag")
            }
            members = [
                {
                    "type": child.get("type"),
                    "ref": child.get("ref"),
                    "role": child.get("role"),
                }
                for child in element.findall("member")
            ]
            relations.append({"id": element.get("id"), "tags": tags, "members": members})
            if tags.get("type") == "regulatory_element":
                controlled_lanelets.update(
                    member["ref"]
                    for member in members
                    if member["type"] == "relation"
                    and member["role"] in {"right_of_way", "yield"}
                )

        lane_work = []
        polygons = []
        used_boundary_ways = set()
        for relation in relations:
            if relation["tags"].get("type") != "lanelet":
                continue
            member_by_role = {
                member["role"]: member["ref"]
                for member in relation["members"]
                if member["type"] == "way"
            }
            left_id = member_by_role.get("left")
            right_id = member_by_role.get("right")
            left_way = ways.get(left_id, {})
            right_way = ways.get(right_id, {})
            left = left_way.get("points", [])
            right = right_way.get("points", [])
            if len(left) < 2 or len(right) < 2:
                continue
            left_node_ids = list(left_way.get("node_ids", ()))
            right_node_ids = list(right_way.get("node_ids", ()))
            used_boundary_ways.update((left_id, right_id))
            count = max(len(left), len(right), 2)
            left_points = resample_polyline(left, count)
            right_points = resample_polyline(right, count)
            direct = np.linalg.norm(left_points[0] - right_points[0]) + np.linalg.norm(
                left_points[-1] - right_points[-1]
            )
            reversed_cost = np.linalg.norm(
                left_points[0] - right_points[-1]
            ) + np.linalg.norm(left_points[-1] - right_points[0])
            if reversed_cost < direct:
                right_points = right_points[::-1]
                right_node_ids.reverse()
            subtype = relation["tags"].get("subtype", "")
            if subtype == "crosswalk":
                polygon = np.concatenate((left_points, right_points[::-1]), axis=0)
                polygons.append({
                    "id": str(relation["id"]),
                    "type": "crosswalk",
                    "polygon": polygon.tolist(),
                })
                continue
            if subtype not in {
                "road",
                "bicycle_lane",
                "highway",
                "emergency_lane",
            }:
                continue
            centerline = 0.5 * (left_points + right_points)
            lane_work.append({
                "id": str(relation["id"]),
                "centerline": centerline,
                "left_way": left_id,
                "right_way": right_id,
                "start_nodes": (left_node_ids[0], right_node_ids[0]),
                "end_nodes": (left_node_ids[-1], right_node_ids[-1]),
                "predecessors": [],
                "successors": [],
                "left_neighbor": None,
                "right_neighbor": None,
                "is_intersection": None,
                "has_traffic_control": (
                    True if relation["id"] in controlled_lanelets else None
                ),
                "turn_direction": self._turn_direction(centerline),
            })

        corrected_lane_ids = self._apply_lane_direction_corrections(
            lane_work, path
        )
        topology_diagnostics = self._connect_lanelets(lane_work)
        polylines = []
        for way_id in used_boundary_ways:
            way = ways.get(way_id)
            if way is None or len(way["points"]) < 2:
                continue
            subtype = way["tags"].get("subtype", "")
            geometry_type = (
                "road_edge"
                if subtype in {"road_border", "curbstone", "guard_rail"}
                else "road_line"
            )
            polylines.append({
                "id": str(way_id),
                "type": geometry_type,
                "polyline": way["points"],
            })

        lanes = []
        for lane in lane_work:
            output = dict(lane)
            output.pop("left_way")
            output.pop("right_way")
            output.pop("start_nodes")
            output.pop("end_nodes")
            output["centerline"] = output["centerline"].tolist()
            lanes.append(output)
        return {
            "available": bool(lanes or polygons or polylines),
            "coordinate_frame": "local_metric",
            "lanes": lanes,
            "polygons": polygons,
            "polylines": polylines,
            "source": {
                "dataset": self.variant,
                "format": "lanelet2",
                "path": str(path),
                "direction_corrections": corrected_lane_ids,
                "topology": topology_diagnostics,
            },
        }

    @staticmethod
    def _turn_direction(centerline):
        """Infer coarse turn direction from the first and last lane segments.

        Args:
            centerline: Lane centerline ``[P,2]``.

        Returns:
            ``left``, ``right``, or ``none``.
        """
        if len(centerline) < 3:
            return "none"
        start = centerline[1] - centerline[0]
        end = centerline[-1] - centerline[-2]
        cross = start[0] * end[1] - start[1] * end[0]
        dot = float(np.dot(start, end))
        angle = math.atan2(float(cross), dot)
        if angle > 0.35:
            return "left"
        if angle < -0.35:
            return "right"
        return "none"

    def _connect_lanelets(self, lanes):
        """Derive directed topology from Lanelet2 boundary-node continuity.

        Args:
            lanes: Mutable intermediate lane dictionaries.

        Returns:
            None.
        """
        left_boundary_lanes = {}
        right_boundary_lanes = {}
        start_nodes = {}
        exact_edges = []

        for lane_index, lane in enumerate(lanes):
            left_boundary_lanes.setdefault(lane["left_way"], []).append(lane_index)
            right_boundary_lanes.setdefault(lane["right_way"], []).append(lane_index)
            start_nodes.setdefault(
                frozenset(lane["start_nodes"]), []
            ).append(lane_index)

        for lane_index, lane in enumerate(lanes):
            left_candidates = [
                index
                for index in right_boundary_lanes.get(lane["left_way"], [])
                if index != lane_index
            ]
            if left_candidates:
                lane["left_neighbor"] = lanes[left_candidates[-1]]["id"]

            right_candidates = [
                index
                for index in left_boundary_lanes.get(lane["right_way"], [])
                if index != lane_index
            ]
            if right_candidates:
                lane["right_neighbor"] = lanes[right_candidates[-1]]["id"]

            source_direction = self._lane_endpoint_direction(
                lane["centerline"], at_end=True
            )
            for candidate_index in start_nodes.get(
                frozenset(lane["end_nodes"]), ()
            ):
                if candidate_index == lane_index:
                    continue
                candidate_direction = self._lane_endpoint_direction(
                    lanes[candidate_index]["centerline"], at_end=False
                )
                if float(np.dot(source_direction, candidate_direction)) >= 0.0:
                    lane["successors"].append(lanes[candidate_index]["id"])
                    lanes[candidate_index]["predecessors"].append(lane["id"])
                    exact_edges.append((lane["id"], lanes[candidate_index]["id"]))

        for lane in lanes:
            lane["predecessors"] = sorted(set(lane["predecessors"]))
            lane["successors"] = sorted(set(lane["successors"]))
        return {
            "method": "boundary_nodes_with_direction",
            "edge_count": len(set(exact_edges)),
        }

    def _apply_lane_direction_corrections(self, lanes, map_path):
        """Apply fixed, audited direction corrections before topology build."""
        lane_ids = LEVELX_LANE_DIRECTION_CORRECTIONS.get(
            self.variant, {}
        ).get(Path(map_path).name, frozenset())
        corrected = []
        for lane in lanes:
            if lane["id"] not in lane_ids:
                continue
            self._reverse_lanelet(lane)
            corrected.append(lane["id"])
        return sorted(corrected)

    def _reverse_lanelet(self, lane):
        """Invert one lanelet while preserving boundary semantics."""
        start_nodes = lane["start_nodes"]
        end_nodes = lane["end_nodes"]
        lane["centerline"] = lane["centerline"][::-1].copy()
        lane["left_way"], lane["right_way"] = (
            lane["right_way"], lane["left_way"]
        )
        lane["start_nodes"] = (end_nodes[1], end_nodes[0])
        lane["end_nodes"] = (start_nodes[1], start_nodes[0])
        lane["turn_direction"] = self._turn_direction(lane["centerline"])

    @staticmethod
    def _lane_endpoint_direction(centerline, at_end):
        """Return a unit tangent at one end of a lane centerline."""
        centerline = np.asarray(centerline, dtype=np.float64)
        differences = np.diff(centerline, axis=0)
        if at_end:
            differences = differences[::-1]
        for difference in differences:
            norm = float(np.linalg.norm(difference))
            if norm > 1.0e-9:
                return difference / norm
        return np.zeros((2,), dtype=np.float64)


class HighDDataset(LevelXDataset):
    """Lazy native reader for the trajectory-only highD highway dataset.

    HighD shares LevelX recording discovery, partitioning, temporal sampling,
    object construction, and bounded CSV caching. It overrides only the native
    CSV schema and rejects map loading because highD provides no vector map.
    """

    def __init__(
        self,
        root,
        category_mapping,
        split,
        obs_len,
        pred_len,
        native_fps,
        sample_fps,
        split_seed,
        split_ratios,
        recording_cache_size,
        min_obs_len,
        min_pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        load_map,
        common_coordinates=False,
        source_selection=None,
    ):
        """Index highD recordings and construct lazy trajectory windows.

        Args:
            root: highD directory containing the native ``data`` folder.
            category_mapping: XML category-mapping filename stem.
            split: Recording-level ``train``, ``val``, or ``test`` partition.
            obs_len: Full observation length including the current state.
            pred_len: Number of sampled future states.
            native_fps: Frequency of native trajectory states.
            sample_fps: Frequency returned by the dataset.
            split_seed: Seed for deterministic recording-level partitioning.
            split_ratios: Train, validation, and test recording fractions.
            recording_cache_size: Number of parsed recording CSVs retained.
            min_obs_len: Minimum accepted observation length.
            min_pred_len: Minimum accepted future length.
            sliding_window: Stride between consecutive sample anchors.
            sample_fraction: Deterministic fraction of selected recordings.
            sample_seed: Seed used for deterministic recording subsampling.
            load_map: Must be false because highD provides no vector map.
            common_coordinates: Reflect native y-down metric coordinates into
                the common right-handed convention.

        Returns:
            None.
        """
        self._initialize_recording_dataset(
            root=Path(root),
            category_mapping=category_mapping,
            variant="highd",
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=native_fps,
            sample_fps=sample_fps,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            split_seed=split_seed,
            split_ratios=split_ratios,
            recording_cache_size=recording_cache_size,
            load_map=load_map,
            common_coordinates=common_coordinates,
            source_profile="highd",
            source_selection=source_selection,
        )
        self._validate_parameters()
        self._index_recordings(self.root / "data")

    def _validate_parameters(self):
        """Validate highD temporal, split, cache, and map parameters.

        Args:
            None.

        Returns:
            None.
        """
        self._validate_recording_parameters()
        if self.load_map:
            raise ValueError("highD does not provide a vector map.")

    def _parse_track_metadata(self, path):
        """Normalize one native highD track-metadata file.

        Args:
            path: Native ``tracksMeta.csv`` path.

        Returns:
            Track metadata dictionaries with the shared internal field names.
        """
        records = []
        for row in self._read_rows(path):
            records.append({
                "track_id": int(row["id"]),
                "initial_frame": int(row["initialFrame"]),
                "final_frame": int(row["finalFrame"]),
                "raw_class": row["class"].strip(),
                "length": float(row["width"]),
                "width": float(row["height"]),
            })
        return records

    def _parse_track_state(self, row):
        """Normalize one native highD trajectory row.

        Args:
            row: Raw highD CSV dictionary.

        Returns:
            State dictionary containing center, inferred heading, velocity,
            and native acceleration in the shared trajectory format.
        """
        velocity = [float(row["xVelocity"]), float(row["yVelocity"])]
        center = [
            float(row["x"]) + 0.5 * float(row["width"]),
            float(row["y"]) + 0.5 * float(row["height"]),
        ]
        speed = math.hypot(*velocity)
        heading = math.atan2(velocity[1], velocity[0]) if speed > 0.0 else 0.0
        return {
            "track_id": int(row["id"]),
            "frame": int(row["frame"]),
            "center": center,
            "heading": heading,
            "velocity": velocity,
            "acceleration": [
                float(row["xAcceleration"]),
                float(row["yAcceleration"]),
            ],
        }


class HetroDDataset(LevelXDataset):
    """Lazy native reader for the complete hetroD recording collection.

    HetroD uses the automatically processed recording CSVs rather than the
    challenge package of pre-cut ScenarioNet samples. It shares the LevelX
    trajectory schema and converts its Lanelet2 maps into the canonical map
    contract when map loading is enabled.
    """

    def __init__(
        self,
        root,
        category_mapping,
        split,
        obs_len,
        pred_len,
        native_fps,
        sample_fps,
        split_seed,
        split_ratios,
        recording_cache_size,
        min_obs_len,
        min_pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        load_map,
        common_coordinates=False,
        source_selection=None,
    ):
        """Discover native recordings and construct lazy temporal windows.

        Args:
            root: Directory containing the native hetroD release, directly or
                inside the downloaded top-level hetroD directory.
            category_mapping: XML category-mapping filename stem.
            split: Recording-level ``train``, ``val``, or ``test`` partition.
            obs_len: Full observation length including the current state.
            pred_len: Number of sampled future states.
            native_fps: Native frequency, or None to use recording metadata.
            sample_fps: Frequency returned by the dataset.
            split_seed: Seed for deterministic recording-level partitioning.
            split_ratios: Train, validation, and test recording fractions.
            recording_cache_size: Number of parsed recording CSVs retained.
            min_obs_len: Minimum accepted observation length.
            min_pred_len: Minimum accepted future length.
            sliding_window: Stride between consecutive sample anchors.
            sample_fraction: Deterministic fraction of selected recordings.
            sample_seed: Seed used for deterministic recording subsampling.
            load_map: Whether samples include converted Lanelet2 geometry.
            common_coordinates: Return the common metric, right-handed
                convention while preserving recording-local origins.

        Returns:
            None.
        """
        load_map = bool(load_map)
        native_root = self._find_native_release(
            Path(root),
            require_map=load_map,
        )
        self._initialize_recording_dataset(
            root=native_root,
            category_mapping=category_mapping,
            variant="hetrod",
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=native_fps,
            sample_fps=sample_fps,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            split_seed=split_seed,
            split_ratios=split_ratios,
            recording_cache_size=recording_cache_size,
            load_map=load_map,
            common_coordinates=common_coordinates,
            source_profile="hetrod",
            source_selection=source_selection,
        )
        self.scene_origins = []
        self._validate_parameters()
        self._prepare_map_sources()
        self._index_recordings(
            self.root / "data" / "01_automated_processing"
        )

    @staticmethod
    def _find_native_release(root, require_map):
        """Resolve the directory containing native hetroD data and maps.

        Args:
            root: User-supplied dataset root.
            require_map: Whether the release must include a maps directory.

        Returns:
            Native release directory containing the automated trajectory data
            and, when requested, a maps directory.
        """
        release_name = "hetroD-dataset-v1.0-without-Loc2"
        candidates = [root, root / release_name]
        matches = [
            candidate
            for candidate in candidates
            if (candidate / "data" / "01_automated_processing").is_dir()
            and (not require_map or (candidate / "maps").is_dir())
        ]
        unique_matches = list(dict.fromkeys(matches))
        if len(unique_matches) != 1:
            map_requirement = " and maps" if require_map else ""
            raise FileNotFoundError(
                "Expected one native hetroD release containing "
                f"data/01_automated_processing{map_requirement} under "
                f"{root}, found {unique_matches}."
            )
        return unique_matches[0]
