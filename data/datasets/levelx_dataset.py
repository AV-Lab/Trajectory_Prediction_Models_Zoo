#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Unified reader for the map-equipped inD, rounD, uniD, and exiD data."""

import csv
import math
import random
import xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .base_dataset import BaseTrajectoryDataset
from .categories import CANONICAL_CLASSES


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

    DATASET_NAME = "levelx"
    MAPPING_FILENAME = "levelx.xml"
    VARIANTS = {
        "ind": "ind",
        "round": "roundd",
        "roundd": "roundd",
        "unid": "unid",
        "exid": "exid",
    }

    def _load_class_mapping(self):
        """Load and validate the unified LevelX native-category mapping.

        Args:
            None.

        Returns:
            Dictionary mapping exact LevelX labels to canonical labels.
        """
        mapping_path = Path(__file__).with_name("mappings") / self.MAPPING_FILENAME
        try:
            root = ET.parse(mapping_path).getroot()
        except ET.ParseError as exc:
            raise ValueError(
                f"Could not parse category mapping XML: {mapping_path}"
            ) from exc
        mapping = {}
        for element in root.findall(".//class"):
            raw_class = element.get("raw")
            canonical_class = element.get("canonical")
            if raw_class is None or canonical_class is None:
                raise ValueError(
                    f"Every class in {mapping_path} needs raw and canonical attributes."
                )
            if canonical_class not in CANONICAL_CLASSES:
                raise ValueError(
                    f"Unsupported canonical category {canonical_class!r} in "
                    f"{mapping_path}."
                )
            if raw_class in mapping and mapping[raw_class] != canonical_class:
                raise ValueError(
                    f"Conflicting mapping for {raw_class!r} in {mapping_path}."
                )
            mapping[raw_class] = canonical_class
        if not mapping:
            raise ValueError(f"Category mapping contains no classes: {mapping_path}")
        return mapping

    def _canonical_class(self, raw_class):
        """Map one exact native LevelX category through ``levelx.xml``.

        Args:
            raw_class: Native LevelX category string.

        Returns:
            Canonical TrajZoo category string.
        """
        try:
            return self.class_mapping[str(raw_class)]
        except KeyError as exc:
            raise ValueError(
                f"{self.variant} category mapping does not cover {raw_class!r}."
            ) from exc

    def __init__(
        self,
        root,
        split,
        obs_len,
        pred_len,
        frame_step,
        split_seed,
        train_ratio,
        val_ratio,
        recording_cache_size,
        map_connection_tolerance,
        scene_origins,
        focal_agent_samples,
        neighbor_radius,
        max_neighbors,
        load_map,
        **kwargs,
    ):
        """Index recordings, split them, and build lazy sample references.

        Args:
            root: Dataset directory containing ``data`` and optional ``maps``.
            split: Recording-level partition name.
            obs_len: Full observation length including the current state.
            pred_len: Number of sampled future states.
            frame_step: Raw-frame interval between model trajectory states.
            split_seed: Seed for deterministic recording-level partitioning.
            train_ratio: Fraction of recordings assigned to training.
            val_ratio: Fraction of recordings assigned to validation.
            recording_cache_size: Number of parsed recording CSVs retained.
            map_connection_tolerance: Maximum endpoint distance in metres when
                inferring Lanelet2 predecessor/successor connectivity.
            scene_origins: Dataset/recording-specific coordinate origins.
            focal_agent_samples: Whether each indexed item is one focal graph.
            neighbor_radius: Focal-neighbor distance limit in metres.
            max_neighbors: Maximum neighbors retained around each focal agent.
            load_map: Whether samples include converted Lanelet2 geometry.
            **kwargs: Shared windowing and sampling parameters.

        Returns:
            None.
        """
        self.root = Path(root)
        self.variant = self._detect_variant(self.root)
        super().__init__(obs_len=obs_len, pred_len=pred_len, **kwargs)
        self.split = str(split)
        self.frame_step = int(frame_step)
        self.split_seed = int(split_seed)
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.recording_cache_size = int(recording_cache_size)
        self.map_connection_tolerance = float(map_connection_tolerance)
        self.scene_origins = list(scene_origins or [])
        self.focal_agent_samples = bool(focal_agent_samples)
        self.neighbor_radius = float(neighbor_radius)
        self.max_neighbors = int(max_neighbors)
        self.load_map = bool(load_map)
        self.has_future = True
        self.class_mapping = self._load_class_mapping()
        self._recording_cache = OrderedDict()
        self._map_cache = {}
        self._validate_parameters()

        self.data_path = self.root / "data"
        if not self.data_path.is_dir():
            raise FileNotFoundError(f"LevelX data directory not found: {self.data_path}")
        recordings = self._discover_recordings()
        recordings = self._partition_recordings(recordings)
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

    def _validate_parameters(self):
        """Validate numeric loader parameters and map availability.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.frame_step <= 0:
            raise ValueError("frame_step must be positive.")
        if self.train_ratio <= 0.0 or self.val_ratio <= 0.0:
            raise ValueError("train_ratio and val_ratio must be positive.")
        if self.train_ratio + self.val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio must be less than one.")
        if self.recording_cache_size <= 0:
            raise ValueError("recording_cache_size must be positive.")
        if self.map_connection_tolerance <= 0.0:
            raise ValueError("map_connection_tolerance must be positive.")
        if getattr(self, "neighbor_radius", 1.0) <= 0.0:
            raise ValueError("neighbor_radius must be positive.")
        if getattr(self, "max_neighbors", 1) <= 0:
            raise ValueError("max_neighbors must be positive.")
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
        for entry in getattr(self, "scene_origins", []):
            variants = {str(value).lower() for value in entry["variants"]}
            recordings = {int(value) for value in entry["recordings"]}
            if self.variant in variants and int(recording_id) in recordings:
                return [float(value) for value in entry["origin"]]
        return None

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
            missing = sorted(raw_classes.difference(self.class_mapping))
            if missing:
                raise ValueError(
                    f"{self.variant} XML mapping is missing classes {missing}."
                )
            recording_id = int(recording_meta.get("recordingId", recording_meta.get("id")))
            recordings.append({
                "recording_id": recording_id,
                "prefix": prefix,
                "tracks_path": tracks_path,
                "recording_meta": recording_meta,
                "track_meta": track_meta,
            })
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
        train_stop = max(1, int(count * self.train_ratio))
        val_count = max(1, int(count * self.val_ratio))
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
        required_future = (
            self.min_future_len if self.allow_partial_future else self.pred_len
        )
        for recording in recordings:
            tracks = recording["track_meta"]
            first_frame = min(item["initial_frame"] for item in tracks)
            final_frame = max(item["final_frame"] for item in tracks)
            first_current = first_frame + self.num_past * self.frame_step
            final_current = final_frame - required_future * self.frame_step
            anchor_step = self.frame_step * self.sliding_window
            for current_frame in range(
                first_current,
                final_current + 1,
                anchor_step,
            ):
                past_start = current_frame - self.num_past * self.frame_step
                required_end = current_frame + required_future * self.frame_step
                eligible = [
                    item for item in tracks
                    if item["initial_frame"] <= past_start
                    and item["final_frame"] >= required_end
                ]
                recording_id = recording["recording_id"]
                if getattr(self, "focal_agent_samples", False):
                    for item in eligible:
                        references.append({
                            "scenario_id": f"{self.variant}_{recording_id}",
                            "scene_id": str(current_frame),
                            "recording_id": recording_id,
                            "current_frame": current_frame,
                            "focal_track_id": item["track_id"],
                        })
                elif eligible:
                    references.append({
                        "scenario_id": f"{self.variant}_{recording_id}",
                        "scene_id": str(current_frame),
                        "recording_id": recording_id,
                        "current_frame": current_frame,
                    })
        return references

    def _focal_neighborhood(self, objects, focal_track_id):
        """Select the official focal agent and its nearest valid neighbors.

        Args:
            objects: Complete current-frame object list.
            focal_track_id: Track identifier selected while indexing.

        Returns:
            Ordered object list with the focal agent first.
        """
        focal_index = next(
            (
                index for index, obj in enumerate(objects)
                if int(obj["track_id"]) == int(focal_track_id)
            ),
            None,
        )
        if focal_index is None:
            raise ValueError(f"Focal track {focal_track_id} is absent from its scene.")
        focal = objects[focal_index]
        focal_center = np.asarray(focal["current_state"]["center"][:2], dtype=float)
        candidates = []
        for index, obj in enumerate(objects):
            if index == focal_index or not bool(obj.get("use_as_past", True)):
                continue
            center = np.asarray(obj["current_state"]["center"][:2], dtype=float)
            distance = float(np.linalg.norm(center - focal_center))
            if np.isfinite(distance) and distance < self.neighbor_radius:
                candidates.append((distance, index, obj))
        candidates.sort(key=lambda item: (item[0], item[1]))

        focal_copy = dict(focal)
        focal_copy["target_agent"] = True
        focal_copy["evaluation_target_agent"] = True
        focal_copy["source_object_index"] = focal_index
        neighborhood = [focal_copy]
        for _, index, obj in candidates[: self.max_neighbors]:
            neighbor = dict(obj)
            neighbor["evaluation_target_agent"] = False
            neighbor["source_object_index"] = index
            neighborhood.append(neighbor)
        return neighborhood

    def _load_recording_tracks(self, recording):
        """Load one large tracks CSV into compact per-track NumPy arrays.

        Args:
            recording: Recording descriptor containing the trajectory path.

        Returns:
            Dictionary keyed by integer track identifier.
        """
        recording_id = recording["recording_id"]
        cached = self._recording_cache.get(recording_id)
        if cached is not None:
            self._recording_cache.move_to_end(recording_id)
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
                track["accelerations"].append(state["acceleration"])

        parsed = {}
        for track_id, track in columns.items():
            order = np.argsort(np.asarray(track["frames"], dtype=np.int64))
            parsed[track_id] = {
                "frames": np.asarray(track["frames"], dtype=np.int64)[order],
                "centers": np.asarray(track["centers"], dtype=np.float64)[order],
                "headings": np.asarray(track["headings"], dtype=np.float64)[order],
                "velocities": np.asarray(track["velocities"], dtype=np.float64)[order],
                "accelerations": np.asarray(
                    track["accelerations"], dtype=np.float64
                )[order],
            }
        self._recording_cache[recording_id] = parsed
        self._recording_cache.move_to_end(recording_id)
        while len(self._recording_cache) > self.recording_cache_size:
            self._recording_cache.popitem(last=False)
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

    @staticmethod
    def _state_at(track, frame):
        """Look up one exact sampled frame in a parsed track.

        Args:
            track: Parsed per-track arrays.
            frame: Requested raw frame identifier.

        Returns:
            State dictionary, or ``None`` when the frame is absent.
        """
        index = int(np.searchsorted(track["frames"], frame))
        if index >= len(track["frames"]) or int(track["frames"][index]) != frame:
            return None
        return {
            "center": track["centers"][index].tolist(),
            "heading": float(track["headings"][index]),
            "velocity": track["velocities"][index].tolist(),
            "acceleration": track["accelerations"][index].tolist(),
        }

    def _build_object(self, metadata, track, current_frame):
        """Build one unified agent with verified complete observation history.

        Args:
            metadata: Normalized track metadata.
            track: Parsed trajectory arrays.
            current_frame: Sample anchor frame.

        Returns:
            Unified object dictionary, or ``None`` if observation data is
            incomplete.
        """
        past_frames = [
            current_frame - offset * self.frame_step
            for offset in range(self.num_past, 0, -1)
        ]
        past_states = [self._state_at(track, frame) for frame in past_frames]
        current_state = self._state_at(track, current_frame)
        if current_state is None or any(state is None for state in past_states):
            return None

        future_states = []
        for offset in range(1, self.pred_len + 1):
            state = self._state_at(track, current_frame + offset * self.frame_step)
            if state is None:
                break
            future_states.append(state)
        required_future = (
            self.min_future_len if self.allow_partial_future else self.pred_len
        )
        target_agent = len(future_states) >= required_future
        center = current_state["center"]
        return {
            "track_id": str(metadata["track_id"]),
            "agent_class": self._canonical_class(metadata["raw_class"]),
            "target_agent": target_agent,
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
        current_frame = reference["current_frame"]
        recording = self.recordings[recording_id]
        tracks = self._load_recording_tracks(recording)
        objects = []
        for metadata in recording["track_meta"]:
            if metadata["initial_frame"] > current_frame:
                continue
            track = tracks.get(metadata["track_id"])
            if track is None:
                continue
            obj = self._build_object(metadata, track, current_frame)
            if obj is not None:
                objects.append(obj)
        objects.sort(key=lambda item: int(item["track_id"]))
        focal_track_id = reference.get("focal_track_id")
        if focal_track_id is not None:
            objects = self._focal_neighborhood(objects, focal_track_id)
        sample = {
            "sample_id": (
                f"{self.variant}_{recording_id}_{current_frame}"
                if focal_track_id is None
                else f"{self.variant}_{recording_id}_{current_frame}_target_{focal_track_id}"
            ),
            "scenario_id": f"{self.variant}_{recording_id}",
            "scene_id": str(current_frame),
            "ego_state": None,
            "sensors_data": None,
            "map_data": self._map_data(recording) if self.load_map else None,
            "metadata": {
                "dataset": self.variant,
                "split": self.split,
                "recording_id": recording_id,
                "location_id": int(recording["recording_meta"]["locationId"]),
                "frame_id": current_frame,
                "frame_step": self.frame_step,
                "frame_rate": float(recording["recording_meta"]["frameRate"]),
                "scene_origin": self._scene_origin(recording_id),
            },
            "objects": objects,
        }
        return self._apply_trajectory_tags(sample)

    def _map_data(self, recording):
        """Load and cache the Lanelet2 map aligned to one recording origin.

        Args:
            recording: Recording descriptor with location and UTM metadata.

        Returns:
            Unified map dictionary.
        """
        map_path = self._find_map_path(recording)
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
        candidates = list((self.root / "maps").glob("**/*.osm"))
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

    @staticmethod
    def _resample_polyline(points, count):
        """Resample a polyline at uniform arc-length positions.

        Args:
            points: ``[P,2]`` coordinates.
            count: Desired point count.

        Returns:
            Resampled ``[count,2]`` NumPy array.
        """
        points = np.asarray(points, dtype=np.float64)
        if len(points) == count:
            return points
        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(distances)))
        if cumulative[-1] <= 0.0:
            return np.repeat(points[:1], count, axis=0)
        targets = np.linspace(0.0, cumulative[-1], count)
        return np.column_stack([
            np.interp(targets, cumulative, points[:, dimension])
            for dimension in range(2)
        ])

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
            left = ways.get(left_id, {}).get("points", [])
            right = ways.get(right_id, {}).get("points", [])
            if len(left) < 2 or len(right) < 2:
                continue
            used_boundary_ways.update((left_id, right_id))
            count = max(len(left), len(right), 2)
            left_points = self._resample_polyline(left, count)
            right_points = self._resample_polyline(right, count)
            direct = np.linalg.norm(left_points[0] - right_points[0]) + np.linalg.norm(
                left_points[-1] - right_points[-1]
            )
            reversed_cost = np.linalg.norm(
                left_points[0] - right_points[-1]
            ) + np.linalg.norm(left_points[-1] - right_points[0])
            if reversed_cost < direct:
                right_points = right_points[::-1]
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

        self._connect_lanelets(lane_work)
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
        """Infer topology and lateral neighbours from Lanelet2 boundaries.

        Args:
            lanes: Mutable intermediate lane dictionaries.

        Returns:
            None.
        """
        for lane in lanes:
            for candidate in lanes:
                if lane is candidate:
                    continue
                if lane["left_way"] == candidate["right_way"]:
                    lane["left_neighbor"] = candidate["id"]
                if lane["right_way"] == candidate["left_way"]:
                    lane["right_neighbor"] = candidate["id"]
                distance = np.linalg.norm(
                    lane["centerline"][-1] - candidate["centerline"][0]
                )
                if distance <= self.map_connection_tolerance:
                    lane["successors"].append(candidate["id"])
                    candidate["predecessors"].append(lane["id"])
        for lane in lanes:
            lane["predecessors"] = sorted(set(lane["predecessors"]))
            lane["successors"] = sorted(set(lane["successors"]))
