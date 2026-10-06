#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .base_dataset import BaseTrajectoryDataset
from core.data.coordinates import configure_coordinates, to_common_sample
from core.utils.categories import to_canonical


class Argoverse1Dataset(BaseTrajectoryDataset):
    """
    Native reader for Argoverse 1 Forecasting v1.1.

    One CSV file is one scenario: a 5-second sequence sampled at 10 Hz, i.e. a
    fixed number of scenes (timesteps). Because the sequence length is fixed by
    the dataset, it is treated as a documented constant (`SEQUENCE_LEN` per
    split) rather than recounted per file. Window centers are therefore
    computed once at construction and reused for every scenario.

    Reading is lazy: only the CSV paths and window references are built up
    front; each CSV is parsed on demand in `__getitem__`. This keeps memory low
    on the large train split.

    Expected extracted raw layout:
        root/
          forecasting_train_v1.1/train/data/*.csv
          forecasting_val_v1.1/val/data/*.csv
          forecasting_test_v1.1/test_obs/data/*.csv
          hd_maps/map_files/

    Agent flags
    -----------
    Every agent is eligible as context for the target's prediction, so
    `use_as_context` is True for all agents (including the target). Only the
    benchmark target has trusted forecasting history, so `use_as_past` is
    True only for the target:

        target agent (AGENT) : target_agent=True,  use_as_context=True,  use_as_past=True
        other agents (OTHERS): target_agent=False, use_as_context=True,  use_as_past=False

    Returned samples follow the TrajZoo unified scene sample dict (kinematics
    in `current_state`; the current scene is kept separate from the past).
    """

    coordinate_frame = "city"
    coordinate_units = "meters"

    SPLIT_INFO = {
        "train": {
            "data_dir": "forecasting_train_v1.1/train/data",
            "sequence_len": 50,
            "has_future": True,
        },
        "val": {
            "data_dir": "forecasting_val_v1.1/val/data",
            "sequence_len": 50,
            "has_future": True,
        },
        "test": {
            "data_dir": "forecasting_test_v1.1/test_obs/data",
            "sequence_len": 20,
            "has_future": False,
        },
        "test_obs": {
            "data_dir": "forecasting_test_v1.1/test_obs/data",
            "sequence_len": 20,
            "has_future": False,
        },
    }

    CITY_MAP_IDS = {
        "MIA": "MIA_10316",
        "PIT": "PIT_10314",
    }

    # Object types kept as agents in the output (AV is used only for ego state).
    AGENT_OBJECT_TYPES = ("AGENT", "OTHERS")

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
        common_coordinates=False,
        source_selection=None,
        **kwargs,
    ):
        """
        Index an Argoverse 1 split for lazy reading.

        Args:
            root (str or Path): Dataset root containing the extracted split
                directories and `hd_maps/`.
            category_mapping (str): XML category-mapping filename stem.
            split (str): One of "train", "val", "test", "test_obs".
            obs_len (int): Full observation length in scenes (see base class).
            pred_len (int): Prediction horizon in scenes (see base class).
            native_fps (float): Frequency of native trajectory states.
            min_obs_len (int): Minimum accepted observation length; `-1`
                requires the full `obs_len`.
            min_pred_len (int): Minimum accepted future length; `-1` requires
                the full `pred_len`.
            sliding_window (int): Stride between current-scene sample anchors.
            sample_fraction (float): Deterministic fraction of scenarios kept.
            sample_seed (int): Seed used for deterministic scenario sampling.
            max_scenarios (int or None): Optional cap on the number of scenarios
                indexed (applied after subsampling).
            load_map (bool): If True, parse and attach the local vector map to
                each sample; otherwise only map references are attached.
            common_coordinates (bool): Return the common metric, right-handed
                convention while preserving the city-frame origin.
            **kwargs: Additional parameters. Argoverse 1 consumes `map_radius`
                and `max_map_polylines`; remaining values are forwarded to the
                base dataset.

        Returns:
            None

        Raises:
            ValueError: If `split` is unknown.
            FileNotFoundError: If the split directory or a requested CSV is
                missing.
        """
        map_radius = kwargs.pop("map_radius")
        max_map_polylines = kwargs.pop("max_map_polylines")
        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            native_fps=native_fps,
            sample_fps=native_fps,
            source_selection=source_selection,
        )

        self.root = Path(root)
        self.category_mapping = str(category_mapping)
        self.split = split.lower()
        self.load_map = bool(load_map)
        configure_coordinates(self, common_coordinates, "argoverse1")
        self.max_scenarios = (
            None if max_scenarios is None else int(max_scenarios)
        )
        self.map_radius = float(map_radius)
        self.max_map_polylines = int(max_map_polylines)
        self._validate_parameters()

        self.split_info = self.SPLIT_INFO[self.split]
        self.sequence_len = self.split_info["sequence_len"]
        self.has_future = self.split_info["has_future"]
        self.data_dir = self.root / self.split_info["data_dir"]
        self.map_files_path = self.root / "hd_maps" / "map_files"
        self._vector_map_cache = {}

        # The sequence length is fixed for this dataset, so the window centers
        # are identical for every scenario and computed once here.
        self.window_centers = self.current_scene_indices(self.sequence_len)
        self.samples = self._build_index()

    def _validate_parameters(self):
        """Validate configured Argoverse 1 parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Argoverse 1 split: {self.split}")
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive.")
        if self.map_radius <= 0.0:
            raise ValueError("map_radius must be positive.")
        if self.max_map_polylines <= 0:
            raise ValueError("max_map_polylines must be positive.")

    # ------------------------------------------------------------------ #
    # Indexing (lazy: paths + window references only)                    #
    # ------------------------------------------------------------------ #

    def _build_index(self):
        """
        Build the lazy sample index: one reference per (scenario, window).

        Args:
            None.

        Returns:
            list[dict]: Sample references, each with keys "path",
                "scenario_id", and "current_index".

        Raises:
            FileNotFoundError: If the split directory is missing.
        """
        data_dir = self.data_dir
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Missing Argoverse 1 split directory: {data_dir}")

        csv_paths = sorted(data_dir.glob("*.csv"))
        # The shared map bundle is part of source provenance even for a track
        # model, so changing load_map cannot change reservation membership.
        source_paths = csv_paths
        if self.source_selection is not None:
            map_paths = sorted(self.map_files_path.glob("pruned_argoverse_*_vector_map.xml"))
            source_paths = [[path, *map_paths] for path in csv_paths]
        csv_paths = self.select_sources(
            csv_paths, [path.stem for path in csv_paths], source_paths=source_paths,
        )
        csv_paths = self.select_fraction(csv_paths)
        if self.max_scenarios is not None:
            csv_paths = csv_paths[: self.max_scenarios]

        samples = []
        for csv_path in csv_paths:
            scenario_id = csv_path.stem
            for current_index in self.window_centers:
                samples.append({
                    "path": csv_path,
                    "scenario_id": scenario_id,
                    "current_index": current_index,
                })
        return samples

    # ------------------------------------------------------------------ #
    # Raw CSV reading                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_rows(csv_path):
        """
        Read all rows from a scenario CSV.

        Args:
            csv_path (Path): Path to the scenario CSV.

        Returns:
            list[dict]: One dict per CSV row (raw string fields).
        """
        with open(csv_path, "r", newline="") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _build_tracks(rows):
        """
        Group raw CSV rows into per-track position timelines.

        Args:
            rows (list[dict]): Raw CSV rows for one scenario.

        Returns:
            tuple:
                tracks (dict[str, dict]): track_id -> {"object_type",
                    "positions": {timestamp: [x, y]}}.
                timestamps (list[float]): Sorted unique timestamps.
                city_name (str or None): The scenario's city, or None if absent.
        """
        tracks = {}
        timestamps = set()
        city_name = None

        for row in rows:
            timestamp = float(row["TIMESTAMP"])
            track_id = row["TRACK_ID"]
            city_name = row["CITY_NAME"]
            timestamps.add(timestamp)

            track = tracks.setdefault(
                track_id,
                {"object_type": row["OBJECT_TYPE"], "positions": {}},
            )
            track["positions"][timestamp] = [float(row["X"]), float(row["Y"])]

        return tracks, sorted(timestamps), city_name

    # ------------------------------------------------------------------ #
    # Sample construction                                                #
    # ------------------------------------------------------------------ #

    def _build_sample(self, sample_ref):
        """
        Read one scenario CSV and build the output sample for its window.

        Args:
            sample_ref (dict): A sample reference with "path", "scenario_id",
                and "current_index".

        Returns:
            dict: The unified output sample.

        Raises:
            ValueError: If the window has no valid object (should not happen on
                well-formed Argoverse data).
        """
        rows = self._load_rows(sample_ref["path"])
        tracks, timestamps, city_name = self._build_tracks(rows)

        current_index = sample_ref["current_index"]
        past_idx = self.past_scene_indices(current_index)
        future_idx = self.future_scene_indices(len(timestamps), current_index) if self.has_future else []
        if self.has_future and future_idx is None:
            future_idx = []

        past_times = [timestamps[i] for i in past_idx]
        current_time = timestamps[current_index]
        future_times = [timestamps[i] for i in future_idx]

        objects = []
        for track_id, track in tracks.items():
            if track["object_type"] not in self.AGENT_OBJECT_TYPES:
                continue
            obj = self._build_object(track_id, track, past_times, current_time, future_times)
            if obj is not None:
                objects.append(obj)

        if not objects:
            raise ValueError(
                f"No valid objects in Argoverse 1 scenario {sample_ref['scenario_id']} "
                f"at scene index {current_index}."
            )

        ego_state = self._ego_state(tracks, current_time)
        return {
            "sample_id": f"argoverse1_{self.split}_{sample_ref['scenario_id']}_{current_index}",
            "scenario_id": sample_ref["scenario_id"],
            "scene_id": str(current_time),
            "ego_state": ego_state,
            "sensors_data": None,
            "map_data": self._build_map_data(city_name, ego_state, objects),
            "metadata": {
                "dataset": "argoverse1",
                "city_name": city_name,
                **self._sampling_metadata(),
            },
            "objects": objects,
        }

    def _build_object(self, track_id, track, past_times, current_time, future_times):
        """
        Build one output object from a track's position timeline.

        Args:
            track_id (str): The track id.
            track (dict): {"object_type", "positions": {timestamp: [x, y]}}.
            past_times (list[float]): Past-scene timestamps (current excluded).
            current_time (float): Current-scene timestamp.
            future_times (list[float]): Future-scene timestamps.

        Returns:
            dict or None: The output object, or None if the track is missing a
                current position, sufficient consecutive history, or sufficient
                consecutive future on an annotated split.
        """
        positions = track["positions"]

        if current_time not in positions:
            return None

        available_past_times = self.consecutive_agent_past_indices(
            past_times,
            lambda timestamp: timestamp in positions,
        )
        if available_past_times is None:
            return None

        kept_future = self.consecutive_agent_future_indices(
            future_times,
            lambda timestamp: timestamp in positions,
        )
        if self.has_future and len(kept_future) < self.required_pred_len:
            return None

        target_agent = track["object_type"] == "AGENT"
        raw_class = track["object_type"]
        return {
            "track_id": track_id,
            "agent_class": to_canonical(raw_class, self.category_mapping),
            "target_agent": target_agent,
            "use_as_context": True,        # every agent is usable as context
            "use_as_past": target_agent,   # only target history is trusted as model past
            "past_traj": [positions[t] for t in available_past_times],
            "past_heading": [None for _ in available_past_times],
            "past_velocity": [None for _ in available_past_times],
            "current_state": {
                "center": positions[current_time],
                "heading": None,
                "velocity": None,
                "bbox": None,
            },
            "future_traj": [positions[t] for t in kept_future],
            "future_heading": [None for _ in kept_future],
            "future_velocity": [None for _ in kept_future],
            "metadata": {
                "raw_class": raw_class,
                "object_type": track["object_type"],
            },
        }

    @staticmethod
    def _ego_state(tracks, current_time):
        """
        Build the ego state from the AV track at the current scene.

        Ego uses the same `state` shape as objects, so it is accessed via
        `ego_state["state"]["center"]`.

        Args:
            tracks (dict[str, dict]): All tracks, keyed by track_id.
            current_time (float): Current-scene timestamp.

        Returns:
            dict or None: {"state": {"center": [x, y]}} for the AV at the
                current scene, or None if the AV is absent at that scene.
        """
        for track in tracks.values():
            if track["object_type"] == "AV":
                center = track["positions"].get(current_time)
                if center is None:
                    return None
                return {"state": {"center": center, "bbox": None}}
        return None

    # ------------------------------------------------------------------ #
    # Map handling                                                       #
    # ------------------------------------------------------------------ #

    def _build_map_data(self, city_name, ego_state, objects):
        """
        Build the unified map_data block with a coarse scenario map bound.

        Args:
            city_name (str or None): The scenario's city ("MIA" or "PIT").
            ego_state (dict or None): The ego state (used to center the map).
            objects (list[dict]): Built objects (fallback map center).

        Returns:
            dict: The unified map_data block.
        """
        center = self._map_center(ego_state, objects)
        map_data = {
            "available": False,
            "coordinate_frame": "city",
            "lanes": [],
            "polygons": [],
            "polylines": [],
            "source": {
                "dataset": "argoverse1",
                "city_name": city_name,
            },
        }

        city_map_id = self.CITY_MAP_IDS.get(city_name)
        if not (self.map_files_path.is_dir() and city_map_id is not None):
            return map_data

        vector_map_path = self.map_files_path / f"pruned_argoverse_{city_map_id}_vector_map.xml"
        map_data["source"].update({
            "map_root": str(self.map_files_path),
            "city_map_id": city_map_id,
            "vector_map": str(vector_map_path),
        })

        if self.load_map:
            vector = self._build_local_vector_map(vector_map_path, center)
            if self._has_vector_content(vector):
                map_data["available"] = True
                map_data["lanes"] = vector["lanes"]
                map_data["polygons"] = vector["polygons"]
                map_data["polylines"] = vector["polylines"]

        return map_data

    @staticmethod
    def _has_vector_content(vector):
        """
        Return whether a parsed vector map holds any usable geometry.

        Args:
            vector (dict or None): A parsed local vector map.

        Returns:
            bool: True if any unified map geometry is non-empty.
        """
        if not isinstance(vector, dict):
            return False
        return any(vector.get(name) for name in ("lanes", "polygons", "polylines"))

    @staticmethod
    def _map_center(ego_state, objects):
        """
        Choose the map center: ego position if available, else mean of objects.

        Args:
            ego_state (dict or None): The ego state.
            objects (list[dict]): Built objects.

        Returns:
            list[float] or None: The [x, y] map center, or None if neither ego
                nor any object has a position.
        """
        if ego_state is not None:
            center = ego_state.get("state", {}).get("center")
            if center is not None:
                return center

        centers = [
            obj["current_state"]["center"]
            for obj in objects
            if obj["current_state"].get("center") is not None
        ]
        if not centers:
            return None
        return np.mean(np.asarray(centers, dtype=float), axis=0).tolist()

    def _build_local_vector_map(self, vector_map_path, center):
        """
        Extract lane polylines near `center` from a city vector map.

        Args:
            vector_map_path (Path): Path to the city vector-map XML.
            center (list[float] or None): The [x, y] center to prune around.

        Returns:
            dict or None: Unified map geometry with lanes within `map_radius`
                of `center`, capped at `max_map_polylines`, or None if no
                center or map file is available.
        """
        if center is None:
            return None
        vector_map_path = Path(vector_map_path)
        if not vector_map_path.is_file():
            return None

        center = np.asarray(center[:2], dtype=float)
        lanes = []
        for lane in self._load_vector_map(vector_map_path):
            polyline = lane["polyline"]
            if polyline.shape[0] < 2:
                continue
            distances = np.linalg.norm(polyline[:, :2] - center[None, :], axis=1)
            if np.min(distances) <= self.map_radius:
                lanes.append({
                    "id": lane["id"],
                    "centerline": polyline[:, :2].tolist(),
                    "predecessors": lane["predecessors"],
                    "successors": lane["successors"],
                    "left_neighbor": lane["left_neighbor"],
                    "right_neighbor": lane["right_neighbor"],
                    "is_intersection": lane["is_intersection"],
                    "has_traffic_control": lane["has_traffic_control"],
                    "turn_direction": lane["turn_direction"],
                })
                if len(lanes) >= self.max_map_polylines:
                    break

        return {"lanes": lanes, "polygons": [], "polylines": []}

    def _load_vector_map(self, vector_map_path):
        """
        Load and cache the parsed lanes for a city vector map.

        Args:
            vector_map_path (Path): Path to the city vector-map XML.

        Returns:
            list[dict]: Parsed lanes, each {"id", "polyline" (np.ndarray)}.
        """
        key = str(vector_map_path)
        if key not in self._vector_map_cache:
            self._vector_map_cache[key] = self._parse_vector_map(vector_map_path)
        return self._vector_map_cache[key]

    @staticmethod
    def _parse_vector_map(vector_map_path):
        """
        Parse lane polylines from an Argoverse vector-map XML (OSM-style).

        Args:
            vector_map_path (Path): Path to the city vector-map XML.

        Returns:
            list[dict]: Lane geometry, topology, neighbors, and semantic
                attributes. Only ways with a lane id and at least two
                resolvable nodes are kept.
        """
        tree = ET.parse(vector_map_path)
        root = tree.getroot()

        nodes = {}
        for node in root.findall("node"):
            node_id = node.attrib.get("id")
            if node_id is None:
                continue
            nodes[node_id] = (float(node.attrib["x"]), float(node.attrib["y"]))

        lanes = []

        def optional_id(value):
            if value is None or str(value).strip().lower() == "none":
                return None
            return str(value)

        def boolean(value):
            if value is None or str(value).strip().lower() == "none":
                return None
            normalized = str(value).strip().lower()
            if normalized == "true":
                return True
            if normalized == "false":
                return False
            raise ValueError(
                f"Invalid boolean lane tag {value!r} in {vector_map_path}."
            )

        for way in root.findall("way"):
            lane_id = optional_id(
                way.attrib.get("lane_id", way.attrib.get("id"))
            )
            if lane_id is None:
                continue

            tags = {}
            for tag in way.findall("tag"):
                key = tag.attrib.get("k")
                value = tag.attrib.get("v")
                if key is not None and value is not None:
                    tags.setdefault(key, []).append(value)

            points = [
                nodes[nd.attrib["ref"]]
                for nd in way.findall("nd")
                if nd.attrib.get("ref") in nodes
            ]
            if len(points) >= 2:
                lanes.append({
                    "id": lane_id,
                    "polyline": np.asarray(points, dtype=np.float32),
                    "predecessors": [
                        parsed
                        for value in tags.get("predecessor", [])
                        if (parsed := optional_id(value)) is not None
                    ],
                    "successors": [
                        parsed
                        for value in tags.get("successor", [])
                        if (parsed := optional_id(value)) is not None
                    ],
                    "left_neighbor": optional_id(
                        next(iter(tags.get("l_neighbor_id", [])), None)
                    ),
                    "right_neighbor": optional_id(
                        next(iter(tags.get("r_neighbor_id", [])), None)
                    ),
                    "is_intersection": boolean(
                        next(iter(tags.get("is_intersection", [])), None)
                    ),
                    "has_traffic_control": boolean(
                        next(
                            iter(tags.get("has_traffic_control", [])),
                            None,
                        )
                    ),
                    "turn_direction": (
                        str(
                            next(
                                iter(tags.get("turn_direction", [])),
                                "NONE",
                            )
                        )
                        .strip()
                        .lower()
                    ),
                })
        return lanes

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
            return to_common_sample(sample, "argoverse1")
        return sample
