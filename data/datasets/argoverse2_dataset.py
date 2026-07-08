#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
from pathlib import Path

import numpy as np

from .base_dataset import BaseTrajectoryDataset
from .categories import to_canonical


class Argoverse2Dataset(BaseTrajectoryDataset):
    """
    Native reader for Argoverse 2 Motion Forecasting.

    One scenario is one directory containing a trajectory parquet and a local
    map JSON. Each scenario has a fixed number of scenes (110 for train/val at
    10 Hz, 50 for the observation-only test split), so the sequence length is a
    documented constant and window centers are computed once at construction.

    Reading is lazy: only scenario paths and window references are indexed up
    front; each parquet is parsed on demand in `__getitem__`.

    Expected extracted raw layout:
        root/
          train/<scenario_id>/scenario_<scenario_id>.parquet
          train/<scenario_id>/log_map_archive_<scenario_id>.json
          val/<scenario_id>/...
          test/<scenario_id>/...

    Parquet schema (relevant columns)
    ---------------------------------
    * object_type: lowercase string (e.g. "vehicle", "pedestrian", "AV").
      The ego/autonomous vehicle is the track whose object_type == "AV".
    * object_category: integer 0..3 (TRACK_FRAGMENT, UNSCORED_TRACK,
      SCORED_TRACK, FOCAL_TRACK).
    * focal_track_id: the scenario's focal track id.
    * city_name is NOT in the parquet (it lives in the map JSON), so it is
      left as None here.

    Agent flags
    -----------
    A target agent is any FOCAL or SCORED track (Argoverse 2 scores multiple
    agents per scenario, unlike Argoverse 1 which has a single target). Its
    fine-grained category (focal vs scored) is preserved in the object's
    metadata for later retrieval. Every non-static track is usable as context;
    only a target agent's own history is used for past supervision:

        target agent  : target_agent=True,  use_as_context=True,  use_as_past=True
        context agent : target_agent=False, use_as_context=True,  use_as_past=False
        static/etc.   : excluded from context

    Returned samples follow the TrajZoo unified scene sample dict (kinematics in
    `current_state`; the current scene is kept separate from the past).
    """

    SPLIT_INFO = {
        "train": {"dir": "train", "sequence_len": 110, "has_future": True},
        "val": {"dir": "val", "sequence_len": 110, "has_future": True},
        "valid": {"dir": "val", "sequence_len": 110, "has_future": True},
        "validation": {"dir": "val", "sequence_len": 110, "has_future": True},
        "test": {"dir": "test", "sequence_len": 50, "has_future": False},
    }

    # object_category integers -> names (category is numeric in the parquet).
    OBJECT_CATEGORY_BY_ID = {
        0: "TRACK_FRAGMENT",
        1: "UNSCORED_TRACK",
        2: "SCORED_TRACK",
        3: "FOCAL_TRACK",
    }

    # Categories that make an agent a prediction target.
    TARGET_CATEGORIES = {"SCORED_TRACK", "FOCAL_TRACK"}

    # object_type values (lowercase) that are non-dynamic clutter and dropped.
    STATIC_OBJECT_TYPES = {"static", "background", "construction"}

    # Trajectory columns read from the parquet.
    PARQUET_COLUMNS = (
        "track_id",
        "timestep",
        "position_x",
        "position_y",
        "heading",
        "velocity_x",
        "velocity_y",
        "object_type",
        "object_category",
        "focal_track_id",
    )

    COARSE_MAP_RADIUS_METERS = 150.0
    MAX_MAP_POLYLINES = 1200

    def __init__(
        self,
        root,
        split,
        obs_len,
        pred_len,
        scenario_ids=None,
        max_scenarios=None,
        load_map=False,
        **kwargs,
    ):
        """
        Index an Argoverse 2 split for lazy reading.

        Args:
            root (str or Path): Dataset root containing the split directories.
            split (str): One of "train", "val"/"valid"/"validation", "test".
            obs_len (int): Full observation length in scenes (see base class).
            pred_len (int): Prediction horizon in scenes (see base class).
            scenario_ids (Iterable[str] or None): If given, restrict to these
                scenario ids (directory names); otherwise use all scenarios.
            max_scenarios (int or None): Optional cap on indexed scenarios.
            load_map (bool): If True, parse and attach the local vector map;
                otherwise only map references are attached.
            **kwargs: Forwarded to `BaseTrajectoryDataset`.

        Returns:
            None

        Raises:
            ValueError: If `split` is unknown.
            ImportError: If pyarrow is unavailable.
            FileNotFoundError: If the split directory or a scenario is missing.
        """
        super().__init__(obs_len=obs_len, pred_len=pred_len, **kwargs)

        self.split = split.lower()
        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Argoverse 2 split: {split}")

        self.root = Path(root)
        self.split_info = self.SPLIT_INFO[self.split]
        self.sequence_len = self.split_info["sequence_len"]
        self.has_future = self.split_info["has_future"]
        self.load_map = bool(load_map)
        self.max_scenarios = self._resolve_max_scenarios(max_scenarios)
        self._map_cache = {}

        self._ensure_parquet_reader_available()

        # Sequence length is fixed, so window centers are the same for every
        # scenario and computed once here.
        self.window_centers = self._scenario_window_centers()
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

    @staticmethod
    def _ensure_parquet_reader_available():
        """
        Verify pyarrow is importable (required to read scenario parquet files).

        Args:
            None

        Returns:
            None

        Raises:
            ImportError: If pyarrow is not installed.
        """
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Argoverse2Dataset requires pyarrow to read scenario parquet files. "
                "Install it with: pip install pyarrow"
            ) from exc

    # ------------------------------------------------------------------ #
    # Indexing (lazy: paths + window references only)                    #
    # ------------------------------------------------------------------ #

    def _scenario_window_centers(self):
        """
        Compute the window-center scene indices for one scenario.

        Args:
            None

        Returns:
            list[int]: Current-scene indices, identical for every scenario
                because the sequence length is fixed.
        """
        if self.has_future:
            return self.window_current_indices(self.sequence_len)

        if self.sequence_len < self.sample_obs_len:
            return []
        return list(range(self.num_past, self.sequence_len, self.sliding_window))

    def _split_dir(self):
        """
        Return the split's scenario directory.

        Args:
            None

        Returns:
            Path: Directory containing per-scenario subdirectories.
        """
        return self.root / self.split_info["dir"]

    def _scenario_paths(self, scenario_dir, scenario_id):
        """
        Resolve the parquet and map paths for one scenario.

        Args:
            scenario_dir (Path): The scenario's directory.
            scenario_id (str): The scenario id (directory name).

        Returns:
            tuple[Path, Path]: (parquet_path, map_path). Falls back to a glob
                match if the exact-named file is absent.
        """
        parquet_path = scenario_dir / f"scenario_{scenario_id}.parquet"
        map_path = scenario_dir / f"log_map_archive_{scenario_id}.json"

        if not parquet_path.is_file():
            matches = list(scenario_dir.glob("scenario_*.parquet"))
            if matches:
                parquet_path = matches[0]
        if not map_path.is_file():
            matches = list(scenario_dir.glob("log_map_archive_*.json"))
            if matches:
                map_path = matches[0]
        return parquet_path, map_path

    def _build_index(self, scenario_ids):
        """
        Build the lazy sample index: one reference per (scenario, window).

        Args:
            scenario_ids (Iterable[str] or None): Restrict to these scenario ids
                (directory names), or None to use all scenarios.

        Returns:
            list[dict]: Sample references, each with "scenario_dir",
                "scenario_id", "parquet_path", "map_path", "current_index".

        Raises:
            FileNotFoundError: If the split directory or a scenario is missing.
        """
        split_dir = self._split_dir()
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing Argoverse 2 split directory: {split_dir}")

        scenario_dirs = self._scenario_dirs(split_dir, scenario_ids)
        scenario_dirs = self.select_fraction(scenario_dirs)
        if self.max_scenarios is not None:
            scenario_dirs = scenario_dirs[: self.max_scenarios]

        samples = []
        for scenario_dir in scenario_dirs:
            scenario_id = scenario_dir.name
            parquet_path, map_path = self._scenario_paths(scenario_dir, scenario_id)
            for current_index in self.window_centers:
                samples.append({
                    "scenario_dir": scenario_dir,
                    "scenario_id": scenario_id,
                    "parquet_path": parquet_path,
                    "map_path": map_path,
                    "current_index": current_index,
                })
        return samples

    def _scenario_dirs(self, split_dir, scenario_ids):
        """
        Resolve the ordered list of scenario directories for the split.

        Args:
            split_dir (Path): The split directory.
            scenario_ids (Iterable[str] or None): Restrict to these scenario ids
                (directory names), or None to use all scenarios.

        Returns:
            list[Path]: Sorted scenario directories.

        Raises:
            FileNotFoundError: If a requested scenario directory is missing.
        """
        if scenario_ids is None:
            entries = [
                Path(entry.path)
                for entry in os.scandir(split_dir)
                if entry.is_dir(follow_symlinks=False)
            ]
            return sorted(entries, key=lambda path: path.name)

        dirs = []
        for scenario_id in sorted({str(sid) for sid in scenario_ids}):
            scenario_dir = split_dir / scenario_id
            if not scenario_dir.is_dir():
                raise FileNotFoundError(f"Missing Argoverse 2 scenario directory: {scenario_dir}")
            dirs.append(scenario_dir)
        return dirs

    # ------------------------------------------------------------------ #
    # Raw parquet reading                                                #
    # ------------------------------------------------------------------ #

    def _read_parquet_columns(self, path):
        """
        Read the relevant columns from a scenario parquet as a dict of lists.

        Args:
            path (Path): Path to the scenario parquet.

        Returns:
            dict[str, list]: Column name -> list of values (only columns that
                are present in the file).
        """
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(path)
        available = set(parquet_file.schema_arrow.names)
        columns = [name for name in self.PARQUET_COLUMNS if name in available]
        return parquet_file.read(columns=columns or None).to_pydict()

    def _build_tracks(self, columns):
        """
        Group parquet rows into per-track position and state timelines.

        Args:
            columns (dict[str, list]): Column name -> list of values.

        Returns:
            tuple:
                tracks (dict[str, dict]): track_id -> {"object_type",
                    "object_category", "positions": {timestep: [x, y]},
                    "states": {timestep: {"heading", "velocity"}}}.
                timesteps (list[int]): Sorted unique timesteps.
                focal_track_id (str or None): The scenario's focal track id.

        Raises:
            ValueError: If required columns are missing.
        """
        track_ids = columns.get("track_id")
        timesteps = columns.get("timestep")
        xs = columns.get("position_x")
        ys = columns.get("position_y")
        if track_ids is None or timesteps is None or xs is None or ys is None:
            raise ValueError(
                "Argoverse 2 parquet must contain track_id, timestep, "
                "position_x, and position_y."
            )

        num_rows = len(track_ids)
        object_types = columns.get("object_type", ["unknown"] * num_rows)
        object_categories = columns.get("object_category", [None] * num_rows)
        headings = columns.get("heading", [None] * num_rows)
        velocity_xs = columns.get("velocity_x", [None] * num_rows)
        velocity_ys = columns.get("velocity_y", [None] * num_rows)
        focal_track_ids = columns.get("focal_track_id", [])

        tracks = {}
        timestep_values = set()
        for row in range(num_rows):
            track_id = str(track_ids[row])
            timestep = int(timesteps[row])
            object_type = str(object_types[row]).lower()
            object_category = self.OBJECT_CATEGORY_BY_ID.get(
                self._as_int(object_categories[row])
            )

            track = tracks.setdefault(
                track_id,
                {
                    "object_type": object_type,
                    "object_category": object_category,
                    "positions": {},
                    "states": {},
                },
            )
            track["positions"][timestep] = [float(xs[row]), float(ys[row])]
            track["states"][timestep] = {
                "heading": self._optional_float(headings[row]),
                "velocity": [
                    self._optional_float(velocity_xs[row], default=0.0),
                    self._optional_float(velocity_ys[row], default=0.0),
                ],
            }
            timestep_values.add(timestep)

        focal_track_id = self._first_non_null(focal_track_ids)
        if focal_track_id is not None:
            focal_track_id = str(focal_track_id)
        return tracks, sorted(timestep_values), focal_track_id

    @staticmethod
    def _as_int(value):
        """
        Convert a value to int, or None if it cannot be converted.

        Args:
            value: The value to convert.

        Returns:
            int or None: The integer value, or None.
        """
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _optional_float(value, default=None):
        """
        Convert a value to float, or return `default` if not possible.

        Args:
            value: The value to convert.
            default (float or None): Value to return on failure.

        Returns:
            float or None: The float value, or `default`.
        """
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _first_non_null(values):
        """
        Return the first non-null entry of an iterable.

        Args:
            values (Iterable or None): Values to scan.

        Returns:
            The first non-null value, or None.
        """
        for value in values or []:
            if value is not None:
                return value
        return None

    # ------------------------------------------------------------------ #
    # Sample construction                                                #
    # ------------------------------------------------------------------ #

    def _build_sample(self, sample_ref, columns):
        """
        Build the output sample for one window of one scenario.

        Args:
            sample_ref (dict): A sample reference (see `_build_index`).
            columns (dict[str, list]): The scenario's parquet columns.

        Returns:
            dict: The unified output sample.

        Raises:
            ValueError: If the window has no valid object (should not happen on
                well-formed Argoverse 2 data).
        """
        tracks, timesteps, focal_track_id = self._build_tracks(columns)

        current_index = sample_ref["current_index"]
        past_idx = self.past_indices(current_index)
        future_idx = self.future_indices(len(timesteps), current_index) if self.has_future else []
        if self.has_future and future_idx is None:
            future_idx = []

        past_times = [timesteps[i] for i in past_idx]
        current_time = timesteps[current_index]
        future_times = [timesteps[i] for i in future_idx]

        objects = []
        for track_id, track in tracks.items():
            if track["object_type"] == "av":
                continue  # the AV is used only for ego state, not as an object
            if track["object_type"] in self.STATIC_OBJECT_TYPES:
                continue  # static/non-dynamic clutter is dropped
            obj = self._build_object(track_id, track, past_times, current_time, future_times, focal_track_id)
            if obj is not None:
                objects.append(obj)

        if not objects:
            raise ValueError(
                f"No valid objects in Argoverse 2 scenario {sample_ref['scenario_id']} "
                f"at scene index {current_index}."
            )

        ego_state = self._ego_state(tracks, current_time)
        return {
            "sample_id": f"argoverse2_{self.split}_{sample_ref['scenario_id']}_{current_index}",
            "scenario_id": sample_ref["scenario_id"],
            "scene_id": str(current_time),
            "ego_state": ego_state,
            "sensors_data": None,
            "map_data": self._build_map_data(sample_ref, None, ego_state, objects),
            "metadata": {
                "dataset": "argoverse2",
                "city_name": None,
                "focal_track_id": focal_track_id,
            },
            "objects": objects,
        }

    def _build_object(self, track_id, track, past_times, current_time, future_times, focal_track_id):
        """
        Build one output object from a track's position/state timelines.

        Args:
            track_id (str): The track id.
            track (dict): The track record (positions, states, type, category).
            past_times (list[int]): Past-scene timesteps (current excluded).
            current_time (int): Current-scene timestep.
            future_times (list[int]): Future-scene timesteps.
            focal_track_id (str or None): The scenario's focal track id.

        Returns:
            dict or None: The output object, or None if the track is missing a
                required past/current sample. Future is truncated at the first
                missing timestep.
        """
        positions = track["positions"]
        states = track["states"]

        # Past and current presence are mandatory (position and state).
        for timestep in past_times + [current_time]:
            if timestep not in positions or timestep not in states:
                return None

        # Keep future up to the first missing timestep.
        kept_future = []
        for timestep in future_times:
            if timestep not in positions or timestep not in states:
                break
            kept_future.append(timestep)

        target_agent = self._is_target_agent(track_id, track, focal_track_id)
        current_state = states[current_time]
        raw_class = track["object_type"]
        return {
            "track_id": track_id,
            "agent_class": to_canonical(raw_class, "argoverse2"),
            "target_agent": target_agent,
            "use_as_context": True,        # static already dropped; every emitted agent is context
            "use_as_past": target_agent,   # only a target's history is past-supervised
            "past_traj": [positions[t] for t in past_times],
            "past_heading": [states[t]["heading"] for t in past_times],
            "past_velocity": [states[t]["velocity"] for t in past_times],
            "current_state": {
                "center": positions[current_time],
                "heading": current_state["heading"],
                "velocity": current_state["velocity"],
                "bbox": None,
            },
            "future_traj": [positions[t] for t in kept_future],
            "future_heading": [states[t]["heading"] for t in kept_future],
            "future_velocity": [states[t]["velocity"] for t in kept_future],
            "metadata": {
                "raw_class": raw_class,
                "object_category": track["object_category"],  # focal vs scored, retrievable later
            },
        }

    def _is_target_agent(self, track_id, track, focal_track_id):
        """
        Decide whether a track is a prediction target.

        A track is a target if its category is SCORED or FOCAL. When the
        category is unavailable, it is a target only if it is the focal track.

        Args:
            track_id (str): The track id.
            track (dict): The track record.
            focal_track_id (str or None): The scenario's focal track id.

        Returns:
            bool: True if the track is a target agent.
        """
        category = track.get("object_category")
        if category in self.TARGET_CATEGORIES:
            return True
        if category is not None:
            return False
        return focal_track_id is not None and str(track_id) == str(focal_track_id)

    def _ego_state(self, tracks, current_time):
        """
        Build the ego state from the AV track at the current scene.

        Ego uses the same `state` shape as objects, accessed via
        `ego_state["state"]["center"]`.

        Args:
            tracks (dict[str, dict]): All tracks, keyed by track_id.
            current_time (int): Current-scene timestep.

        Returns:
            dict or None: {"state": {"center", "heading", "velocity"}} for the
                AV at the current scene, or None if the AV is absent there.
        """
        for track in tracks.values():
            if track["object_type"] != "av":
                continue
            center = track["positions"].get(current_time)
            if center is None:
                return None
            state = track["states"].get(current_time, {})
            return {
                "state": {
                    "center": center,
                    "heading": state.get("heading"),
                    "velocity": state.get("velocity"),
                }
            }
        return None

    # ------------------------------------------------------------------ #
    # Map handling                                                       #
    # ------------------------------------------------------------------ #

    def _build_map_data(self, sample_ref, city_name, ego_state, objects):
        """Build the unified map_data block with a coarse scenario map bound."""
        center = self._map_center(ego_state, objects or [])
        map_path = Path(sample_ref["map_path"])
        vector_map_path = str(map_path) if self.load_map and map_path.is_file() else None
        map_data = {
            "available": False,
            "coordinate_frame": "city",
            "lanes": [],
            "polygons": [],
            "polylines": [],
            "source": {
                "dataset": "argoverse2",
                "city_name": city_name,
                "scenario_dir": str(sample_ref["scenario_dir"]),
                "vector_map": vector_map_path,
            },
        }

        if vector_map_path is not None:
            vector = self._build_local_vector_map(map_path, center)
            if self._has_vector_content(vector):
                map_data["available"] = True
                map_data["lanes"] = vector["lanes"]
                map_data["polygons"] = vector["polygons"]
                map_data["polylines"] = vector["polylines"]

        return map_data

    @staticmethod
    def _has_vector_content(vector):
        """Return whether a parsed vector map holds any usable geometry."""
        if not isinstance(vector, dict):
            return False
        return any(vector.get(name) for name in ("lanes", "polygons", "polylines"))

    @staticmethod
    def _map_center(ego_state, objects):
        """Choose the map center: ego if available, else mean of target objects."""
        if ego_state is not None:
            center = ego_state.get("state", {}).get("center")
            if center is not None:
                return center

        centers = [
            obj["current_state"]["center"]
            for obj in objects
            if obj.get("target_agent") and obj["current_state"].get("center") is not None
        ]
        if not centers:
            centers = [
                obj["current_state"]["center"]
                for obj in objects
                if obj["current_state"].get("center") is not None
            ]
        if not centers:
            return None
        return np.mean(np.asarray(centers, dtype=float), axis=0).tolist()

    def _build_local_vector_map(self, map_path, center):
        """Coarsely bound the parsed map to lanes/polygons near `center`."""
        if center is None:
            return None
        full_map = self._load_map_json(map_path)
        center = np.asarray(center[:2], dtype=float)

        lanes = []
        for lane in full_map.get("lanes", []):
            if not self._within_radius(lane["centerline"], center):
                continue
            lanes.append(lane)
            if len(lanes) >= self.MAX_MAP_POLYLINES:
                break

        polygons = [
            polygon for polygon in full_map.get("polygons", [])
            if self._within_radius(polygon["polygon"], center)
        ]
        return {"lanes": lanes, "polygons": polygons, "polylines": []}

    def _load_map_json(self, map_path):
        """Load and cache the parsed map for a scenario."""
        key = str(map_path)
        if key not in self._map_cache:
            with open(map_path, "r") as f:
                self._map_cache[key] = self._parse_map_json(json.load(f))
        return self._map_cache[key]

    def _parse_map_json(self, data):
        """Parse the AV2 map JSON into the unified map geometry schema."""
        lanes = []
        for lane_id, lane in (data.get("lane_segments") or {}).items():
            centerline = self._points_to_xy(lane.get("centerline"))
            if centerline.shape[0] < 2:
                continue
            lanes.append({
                "id": str(lane.get("id", lane_id)),
                "centerline": centerline.tolist(),
                "predecessors": lane.get("predecessors") or [],
                "successors": lane.get("successors") or [],
                "left_neighbor": lane.get("left_neighbor_id"),
                "right_neighbor": lane.get("right_neighbor_id"),
                "is_intersection": bool(lane.get("is_intersection", False)),
                "has_traffic_control": None,
                "turn_direction": None,
            })

        polygons = []
        for crossing_id, crossing in (data.get("pedestrian_crossings") or {}).items():
            edge1 = self._points_to_xy(crossing.get("edge1"))
            edge2 = self._points_to_xy(crossing.get("edge2"))
            polygon = self._closed_polygon(np.vstack([edge1, edge2[::-1]])) if edge1.size and edge2.size else None
            if polygon is not None and polygon.shape[0] >= 3:
                polygons.append({
                    "id": str(crossing.get("id", crossing_id)),
                    "type": "crosswalk",
                    "polygon": polygon.tolist(),
                })

        for area_id, area in (data.get("drivable_areas") or {}).items():
            polygon = self._closed_polygon(self._points_to_xy(area.get("area_boundary")))
            if polygon is not None and polygon.shape[0] >= 3:
                polygons.append({
                    "id": str(area.get("id", area_id)),
                    "type": "drivable_area",
                    "polygon": polygon.tolist(),
                })

        return {"lanes": lanes, "polygons": polygons, "polylines": []}

    @staticmethod
    def _points_to_xy(points):
        """Convert a list of {x, y, ...} points to an [N, 2] array."""
        if not points:
            return np.empty((0, 2), dtype=float)
        return np.asarray(
            [
                [float(point["x"]), float(point["y"])]
                for point in points
                if point is not None and "x" in point and "y" in point
            ],
            dtype=float,
        )

    @staticmethod
    def _closed_polygon(points):
        """Close a polygon by repeating the first vertex; None if degenerate."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] < 3:
            return None
        if np.linalg.norm(points[0] - points[-1]) > 1e-6:
            points = np.vstack([points, points[0]])
        return points

    @staticmethod
    def _mean_lane_width(left_boundary, right_boundary):
        """Estimate mean lane width from left/right boundary polylines."""
        if left_boundary.shape[0] == 0 or right_boundary.shape[0] == 0:
            return None
        left_boundary = left_boundary[np.isfinite(left_boundary[:, :2]).all(axis=1)]
        right_boundary = right_boundary[np.isfinite(right_boundary[:, :2]).all(axis=1)]
        if left_boundary.shape[0] == 0 or right_boundary.shape[0] == 0:
            return None
        count = max(left_boundary.shape[0], right_boundary.shape[0], 2)
        left = Argoverse2Dataset._resample_boundary(left_boundary[:, :2], count)
        right = Argoverse2Dataset._resample_boundary(right_boundary[:, :2], count)
        distances = np.linalg.norm(left - right, axis=1)
        return float(np.mean(distances)) if distances.size else None

    @staticmethod
    def _resample_boundary(points, count):
        """Resample a polyline to `count` evenly spaced points by arc length."""
        points = np.asarray(points, dtype=float)
        if points.shape[0] == 1:
            return np.repeat(points, int(count), axis=0)
        deltas = np.linalg.norm(points[1:] - points[:-1], axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(deltas)])
        total = float(cumulative[-1])
        if total <= 1e-9:
            return np.repeat(points[:1], int(count), axis=0)
        targets = np.linspace(0.0, total, int(count))
        xs = np.interp(targets, cumulative, points[:, 0])
        ys = np.interp(targets, cumulative, points[:, 1])
        return np.stack([xs, ys], axis=1)

    def _within_radius(self, points, center):
        """Return whether any point lies within the coarse scenario map bound."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            return False
        distances = np.linalg.norm(points[:, :2] - center[None, :2], axis=1)
        return bool(np.min(distances) <= self.COARSE_MAP_RADIUS_METERS)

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
        sample_ref = self.samples[index]
        columns = self._read_parquet_columns(sample_ref["parquet_path"])
        sample = self._build_sample(sample_ref, columns)
        return self._apply_trajectory_tags(sample)
