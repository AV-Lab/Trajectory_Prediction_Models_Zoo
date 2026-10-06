#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
from pathlib import Path

import numpy as np

from .base_dataset import BaseTrajectoryDataset
from core.data.coordinates import configure_coordinates, to_common_sample
from core.utils.categories import to_canonical
from core.utils.conversion import first_non_null, optional_float, optional_int
from core.utils.map_geometry import resample_polyline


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

    Agent flags
    -----------
    A target agent is any FOCAL or SCORED track (Argoverse 2 scores multiple
    agents per scenario, unlike Argoverse 1 which has a single target). Its
    fine-grained category (focal vs scored) is preserved in the object's
    metadata for later retrieval. Every non-static track is eligible as
    context; only target-agent history is trusted as model past:

        target agent  : target_agent=True,  use_as_context=True,  use_as_past=True
        context agent : target_agent=False, use_as_context=True,  use_as_past=False
        static/etc.   : excluded from context

    Returned samples follow the TrajZoo unified scene sample dict (kinematics in
    `current_state`; the current scene is kept separate from the past).
    """

    coordinate_frame = "city"
    coordinate_units = "meters"

    SPLIT_INFO = {
        "train": {"data_dir": "train", "sequence_len": 110, "has_future": True},
        "val": {"data_dir": "val", "sequence_len": 110, "has_future": True},
        "valid": {"data_dir": "val", "sequence_len": 110, "has_future": True},
        "validation": {"data_dir": "val", "sequence_len": 110, "has_future": True},
        "test": {"data_dir": "test", "sequence_len": 50, "has_future": False},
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
        Index an Argoverse 2 split for lazy reading.

        Args:
            root (str or Path): Dataset root containing the split directories.
            category_mapping (str): XML category-mapping filename stem.
            split (str): One of "train", "val"/"valid"/"validation", "test".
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
            max_scenarios (int or None): Optional cap on indexed scenarios.
            load_map (bool): If True, parse and attach the local vector map;
                otherwise only map references are attached.
            common_coordinates (bool): Return the common metric, right-handed
                convention while preserving the city-frame origin.
            **kwargs: Additional parameters. Argoverse 2 consumes `map_radius`
                `max_map_polylines`, and `centerline_points`; remaining values
                are forwarded to the base dataset.

        Returns:
            None

        Raises:
            ValueError: If `split` is unknown.
            ImportError: If pyarrow is unavailable.
            FileNotFoundError: If the split directory or a scenario is missing.
        """
        map_radius = kwargs.pop("map_radius")
        max_map_polylines = kwargs.pop("max_map_polylines")
        centerline_points = kwargs.pop("centerline_points")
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

        self.split = split.lower()
        self.root = Path(root)
        self.category_mapping = str(category_mapping)
        self.load_map = bool(load_map)
        configure_coordinates(self, common_coordinates, "argoverse2")
        self.max_scenarios = (
            None if max_scenarios is None else int(max_scenarios)
        )
        self.map_radius = float(map_radius)
        self.max_map_polylines = int(max_map_polylines)
        self.centerline_points = int(centerline_points)
        self._validate_parameters()

        self.split_info = self.SPLIT_INFO[self.split]
        self.sequence_len = self.split_info["sequence_len"]
        self.has_future = self.split_info["has_future"]
        self.data_dir = self.root / self.split_info["data_dir"]
        self._map_cache = {}

        self._ensure_parquet_reader_available()

        # Sequence length is fixed, so window centers are the same for every
        # scenario and computed once here.
        self.window_centers = self.current_scene_indices(self.sequence_len)
        self.samples = self._build_index()

    def _validate_parameters(self):
        """Validate configured Argoverse 2 parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Argoverse 2 split: {self.split}")
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive.")
        if self.map_radius <= 0.0:
            raise ValueError("map_radius must be positive.")
        if self.max_map_polylines <= 0:
            raise ValueError("max_map_polylines must be positive.")
        if self.centerline_points < 2:
            raise ValueError("centerline_points must be at least two.")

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

    def _build_index(self):
        """
        Build the lazy sample index: one reference per (scenario, window).

        Args:
            None.

        Returns:
            list[dict]: Sample references, each with "scenario_dir",
                "scenario_id", "parquet_path", "map_path", "current_index".

        Raises:
            FileNotFoundError: If the split directory is missing.
        """
        if not self.data_dir.is_dir():
            raise FileNotFoundError(
                f"Missing Argoverse 2 split directory: {self.data_dir}"
            )

        scenario_dirs = self._scenario_dirs(self.data_dir)
        scenario_dirs = self.select_sources(
            scenario_dirs, [path.name for path in scenario_dirs],
            source_paths=scenario_dirs,
        )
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

    def _scenario_dirs(self, split_dir):
        """
        Resolve the ordered list of scenario directories for the split.

        Args:
            split_dir (Path): The split directory.

        Returns:
            list[Path]: Sorted scenario directories.
        """
        entries = [
            Path(entry.path)
            for entry in os.scandir(split_dir)
            if entry.is_dir(follow_symlinks=False)
        ]
        return sorted(entries, key=lambda path: path.name)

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
                optional_int(object_categories[row])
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
                "heading": optional_float(headings[row]),
                "velocity": [
                    optional_float(velocity_xs[row], default=0.0),
                    optional_float(velocity_ys[row], default=0.0),
                ],
            }
            timestep_values.add(timestep)

        focal_track_id = first_non_null(focal_track_ids)
        if focal_track_id is not None:
            focal_track_id = str(focal_track_id)
        return tracks, sorted(timestep_values), focal_track_id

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
        past_idx = self.past_scene_indices(current_index)
        future_idx = self.future_scene_indices(len(timesteps), current_index) if self.has_future else []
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
            "map_data": self._build_map_data(sample_ref, ego_state, objects),
            "metadata": {
                "dataset": "argoverse2",
                "focal_track_id": focal_track_id,
                **self._sampling_metadata(),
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
            dict or None: The output object, or None if the track is missing its
                current sample or the required consecutive observation suffix.
                Annotated splits also require the consecutive future prefix to
                satisfy `required_pred_len`.
        """
        positions = track["positions"]
        states = track["states"]

        if current_time not in positions or current_time not in states:
            return None

        kept_past = self.consecutive_agent_past_indices(
            past_times,
            lambda timestep: timestep in positions and timestep in states,
        )
        if kept_past is None:
            return None

        kept_future = self.consecutive_agent_future_indices(
            future_times,
            lambda timestep: timestep in positions and timestep in states,
        )
        if self.has_future and len(kept_future) < self.required_pred_len:
            return None

        target_agent = self._is_target_agent(track_id, track, focal_track_id)
        current_state = states[current_time]
        raw_class = track["object_type"]
        return {
            "track_id": track_id,
            "agent_class": to_canonical(raw_class, self.category_mapping),
            "target_agent": target_agent,
            "use_as_context": True,        # static already dropped; every emitted agent is context
            "use_as_past": target_agent,   # only target history is trusted as model past
            "past_traj": [positions[t] for t in kept_past],
            "past_heading": [states[t]["heading"] for t in kept_past],
            "past_velocity": [states[t]["velocity"] for t in kept_past],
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
                    "bbox": None,
                }
            }
        return None

    # ------------------------------------------------------------------ #
    # Map handling                                                       #
    # ------------------------------------------------------------------ #

    def _build_map_data(self, sample_ref, ego_state, objects):
        """Build the unified map block for one scene-window sample.

        Args:
            sample_ref (dict): Lazy sample reference containing the scenario
                directory and native map path.
            ego_state (dict or None): Canonical ego state at the current scene.
            objects (list[dict]): Canonical objects in the current sample.

        Returns:
            dict: Canonical `map_data`, with local vector geometry when map
                loading is enabled and usable geometry is available.
        """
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
        """Check whether a parsed vector map contains usable geometry.

        Args:
            vector (dict or None): Parsed vector-map fields.

        Returns:
            bool: True when at least one lane, polygon, or polyline exists.
        """
        if not isinstance(vector, dict):
            return False
        return any(vector.get(name) for name in ("lanes", "polygons", "polylines"))

    @staticmethod
    def _map_center(ego_state, objects):
        """Choose the position around which local map geometry is retained.

        Args:
            ego_state (dict or None): Canonical ego state at the current scene.
            objects (list[dict]): Canonical objects in the current sample.

        Returns:
            list[float] or None: Map-center coordinates, using ego first,
                target agents second, and all remaining objects last.
        """
        if ego_state is not None:
            center = ego_state.get("state", {}).get("center")
            if center is not None:
                return center

        centers = [
            obj["current_state"]["center"]
            for obj in objects
            if obj["target_agent"] and obj["current_state"].get("center") is not None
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
        """Retain scenario-map geometry near the current sample.

        Args:
            map_path (Path): Native AV2 scenario map JSON path.
            center (Sequence[float] or None): Map-center position.

        Returns:
            dict or None: Local `lanes`, `polygons`, and `polylines`, or None
                when no map center is available.
        """
        if center is None:
            return None
        full_map = self._load_map_json(map_path)
        center = np.asarray(center[:2], dtype=float)

        lanes = []
        for lane in full_map.get("lanes", []):
            if not self._within_radius(lane["centerline"], center):
                continue
            lanes.append(lane)
            if len(lanes) >= self.max_map_polylines:
                break

        polygons = [
            polygon for polygon in full_map.get("polygons", [])
            if self._within_radius(polygon["polygon"], center)
        ]
        return {"lanes": lanes, "polygons": polygons, "polylines": []}

    def _load_map_json(self, map_path):
        """Load, convert, and cache one native AV2 scenario map.

        Args:
            map_path (Path): Native AV2 scenario map JSON path.

        Returns:
            dict: Parsed vector-map fields in the canonical geometry format.
        """
        key = str(map_path)
        if key not in self._map_cache:
            with open(map_path, "r") as f:
                self._map_cache[key] = self._parse_map_json(json.load(f))
        return self._map_cache[key]

    def _parse_map_json(self, data):
        """Convert native AV2 map JSON into canonical vector geometry.

        Args:
            data (dict): Decoded AV2 map JSON containing lane segments,
                pedestrian crossings, and drivable areas.

        Returns:
            dict: Canonical `lanes`, `polygons`, and `polylines` fields.
        """
        lanes = []
        for lane_id, lane in (data.get("lane_segments") or {}).items():
            left_boundary = self._points_to_xy(lane.get("left_lane_boundary"))
            right_boundary = self._points_to_xy(lane.get("right_lane_boundary"))
            centerline = self._centerline_from_boundaries(
                left_boundary,
                right_boundary,
            )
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

    def _centerline_from_boundaries(self, left_boundary, right_boundary):
        """Derive an AV2 lane centerline from its left and right boundaries.

        Args:
            left_boundary (np.ndarray): Left boundary with shape `[L, 2]`.
            right_boundary (np.ndarray): Right boundary with shape `[R, 2]`.

        Returns:
            np.ndarray: Midpoint centerline with shape `[C, 2]`, or an empty
                array when either boundary is unavailable.
        """
        if left_boundary.shape[0] == 0 or right_boundary.shape[0] == 0:
            return np.empty((0, 2), dtype=float)

        if left_boundary.shape[0] == 1:
            return (np.repeat(left_boundary, right_boundary.shape[0], axis=0)
                    + right_boundary) / 2.0
        if right_boundary.shape[0] == 1:
            return (left_boundary
                    + np.repeat(right_boundary, left_boundary.shape[0], axis=0)) / 2.0

        left_points = resample_polyline(left_boundary, self.centerline_points)
        right_points = resample_polyline(right_boundary, self.centerline_points)
        return (left_points + right_points) / 2.0

    @staticmethod
    def _points_to_xy(points):
        """Convert native AV2 point dictionaries into planar coordinates.

        Args:
            points (list[dict] or None): Native points containing `x` and `y`.

        Returns:
            np.ndarray: Coordinates with shape `[N, 2]`; empty when no valid
                points are supplied.
        """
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
        """Close valid polygon geometry by repeating its first vertex.

        Args:
            points (array-like): Planar polygon vertices with shape `[N, 2]`.

        Returns:
            np.ndarray or None: Closed polygon coordinates, or None when fewer
                than three valid vertices are provided.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] < 3:
            return None
        if np.linalg.norm(points[0] - points[-1]) > 1e-6:
            points = np.vstack([points, points[0]])
        return points

    def _within_radius(self, points, center):
        """Check whether geometry intersects the configured local-map radius.

        Args:
            points (array-like): Geometry coordinates with shape `[N, D]`.
            center (np.ndarray): Planar map-center coordinates.

        Returns:
            bool: True when at least one geometry point lies within
                `map_radius` of the center.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            return False
        distances = np.linalg.norm(points[:, :2] - center[None, :2], axis=1)
        return bool(np.min(distances) <= self.map_radius)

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
        if self.common_coordinates:
            return to_common_sample(sample, "argoverse2")
        return sample
