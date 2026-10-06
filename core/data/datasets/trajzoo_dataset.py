#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import pickle
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from core.data.coordinates import configure_coordinates, to_common_scene
from core.utils.categories import CANONICAL_CLASSES


class TrajZooDataset(BaseTrajectoryDataset):
    """
    Generic reader for data converted into the TrajZoo `trajzoo_v1` format.

    Datasets that are not implemented natively are turned into this format by a
    converter. This class assumes the converter produced a valid file and reads
    it directly: it does NOT guess, coerce, or fall back between field names.
    Any field that is missing or has the wrong type raises an error naming the
    offending field, so that a converter author gets an immediate, specific
    signal about what is out of contract.

    Input contract (`trajzoo_v1`)
    -----------------------------
    A four-level nested structure: dataset -> scenarios -> scenes -> objects.

        {
          "format": "trajzoo_v1",          # required
          "dataset": <str>,                # required
          "fps": <float>,                  # required, written by converter
          "coordinate_frame": <str>,       # optional pair: actual returned XY frame
          "coordinate_units": <str>,       # optional pair: units of returned XY
          "coordinate_convention": <str>,  # optional: waymo_v1 for canonical data
          "scenarios": [                   # required
            {
              "scenario_id": <str>,        # required
              "scenes": [                  # required, ALREADY in chronological order
                {
                  "scene_id":     <str>,   # required
                  "timestamp_seconds": <float>, # required, strictly increasing
                  "ego_state":    <dict|None>,   # required key
                  "sensors_data": <dict|None>,   # required key
                  "map_data":     <dict|None>,   # required key
                  "metadata":     <dict|None>,   # required key
                  "objects": [             # required
                    {
                      "track_id":       <str>,    # required
                      "agent_class":    <str>,    # required
                      "target_agent":   <bool>,   # required
                      "use_as_context": <bool>,   # required
                      "use_as_past":    <bool>,   # required
                      "metadata": {               # required
                        "raw_class": <str>,       # required, native category
                        ...                        # other optional object metadata
                      },
                      "state": {                  # required
                        "center":   [x, y],       # required
                        "heading":  <float|None>, # optional (may be absent)
                        "velocity": [vx, vy]|None,# optional (may be absent)
                        "bbox":     [cx, cy, cz, length, width, height]|None,
                                                    # optional world-frame 3D box
                        ...                        # other optional state fields
                      }
                    },
                    ...
                  ]
                },
                ...
              ]
            },
            ...
          ]
        }

    Required vs optional fields
    ---------------------------
    Required fields must be present (and, where typed, of the right type) or an
    error is raised. Optional fields may be absent entirely; when present their
    value may be None. Both ego and objects use the same `state` shape, so they
    are accessed identically via `state["center"]`, `state["heading"]`, etc.
    The coordinate declaration is an exception: both nonempty string fields
    must be supplied together. When absent, only documented repository-converter
    conventions are known; other sources retain unknown dataset coordinate
    attributes and must declare them before coordinate-sensitive export.

    Output sample (one window, one current scene)
    ---------------------------------------------
    The current scene is the observation point and is kept SEPARATE from the
    past: it is stored under `current_state`, never inside `past_traj`.

        {
          "sample_id":    <str>,
          "scenario_id":  <str>,
          "scene_id":     <str>,           # the current scene id
          "ego_state":    <dict|None>,
          "sensors_data": <dict|None>,
          "map_data":     <dict|None>,
          "metadata":     <dict>,
          "objects": [
            {
              "track_id":        <str>,
              "agent_class":     <str>,
              "target_agent":    <bool>,
              "use_as_context":  <bool>,
              "use_as_past":     <bool>,
              "past_traj":       [[x, y], ...],     # up to obs_len - 1 entries
              "past_heading":    [...],
              "past_velocity":   [...],
              "current_state":   {"center", "heading", "velocity", "bbox"},
              "future_traj":     [[x, y], ...],     # up to pred_len entries
              "future_heading":  [...],
              "future_velocity": [...],
              "metadata":        {"raw_class": <str>, ...},
            },
            ...
          ]
        }
    """

    FORMAT = "trajzoo_v1"
    # Contracts of the repository's existing converters, not a generic
    # assumption that all converted trajectories are metric world positions.
    # Explicit top-level declarations take precedence for custom conversions.
    _CONVERTER_COORDINATES = {
        "deepaccident": ("world", "meters"),
        "opv2v": ("world", "meters"),
        "v2v4real": ("world", "meters"),
        "emt": ("image", "pixels"),
    }
    MAP_ENVELOPE_KEYS = (
        "available",
        "coordinate_frame",
        "lanes",
        "polygons",
        "polylines",
        "source",
    )
    LEGACY_MAP_ENVELOPE_KEYS = ("vector", "center", "radius")
    MAP_LANE_KEYS = (
        "id",
        "centerline",
        "predecessors",
        "successors",
        "left_neighbor",
        "right_neighbor",
        "is_intersection",
        "has_traffic_control",
        "turn_direction",
    )
    MAP_POLYGON_TYPES = {"crosswalk", "drivable_area", "intersection"}
    MAP_POLYLINE_TYPES = {"road_edge", "road_line"}
    MAP_TURN_DIRECTIONS = {"left", "right", "none"}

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
        source_selection=None,
        **kwargs,
    ):
        """
        Load and window a converted TrajZoo split.

        Args:
            root (str or Path): Directory containing the `<split>.pkl` files.
            split (str): Split name, used to locate `<split>.pkl` and to build
                sample ids.
            obs_len (int): Full observation length in scenes (see base class).
            pred_len (int): Prediction horizon in scenes (see base class).
            native_fps (float or None): Native trajectory frequency, or None
                when it will be read from converted data.
            sample_fps (float or None): Requested output frequency; None
                preserves the native frequency.
            max_scenarios (int or None): Optional cap on non-empty scenarios
                after filtering/fraction.
            load_map (bool): Whether output samples should include stored map_data.
            common_coordinates (bool): Return a verified right-handed metric
                world convention when enabled. Defaults to preserving the
                coordinates stored in the converted split.
            **kwargs: Forwarded to `BaseTrajectoryDataset` (e.g. min_obs_len,
                min_pred_len, sliding_window,
                sample_fraction, sample_seed).

        Returns:
            None
        """
        self.root = Path(root)
        self.split = str(split)
        self.data = self._load_file()
        if "coordinate_frame" in self.data:
            self.coordinate_frame = self.data["coordinate_frame"]
            self.coordinate_units = self.data["coordinate_units"]
        else:
            self.coordinate_frame, self.coordinate_units = self._CONVERTER_COORDINATES.get(
                self.data["dataset"], (None, None),
            )

        converted_fps = float(self.data["fps"])
        if native_fps is not None and not math.isclose(
            float(native_fps),
            converted_fps,
        ):
            raise ValueError(
                f"Configured native_fps={native_fps} does not match "
                f"converter fps={converted_fps} in {self.split}.pkl."
            )
        if sample_fps is not None and not math.isclose(
            float(sample_fps),
            converted_fps,
        ):
            raise ValueError(
                "TrajZooDataset does not resample converted trajectories; "
                f"sample_fps={sample_fps} must match converter "
                f"fps={converted_fps}."
            )

        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=converted_fps,
            sample_fps=converted_fps,
            source_selection=source_selection,
            **kwargs,
        )
        self.max_scenarios = (
            None if max_scenarios is None else int(max_scenarios)
        )
        self.load_map = bool(load_map)
        self._validate_parameters()

        self.dataset_name = self.data["dataset"]
        self._source_coordinate_profile = self._coordinate_profile(
            common_coordinates,
        )
        configure_coordinates(
            self,
            common_coordinates,
            self._source_coordinate_profile,
        )
        self.samples = self._build_samples()

    def _coordinate_profile(self, common_coordinates):
        """Resolve the verified convention without inferring custom sources."""
        if not isinstance(common_coordinates, bool):
            raise TypeError("common_coordinates must be a boolean.")
        metric_world = (
            self.coordinate_frame in {"world", "global"}
            and self.coordinate_units == "meters"
        )
        convention = self.data.get("coordinate_convention")
        has_convention = "coordinate_convention" in self.data
        if not common_coordinates:
            if convention == "waymo_v1" and metric_world:
                return "waymo"
            if has_convention:
                return "converted_custom"
            known_coordinates = self._CONVERTER_COORDINATES.get(self.dataset_name)
            if known_coordinates is not None and (
                (self.coordinate_frame, self.coordinate_units) != known_coordinates
                and not (metric_world and known_coordinates == ("world", "meters"))
            ):
                return "converted_custom"
            return self.dataset_name if known_coordinates is not None else "converted_custom"

        if not metric_world:
            raise ValueError(
                "common_coordinates=True requires converted world/global "
                "coordinates in meters; got "
                f"frame={self.coordinate_frame!r}, "
                f"units={self.coordinate_units!r}."
            )

        if convention == "waymo_v1":
            return "waymo"
        if has_convention:
            raise ValueError(
                "Unsupported converted coordinate_convention "
                f"{convention!r} for common_coordinates=True."
            )
        if self.dataset_name not in {"opv2v", "deepaccident", "v2v4real"}:
            raise ValueError(
                "common_coordinates=True requires a verified converted "
                f"source convention for dataset {self.dataset_name!r}; "
                "already-canonical metric world data may declare "
                "coordinate_convention='waymo_v1'."
            )
        return self.dataset_name

    def _validate_parameters(self):
        """Validate configured TrajZoo dataset parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive when provided.")

    # ------------------------------------------------------------------ #
    # Loading and validation                                             #
    # ------------------------------------------------------------------ #

    def _load_file(self):
        """
        Load the split pickle and validate it against the trajzoo_v1 contract.

        Args:
            None

        Returns:
            dict: The validated raw data dictionary.

        Raises:
            FileNotFoundError: If the split file does not exist.
            KeyError, TypeError, ValueError: If the data violates the contract.
        """
        path = self._resolve_split_path()
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._validate(data, path)
        return data

    def _resolve_split_path(self):
        """
        Locate the `<split>.pkl` file under the dataset root.

        Args:
            None

        Returns:
            Path: Path to the split pickle file.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = self.root / f"{self.split}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"Could not find TrajZoo split file: {path}")
        return path

    def _validate(self, data, path):
        """
        Check that `data` conforms to the trajzoo_v1 input contract, raising a
        descriptive error on the first violation. Validation runs once, up
        front, so the rest of the class can read fields without re-checking.

        Args:
            data (dict): The raw loaded data.
            path (Path): Source file path, used in error messages.

        Returns:
            None

        Raises:
            KeyError, TypeError, ValueError: On the first contract violation.
        """
        self._require_keys(
            data,
            ("format", "dataset", "fps", "scenarios"),
            where="top level",
        )
        if data["format"] != self.FORMAT:
            raise ValueError(
                f"Unsupported TrajZoo format in {path}: "
                f"expected '{self.FORMAT}', got '{data['format']}'."
            )
        self._validate_non_empty_string(data["dataset"], field="dataset", where="top level")
        self._validate_positive_number(data["fps"], field="fps", where="top level")
        coordinates = ("coordinate_frame", "coordinate_units")
        if any(field in data for field in coordinates):
            self._require_keys(data, coordinates, where="top level coordinate declaration")
            for field in coordinates:
                self._validate_non_empty_string(data[field], field=field, where="top level")
        self._require_type(data["scenarios"], list, where="'scenarios'")

        scenario_ids = set()
        for scenario in data["scenarios"]:
            self._require_keys(scenario, ("scenario_id",), where="scenario")
            scenario_id = scenario["scenario_id"]
            self._validate_non_empty_string(
                scenario_id,
                field="scenario_id",
                where="scenario",
            )
            if scenario_id in scenario_ids:
                raise ValueError(f"Duplicate scenario_id {scenario_id!r}.")
            scenario_ids.add(scenario_id)
            self._validate_scenario(scenario)

    def _validate_scenario(self, scenario):
        """
        Validate one scenario and all of its scenes.

        Args:
            scenario (dict): A scenario record.

        Returns:
            None

        Raises:
            KeyError, TypeError: On a contract violation in this scenario.
        """
        self._require_keys(scenario, ("scenario_id", "scenes"), where="scenario")
        scenario_id = scenario["scenario_id"]
        self._validate_non_empty_string(
            scenario_id,
            field="scenario_id",
            where="scenario",
        )
        self._require_type(scenario["scenes"], list, where=f"scenario '{scenario_id}' scenes")

        scene_ids = set()
        previous_timestamp = None
        for scene in scenario["scenes"]:
            self._require_keys(scene, ("scene_id",), where=f"scenario '{scenario_id}' scene")
            scene_id = scene["scene_id"]
            self._validate_non_empty_string(
                scene_id,
                field="scene_id",
                where=f"scenario {scenario_id!r}",
            )
            if scene_id in scene_ids:
                raise ValueError(
                    f"Duplicate scene_id {scene_id!r} in scenario "
                    f"{scenario_id!r}."
                )
            scene_ids.add(scene_id)
            self._validate_scene(scene, scenario_id)
            timestamp = float(scene["timestamp_seconds"])
            if (
                previous_timestamp is not None
                and timestamp <= previous_timestamp
            ):
                raise ValueError(
                    f"Scenes in scenario {scenario_id!r} must have strictly "
                    "increasing timestamp_seconds values; got "
                    f"{timestamp} after {previous_timestamp}."
                )
            previous_timestamp = timestamp

    def _validate_scene(self, scene, scenario_id):
        """
        Validate one scene and all of its objects.

        Args:
            scene (dict): A scene record.
            scenario_id (str): Owning scenario id, used in error messages.

        Returns:
            None

        Raises:
            KeyError, TypeError: On a contract violation in this scene.
        """
        where = f"scene in scenario '{scenario_id}'"
        self._require_keys(
            scene,
            (
                "scene_id",
                "timestamp_seconds",
                "ego_state",
                "sensors_data",
                "map_data",
                "metadata",
                "objects",
            ),
            where=where,
        )
        self._validate_non_empty_string(
            scene["scene_id"],
            field="scene_id",
            where=where,
        )
        self._require_type(scene["objects"], list, where=f"'objects' in {where}")
        self._validate_finite_number(
            scene["timestamp_seconds"],
            field="timestamp_seconds",
            where=where,
        )
        if scene["metadata"] is not None:
            self._require_type(
                scene["metadata"],
                dict,
                where=f"'metadata' in {where}",
            )
        self._validate_ego_state(scene["ego_state"], scene["scene_id"], scenario_id)
        self._validate_sensors_data(
            scene["sensors_data"], scene["scene_id"], scenario_id
        )
        self._validate_map_data(scene["map_data"], scene["scene_id"], scenario_id)

        track_ids = set()
        for obj in scene["objects"]:
            self._require_keys(obj, ("track_id",), where=f"object in {where}")
            track_id = obj["track_id"]
            self._validate_non_empty_string(
                track_id,
                field="track_id",
                where=where,
            )
            if track_id in track_ids:
                raise ValueError(
                    f"Duplicate track_id {track_id!r} in scene "
                    f"{scene['scene_id']!r} (scenario {scenario_id!r})."
                )
            track_ids.add(track_id)
            self._validate_object(obj, scene["scene_id"], scenario_id)

    def _validate_ego_state(self, ego_state, scene_id, scenario_id):
        """
        Validate the optional ego vehicle state.

        An absent ego vehicle is represented by None. When present,
        `ego_state` must contain a `state` dict with a finite two-dimensional
        `center`. Optional `heading`, `velocity`, and `bbox` fields are also
        validated when present and not None.

        Args:
            ego_state (dict or None): Ego state payload to validate.
            scene_id (str): Owning scene id, used in error messages.
            scenario_id (str): Owning scenario id, used in error messages.

        Returns:
            None

        Raises:
            KeyError, TypeError, ValueError: On the first ego-state contract
                violation.
        """
        if ego_state is None:
            return

        where = f"ego_state in scene '{scene_id}' (scenario '{scenario_id}')"
        self._require_type(ego_state, dict, where=where)
        self._require_keys(ego_state, ("state",), where=where)

        self._validate_state(ego_state["state"], where=f"'state' in {where}")

    def _validate_sensors_data(self, sensors_data, scene_id, scenario_id):
        """
        Validate sensor paths and their optional calibration matrices.

        Args:
            sensors_data (dict or None): Sensor payload to validate.
            scene_id (str): Owning scene id, used in error messages.
            scenario_id (str): Owning scenario id, used in error messages.

        Returns:
            None

        Raises:
            KeyError, TypeError, ValueError: On the first sensor contract
                violation.
        """
        if sensors_data is None:
            return

        where = f"sensors_data in scene '{scene_id}' (scenario '{scenario_id}')"
        self._require_type(sensors_data, dict, where=where)
        self._require_keys(
            sensors_data,
            ("images", "lidar", "calibration"),
            where=where,
        )

        images = sensors_data["images"]
        self._require_type(images, list, where=f"'images' in {where}")
        for index, path in enumerate(images):
            self._validate_non_empty_string(
                path,
                field=f"images[{index}]",
                where=where,
            )

        lidar = sensors_data["lidar"]
        if lidar is not None:
            self._validate_non_empty_string(lidar, field="lidar", where=where)

        calibration = sensors_data["calibration"]
        if calibration is None:
            return

        calibration_where = f"'calibration' in {where}"
        self._require_type(calibration, dict, where=calibration_where)
        self._require_keys(
            calibration,
            ("lidar_to_world", "camera_to_lidar", "camera_intrinsics"),
            where=calibration_where,
        )
        self._validate_matrix(
            calibration["lidar_to_world"],
            rows=4,
            columns=4,
            field="lidar_to_world",
            where=calibration_where,
            optional=True,
        )

        for field, rows, columns in (
            ("camera_to_lidar", 4, 4),
            ("camera_intrinsics", 3, 3),
        ):
            matrices = calibration[field]
            self._require_type(matrices, list, where=f"'{field}' in {calibration_where}")
            if len(matrices) != len(images):
                raise ValueError(
                    f"Expected '{field}' in {calibration_where} to contain one "
                    f"entry per image ({len(images)}), got {len(matrices)}."
                )
            for index, matrix in enumerate(matrices):
                self._validate_matrix(
                    matrix,
                    rows=rows,
                    columns=columns,
                    field=f"{field}[{index}]",
                    where=calibration_where,
                    optional=True,
                )

    @staticmethod
    def _validate_matrix(matrix, rows, columns, field, where, optional=False):
        """
        Validate one finite nested-list matrix with an exact shape.

        Args:
            matrix (list or None): Matrix value to validate.
            rows (int): Required number of rows.
            columns (int): Required number of columns.
            field (str): Field name used in error messages.
            where (str): Human-readable location used in error messages.
            optional (bool): Whether None is accepted.

        Returns:
            None

        Raises:
            TypeError, ValueError: If the matrix has the wrong shape, contains
                non-numeric values, or contains non-finite values.
        """
        if matrix is None and optional:
            return
        if not isinstance(matrix, list) or len(matrix) != rows:
            raise ValueError(
                f"Expected '{field}' in {where} to have shape "
                f"[{rows}, {columns}]."
            )
        for row_index, row in enumerate(matrix):
            if not isinstance(row, list) or len(row) != columns:
                raise ValueError(
                    f"Expected row {row_index} of '{field}' in {where} to "
                    f"contain {columns} values."
                )
            for column_index, value in enumerate(row):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(
                        f"Expected numeric value at [{row_index}, {column_index}] "
                        f"of '{field}' in {where}, got {type(value).__name__}."
                    )
                if not math.isfinite(float(value)):
                    raise ValueError(
                        f"Expected finite value at [{row_index}, {column_index}] "
                        f"of '{field}' in {where}, got {value}."
                    )

    def _validate_map_data(self, map_data, scene_id, scenario_id):
        """
        Validate converted scene `map_data` against the unified HD-map contract.

        This is the contract shared by native readers and converted TrajZoo
        files: `map_data` is either None or a dict with the top-level keys
        `available`, `coordinate_frame`, `lanes`, `polygons`, `polylines`, and
        `source`. Lanes must expose `centerline`; polygons and polylines must
        be typed; all geometry must be finite 2D `[x, y]` points.

        The validator is intentionally strict. It does not crop maps, adapt
        dataset-specific schemas, infer missing fields, or migrate legacy map
        envelopes such as `vector`, `center`, or `radius`. Converters are
        responsible for writing map_data in this unified contract.

        Args:
            map_data (dict or None): Scene map payload to validate.
            scene_id (str): Owning scene id, used in error messages.
            scenario_id (str): Owning scenario id, used in error messages.

        Returns:
            None

        Raises:
            KeyError, TypeError, ValueError: On the first map contract
                violation.
        """
        where = f"map_data in scene '{scene_id}' (scenario '{scenario_id}')"
        if map_data is None:
            return

        self._require_type(map_data, dict, where=where)
        legacy_keys = [key for key in self.LEGACY_MAP_ENVELOPE_KEYS if key in map_data]
        if legacy_keys:
            raise KeyError(
                f"Legacy map envelope key(s) {legacy_keys} are not allowed at {where}; "
                f"use the unified HD-map contract keys {list(self.MAP_ENVELOPE_KEYS)}."
            )

        self._require_keys(map_data, self.MAP_ENVELOPE_KEYS, where=where)
        self._require_type(map_data["available"], bool, where=f"'available' in {where}")
        self._require_type(
            map_data["coordinate_frame"],
            str,
            where=f"'coordinate_frame' in {where}",
        )
        self._validate_non_empty_string(
            map_data["coordinate_frame"],
            field="coordinate_frame",
            where=where,
        )
        self._require_type(map_data["lanes"], list, where=f"'lanes' in {where}")
        self._require_type(map_data["polygons"], list, where=f"'polygons' in {where}")
        self._require_type(map_data["polylines"], list, where=f"'polylines' in {where}")
        self._require_type(map_data["source"], dict, where=f"'source' in {where}")

        has_geometry = any(map_data[key] for key in ("lanes", "polygons", "polylines"))
        if map_data["available"] != has_geometry:
            raise ValueError(
                f"'available' in {where} must be {has_geometry}; it is True iff "
                "lanes, polygons, or polylines contain geometry."
            )

        for idx, lane in enumerate(map_data["lanes"]):
            self._validate_map_lane(lane, where=f"lane {idx} in {where}")
        for idx, polygon in enumerate(map_data["polygons"]):
            self._validate_map_polygon(polygon, where=f"polygon {idx} in {where}")
        for idx, polyline in enumerate(map_data["polylines"]):
            self._validate_map_polyline(polyline, where=f"polyline {idx} in {where}")

        self._validate_unique_map_ids(map_data["lanes"], "lane", where)
        self._validate_unique_map_ids(map_data["polygons"], "polygon", where)
        self._validate_unique_map_ids(map_data["polylines"], "polyline", where)
        self._validate_lane_references(map_data["lanes"], where)

    def _validate_map_lane(self, lane, where):
        self._require_type(lane, dict, where=where)
        self._require_keys(lane, self.MAP_LANE_KEYS, where=where)
        self._validate_non_empty_string(lane["id"], field="id", where=where)
        self._validate_xy_points(lane["centerline"], min_points=2, field="centerline", where=where)
        self._validate_map_id_list(lane["predecessors"], field="predecessors", where=where)
        self._validate_map_id_list(lane["successors"], field="successors", where=where)
        self._validate_optional_str(lane["left_neighbor"], field="left_neighbor", where=where)
        self._validate_optional_str(lane["right_neighbor"], field="right_neighbor", where=where)
        self._validate_optional_bool(lane["is_intersection"], field="is_intersection", where=where)
        self._validate_optional_bool(
            lane["has_traffic_control"],
            field="has_traffic_control",
            where=where,
        )
        self._validate_turn_direction(lane["turn_direction"], where=where)

    def _validate_map_polygon(self, polygon, where):
        self._require_type(polygon, dict, where=where)
        self._require_keys(polygon, ("id", "type", "polygon"), where=where)
        self._validate_non_empty_string(polygon["id"], field="id", where=where)
        self._validate_map_type(
            polygon["type"],
            allowed=self.MAP_POLYGON_TYPES,
            field="type",
            where=where,
        )
        self._validate_xy_points(polygon["polygon"], min_points=3, field="polygon", where=where)

    def _validate_map_polyline(self, polyline, where):
        self._require_type(polyline, dict, where=where)
        self._require_keys(polyline, ("id", "type", "polyline"), where=where)
        self._validate_non_empty_string(polyline["id"], field="id", where=where)
        self._validate_map_type(
            polyline["type"],
            allowed=self.MAP_POLYLINE_TYPES,
            field="type",
            where=where,
        )
        self._validate_xy_points(polyline["polyline"], min_points=2, field="polyline", where=where)

    def _validate_map_id_list(self, values, field, where):
        self._require_type(values, list, where=f"'{field}' in {where}")
        for idx, value in enumerate(values):
            self._validate_non_empty_string(
                value,
                field=f"{field}[{idx}]",
                where=where,
            )

    def _validate_optional_str(self, value, field, where):
        if value is None:
            return
        self._validate_non_empty_string(value, field=field, where=where)

    def _validate_optional_bool(self, value, field, where):
        if value is None:
            return
        self._require_type(value, bool, where=f"'{field}' in {where}")

    def _validate_turn_direction(self, value, where):
        if value is None:
            return
        self._validate_map_type(
            value,
            allowed=self.MAP_TURN_DIRECTIONS,
            field="turn_direction",
            where=where,
        )

    def _validate_map_type(self, value, allowed, field, where):
        self._require_type(value, str, where=f"'{field}' in {where}")
        if value not in allowed:
            raise ValueError(
                f"Unsupported map '{field}' value '{value}' in {where}. "
                f"Allowed values: {sorted(allowed)}."
            )

    def _validate_unique_map_ids(self, features, feature_name, where):
        """Require unique identifiers within one map-feature collection.

        Args:
            features (list[dict]): Map features containing validated `id` keys.
            feature_name (str): Feature label used in validation errors.
            where (str): Human-readable map location used in errors.

        Returns:
            None.

        Raises:
            ValueError: If an identifier occurs more than once.
        """
        identifiers = set()
        for feature in features:
            identifier = feature["id"]
            if identifier in identifiers:
                raise ValueError(
                    f"Duplicate {feature_name} id {identifier!r} in {where}."
                )
            identifiers.add(identifier)

    def _validate_lane_references(self, lanes, where):
        """Require lane-topology references to identify retained lanes.

        Args:
            lanes (list[dict]): Validated lane dictionaries.
            where (str): Human-readable map location used in errors.

        Returns:
            None.

        Raises:
            ValueError: If a predecessor, successor, or neighbor is missing.
        """
        lane_ids = {lane["id"] for lane in lanes}
        for lane in lanes:
            references = [
                *lane["predecessors"],
                *lane["successors"],
            ]
            for neighbor_field in ("left_neighbor", "right_neighbor"):
                neighbor = lane[neighbor_field]
                if neighbor is not None:
                    references.append(neighbor)
            missing = sorted(set(references) - lane_ids)
            if missing:
                raise ValueError(
                    f"Lane {lane['id']!r} in {where} references missing "
                    f"lane id(s) {missing}."
                )

    def _validate_xy_points(self, points, min_points, field, where):
        if not isinstance(points, list):
            raise TypeError(
                f"Expected a list of [x, y] points for '{field}' in {where}, "
                f"got {type(points).__name__}."
            )
        if len(points) < int(min_points):
            raise ValueError(
                f"Expected at least {int(min_points)} point(s) for '{field}' in {where}, "
                f"got {len(points)}."
            )
        for idx, point in enumerate(points):
            if not isinstance(point, list):
                raise TypeError(
                    f"Expected point {idx} of '{field}' in {where} to be [x, y], "
                    f"got {type(point).__name__}."
                )
            if len(point) != 2:
                raise ValueError(
                    f"Expected point {idx} of '{field}' in {where} to have exactly "
                    f"2 coordinates [x, y], got {len(point)}."
                )
            for coord_idx, coord in enumerate(point):
                if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                    raise TypeError(
                        f"Expected numeric coordinate {coord_idx} of point {idx} "
                        f"for '{field}' in {where}, got {type(coord).__name__}."
                    )
                if not math.isfinite(float(coord)):
                    raise ValueError(
                        f"Expected finite coordinate {coord_idx} of point {idx} "
                        f"for '{field}' in {where}, got {coord}."
                    )

    def _validate_state(self, state, where):
        """Validate the shared object/ego kinematic state contract.

        Args:
            state (dict): State containing required `center` and optional
                `heading`, `velocity`, and `bbox` fields.
            where (str): Human-readable state location used in errors.

        Returns:
            None.

        Raises:
            KeyError, TypeError, ValueError: If a required field is absent or
                a validated kinematic value has the wrong shape or value.
        """
        self._require_type(state, dict, where=where)
        self._require_keys(state, ("center",), where=where)
        self._validate_xy_points(
            [state["center"]],
            min_points=1,
            field="center",
            where=where,
        )

        velocity = state.get("velocity")
        if velocity is not None:
            self._validate_xy_points(
                [velocity],
                min_points=1,
                field="velocity",
                where=where,
            )

        heading = state.get("heading")
        if heading is not None:
            if isinstance(heading, bool) or not isinstance(heading, (int, float)):
                raise TypeError(
                    f"Expected numeric 'heading' in {where}, got "
                    f"{type(heading).__name__}."
                )
            if not math.isfinite(float(heading)):
                raise ValueError(
                    f"Expected finite 'heading' in {where}, got {heading}."
                )

        if "z" in state:
            raise KeyError(
                f"Standalone 'z' is not part of the state contract in {where}; "
                "store center_z inside 'bbox'."
            )

        bbox = state.get("bbox")
        if bbox is not None:
            if not isinstance(bbox, list):
                raise TypeError(
                    f"Expected 'bbox' in {where} to be a list, got "
                    f"{type(bbox).__name__}."
                )
            if len(bbox) != 6:
                raise ValueError(
                    f"Expected 'bbox' in {where} to contain exactly 6 values "
                    f"[center_x, center_y, center_z, length, width, height], "
                    f"got {len(bbox)}."
                )
            for index, value in enumerate(bbox):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(
                        f"Expected numeric bbox value {index} in {where}, got "
                        f"{type(value).__name__}."
                    )
                if not math.isfinite(float(value)):
                    raise ValueError(
                        f"Expected finite bbox value {index} in {where}, got {value}."
                    )

    def _validate_object(self, obj, scene_id, scenario_id):
        """
        Validate one object's required identity, flags, and state.

        Args:
            obj (dict): An object record.
            scene_id (str): Owning scene id, used in error messages.
            scenario_id (str): Owning scenario id, used in error messages.

        Returns:
            None

        Raises:
            KeyError, TypeError: On a contract violation in this object.
        """
        where = f"object in scene '{scene_id}' (scenario '{scenario_id}')"
        self._require_keys(
            obj,
            (
                "track_id",
                "agent_class",
                "target_agent",
                "use_as_context",
                "use_as_past",
                "state",
                "metadata",
            ),
            where=where,
        )
        self._validate_non_empty_string(
            obj["track_id"],
            field="track_id",
            where=where,
        )
        self._validate_non_empty_string(
            obj["agent_class"],
            field="agent_class",
            where=where,
        )
        if obj["agent_class"] not in CANONICAL_CLASSES:
            raise ValueError(
                f"Unsupported canonical agent_class {obj['agent_class']!r} "
                f"in {where}. Allowed values: {list(CANONICAL_CLASSES)}."
            )

        metadata_where = f"'metadata' in {where}"
        self._require_type(obj["metadata"], dict, where=metadata_where)
        self._require_keys(
            obj["metadata"],
            ("raw_class",),
            where=metadata_where,
        )
        self._validate_non_empty_string(
            obj["metadata"]["raw_class"],
            field="raw_class",
            where=metadata_where,
        )
        image_bbox = obj["metadata"].get("image_bbox")
        if image_bbox is not None:
            if not isinstance(image_bbox, list) or len(image_bbox) != 4:
                raise ValueError(
                    f"Expected 'image_bbox' in {metadata_where} to contain "
                    "[center_x, center_y, width, height]."
                )
            for index, value in enumerate(image_bbox):
                self._validate_finite_number(
                    value,
                    field=f"image_bbox[{index}]",
                    where=metadata_where,
                )
        for flag in ("target_agent", "use_as_context", "use_as_past"):
            self._require_type(obj[flag], bool, where=f"'{flag}' in {where}")

        self._validate_state(obj["state"], where=f"'state' in {where}")

    @staticmethod
    def _validate_non_empty_string(value, field, where):
        """Validate a required non-empty string field.

        Args:
            value: Candidate string value.
            field (str): Field name used in validation errors.
            where (str): Human-readable location used in errors.

        Returns:
            None.

        Raises:
            TypeError: If the value is not a string.
            ValueError: If the string is empty or whitespace only.
        """
        if not isinstance(value, str):
            raise TypeError(
                f"Expected string '{field}' in {where}, got "
                f"{type(value).__name__}."
            )
        if not value.strip():
            raise ValueError(f"'{field}' in {where} must not be empty.")

    @staticmethod
    def _validate_positive_number(value, field, where):
        """Validate a required positive finite numeric field.

        Args:
            value: Candidate numeric value.
            field (str): Field name used in validation errors.
            where (str): Human-readable location used in errors.

        Returns:
            None.

        Raises:
            TypeError: If the value is not numeric.
            ValueError: If the value is non-finite or not positive.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"Expected numeric '{field}' in {where}, got "
                f"{type(value).__name__}."
            )
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(
                f"'{field}' in {where} must be positive and finite."
            )

    @staticmethod
    def _validate_finite_number(value, field, where):
        """Validate a required finite numeric field.

        Args:
            value: Candidate numeric value.
            field (str): Field name used in validation errors.
            where (str): Human-readable location used in errors.

        Returns:
            None.

        Raises:
            TypeError: If the value is not numeric.
            ValueError: If the value is not finite.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"Expected numeric '{field}' in {where}, got "
                f"{type(value).__name__}."
            )
        if not math.isfinite(float(value)):
            raise ValueError(f"'{field}' in {where} must be finite.")

    @staticmethod
    def _require_keys(mapping, keys, where):
        """
        Raise if any required key is missing from `mapping`.

        Args:
            mapping (dict): The dict to check.
            keys (Iterable[str]): Required key names.
            where (str): Human-readable location for error messages.

        Returns:
            None

        Raises:
            TypeError: If `mapping` is not a dict.
            KeyError: If any required key is missing.
        """
        if not isinstance(mapping, dict):
            raise TypeError(f"Expected a dict at {where}, got {type(mapping).__name__}.")
        missing = [key for key in keys if key not in mapping]
        if missing:
            raise KeyError(f"Missing required field(s) {missing} at {where}.")

    @staticmethod
    def _require_type(value, expected_type, where):
        """
        Raise if `value` is not of the expected type.

        Args:
            value: The value to check.
            expected_type (type or tuple[type]): Allowed type(s).
            where (str): Human-readable location for error messages.

        Returns:
            None

        Raises:
            TypeError: If `value` is not an instance of `expected_type`.
        """
        if not isinstance(value, expected_type):
            raise TypeError(
                f"Expected {expected_type.__name__} at {where}, got {type(value).__name__}."
            )

    # ------------------------------------------------------------------ #
    # Sample construction                                                #
    # ------------------------------------------------------------------ #

    def _build_samples(self):
        """
        Build every windowed sample across all (subsampled) scenarios.

        Args:
            None

        Returns:
            list[dict]: All output samples produced by windowing.
        """
        scenarios = self.data["scenarios"]
        if self.source_selection is not None:
            from core.data.source_partition import converted_source_group

            scenarios = self.select_sources(
                scenarios,
                [scenario["scenario_id"] for scenario in scenarios],
                group_ids=[converted_source_group(self.dataset_name, scenario) for scenario in scenarios],
                source_paths=[self.root / f"{self.split}.pkl"] * len(scenarios),
            )
        scenarios = self.select_fraction(scenarios)

        samples = []
        valid_scenarios = 0
        for scenario in scenarios:
            scenario_samples = self._build_scenario_samples(scenario)
            if not scenario_samples:
                continue

            samples.extend(scenario_samples)
            valid_scenarios += 1
            if self.max_scenarios is not None and valid_scenarios >= self.max_scenarios:
                break
        return samples

    def __getitem__(self, index):
        """
        Return one pre-built windowed sample.

        Args:
            index (int): Sample index in [0, len(self)).

        Returns:
            dict: The unified output sample dict.
        """
        sample = self.samples[int(index)]
        return sample

    def _build_scenario_samples(self, scenario):
        """
        Slide the observation window over one scenario's scenes.

        Args:
            scenario (dict): A validated scenario record.

        Returns:
            list[dict]: Output samples produced from this scenario.
        """
        scenes = scenario["scenes"]
        if self.common_coordinates:
            scenes = self._common_timeline_scenes(scenes)
            # Normalize each source scene once. Overlapping windows reuse this
            # view; the loaded pickle remains in its original convention.
            scenes = [
                to_common_scene(scene, self._source_coordinate_profile)
                for scene in scenes
            ]
        scene_objects_by_track = [
            self._objects_by_track(scene)
            for scene in scenes
        ]
        samples = []
        for current_index in self.current_scene_indices(len(scenes)):
            sample = self._build_sample(scenario, scenes, scene_objects_by_track, current_index)
            if sample is not None:
                samples.append(sample)
        return samples

    def _common_timeline_scenes(self, scenes):
        """Repair the known OPV2V counter/time mismatch in the opt-in view.

        OpenCDA saves every second simulator tick at 10 Hz. Historical TrajZoo
        conversion divided that 20 Hz counter by the output FPS instead. Only
        that exact legacy signature is recognized here; already-correct times
        and unrecognized timelines are preserved without FPS validation.
        """
        if self._source_coordinate_profile != "opv2v" or len(scenes) < 2:
            return scenes
        if not math.isclose(self.native_fps, 10.0):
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

    def _build_sample(self, scenario, scenes, scene_objects_by_track, current_index):
        """
        Build one output sample for a window centered on `current_index`.

        Objects must have a consecutive observation suffix satisfying
        `required_obs_len` and a consecutive future prefix satisfying
        `required_pred_len`.

        Args:
            scenario (dict): The owning scenario record.
            scenes (list[dict]): The scenario's ordered scenes.
            scene_objects_by_track (list[dict]): Per-scene object indices
                keyed by track_id.
            current_index (int): Index of the current (observation) scene.

        Returns:
            dict or None: The output sample, or None if no object survives the
                presence requirement (or the future requirement is unmet).
        """
        past_idx = self.past_scene_indices(current_index)
        future_idx = self.future_scene_indices(len(scenes), current_index)
        if future_idx is None:
            return None

        current_scene = scenes[current_index]
        objects = []
        for obj in current_scene["objects"]:
            built = self._build_object(
                scene_objects_by_track,
                obj["track_id"],
                past_idx,
                current_index,
                future_idx,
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
            "sensors_data": current_scene.get("sensors_data"),
            "map_data": current_scene["map_data"] if self.load_map else None,
            "metadata": {
                "dataset": self.dataset_name,
                "timestamp_seconds": current_scene["timestamp_seconds"],
                **(current_scene["metadata"] or {}),
            },
            "objects": objects,
        }

    def _build_object(self, scene_objects_by_track, track_id, past_idx, current_index, future_idx):
        """
        Assemble one object's windowed trajectory across scenes.

        The object must appear in the current scene and in a consecutive past
        suffix satisfying `required_obs_len`. Future must form a contiguous run
        starting immediately after the current scene and is truncated at the
        first missing scene.

        Args:
            scene_objects_by_track (list[dict]): Per-scene object indices
                keyed by track_id.
            track_id (str): The object's track id (stable across scenes).
            past_idx (list[int]): Past-scene indices (current excluded).
            current_index (int): Index of the current (observation) scene.
            future_idx (list[int]): Candidate future-scene indices.

        Returns:
            dict or None: The windowed object dict, or None if the object fails
                the observation requirement or has fewer than
                `required_pred_len` future points.
        """
        current_objects = scene_objects_by_track[current_index]
        if track_id not in current_objects:
            return None

        kept_past = self.consecutive_agent_past_indices(
            past_idx,
            lambda index: track_id in scene_objects_by_track[index],
        )
        if kept_past is None:
            return None
        past_objects = [scene_objects_by_track[index][track_id] for index in kept_past]

        current_obj = current_objects[track_id]

        kept_future = self.consecutive_agent_future_indices(
            future_idx,
            lambda index: track_id in scene_objects_by_track[index],
        )
        future_objects = [
            scene_objects_by_track[index][track_id] for index in kept_future
        ]

        if len(future_objects) < self.required_pred_len:
            return None

        return {
            "track_id": current_obj["track_id"],
            "agent_class": current_obj["agent_class"],
            "target_agent": current_obj["target_agent"],
            "use_as_context": current_obj["use_as_context"],
            "use_as_past": current_obj["use_as_past"],
            "past_traj": [self._center(obj) for obj in past_objects],
            "past_heading": [self._heading(obj) for obj in past_objects],
            "past_velocity": [self._velocity(obj) for obj in past_objects],
            "current_state": {
                "center": self._center(current_obj),
                "heading": self._heading(current_obj),
                "velocity": self._velocity(current_obj),
                "bbox": self._bbox(current_obj),
            },
            "future_traj": [self._center(obj) for obj in future_objects],
            "future_heading": [self._heading(obj) for obj in future_objects],
            "future_velocity": [self._velocity(obj) for obj in future_objects],
            "metadata": dict(current_obj["metadata"]),
        }

    # ------------------------------------------------------------------ #
    # Field access (kinematics live under `state`, like ego)             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _objects_by_track(scene):
        """
        Index a scene's objects by their track_id for fast lookup.

        Args:
            scene (dict): A scene record.

        Returns:
            dict[str, dict]: Mapping from track_id to object record.
        """
        return {obj["track_id"]: obj for obj in scene["objects"]}

    @staticmethod
    def _center(obj):
        """
        Return an object's center position.

        Args:
            obj (dict): An object record.

        Returns:
            list[float]: The [x, y] center (required field).
        """
        return obj["state"]["center"]

    @staticmethod
    def _heading(obj):
        """
        Return an object's heading.

        Args:
            obj (dict): An object record.

        Returns:
            float or None: Heading in radians, or None if absent.
        """
        return obj["state"].get("heading")

    @staticmethod
    def _velocity(obj):
        """
        Return an object's velocity.

        Args:
            obj (dict): An object record.

        Returns:
            list[float] or None: The [vx, vy] velocity, or None if absent.
        """
        return obj["state"].get("velocity")

    @staticmethod
    def _bbox(obj):
        """
        Return an object's bounding box.

        Args:
            obj (dict): An object record.

        Returns:
            The bounding box value, or None if absent.
        """
        return obj["state"].get("bbox")
