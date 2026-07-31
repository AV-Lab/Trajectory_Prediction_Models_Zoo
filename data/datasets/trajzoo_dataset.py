#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from .categories import CANONICAL_CLASSES, to_canonical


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
          "scenarios": [                   # required
            {
              "scenario_id": <str>,        # required
              "scenes": [                  # required, ALREADY in chronological order
                {
                  "scene_id":     <str>,   # required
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
                      "state": {                  # required
                        "center":   [x, y],       # required
                        "heading":  <float|None>, # optional (may be absent)
                        "velocity": [vx, vy]|None,# optional (may be absent)
                        "bbox":     <...|None>,    # optional (may be absent)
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
              "past_traj":       [[x, y], ...],     # num_past entries
              "past_heading":    [...],
              "past_velocity":   [...],
              "current_state":   {"center", "heading", "velocity", "bbox"},
              "future_traj":     [[x, y], ...],     # up to pred_len entries
              "future_heading":  [...],
              "future_velocity": [...],
            },
            ...
          ]
        }
    """

    FORMAT = "trajzoo_v1"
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
        scenario_ids,
        max_scenarios,
        load_map,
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
            scenario_ids (Iterable[str] or None): Optional scenario id filter.
            max_scenarios (int or None): Optional cap on non-empty scenarios
                after filtering/fraction.
            load_map (bool): Whether output samples should include stored map_data.
            **kwargs: Forwarded to `BaseTrajectoryDataset` (e.g. sample_obs_len,
                allow_partial_future, min_future_len, sliding_window,
                sample_fraction, sample_seed).

        Returns:
            None
        """
        super().__init__(obs_len=obs_len, pred_len=pred_len, **kwargs)
        self.root = Path(root)
        self.split = split
        self.scenario_ids = {str(s) for s in scenario_ids} if scenario_ids is not None else None
        self.max_scenarios = (
            None if max_scenarios is None else int(max_scenarios)
        )
        self.load_map = bool(load_map)
        self._validate_parameters()

        self.data = self._load_file()
        self.dataset_name = self.data["dataset"]
        self.class_mapping_path = (
            Path(__file__).with_name("mappings")
            / f"{str(self.dataset_name).strip().lower()}.xml"
        )
        self.class_mapping = self._load_class_mapping()
        self._validate_class_mapping_coverage(self.data)
        self.samples = self._build_samples()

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

    def _load_class_mapping(self):
        """
        Load an optional dataset mapping from ``data/datasets/mappings``.

        Returns:
            dict[str, str] or None: Mapping when the XML exists, else None.

        Raises:
            ValueError: If the dataset XML is malformed or maps to an
                unsupported canonical class.
        """
        path = self.class_mapping_path
        if not path.is_file():
            return None

        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            raise ValueError(f"Could not parse class mapping XML: {path}") from exc

        mapping = {}
        for elem in tree.getroot().findall(".//class"):
            raw_class = elem.get("raw")
            canonical_class = elem.get("canonical")
            if raw_class is None or canonical_class is None:
                raise ValueError(
                    f"Each <class> in {path} must define raw and canonical attributes."
                )
            raw_class = str(raw_class).strip()
            canonical_class = str(canonical_class).strip()
            if not raw_class:
                raise ValueError(f"Class mapping in {path} contains an empty raw class.")
            if canonical_class not in CANONICAL_CLASSES:
                raise ValueError(
                    f"Unsupported canonical class '{canonical_class}' in {path}. "
                    f"Allowed values: {list(CANONICAL_CLASSES)}."
                )
            previous = mapping.get(raw_class)
            if previous is not None and previous != canonical_class:
                raise ValueError(
                    f"Conflicting mapping for raw class '{raw_class}' in {path}: "
                    f"'{previous}' and '{canonical_class}'."
                )
            mapping[raw_class] = canonical_class

        if not mapping:
            raise ValueError(f"Class mapping XML contains no <class> entries: {path}")
        return mapping

    def _validate_class_mapping_coverage(self, data):
        """
        Ensure the dataset XML covers every raw class in converted data.

        Args:
            data (dict): Validated raw data dictionary.

        Returns:
            None

        Raises:
            ValueError: If the dataset XML exists but omits a raw class.
        """
        if self.class_mapping is None:
            return

        raw_classes = set()
        for scenario in data["scenarios"]:
            for scene in scenario["scenes"]:
                for obj in scene["objects"]:
                    raw_classes.add(obj["agent_class"])

        missing = sorted(raw_class for raw_class in raw_classes if raw_class not in self.class_mapping)
        if missing:
            raise ValueError(
                f"Class mapping {self.class_mapping_path} is missing raw class(es): {missing}"
            )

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
        self._require_keys(data, ("format", "dataset", "scenarios"), where="top level")
        if data["format"] != self.FORMAT:
            raise ValueError(
                f"Unsupported TrajZoo format in {path}: "
                f"expected '{self.FORMAT}', got '{data['format']}'."
            )
        self._require_type(data["dataset"], str, where="'dataset'")
        self._require_type(data["scenarios"], list, where="'scenarios'")

        for scenario in data["scenarios"]:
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
        self._require_type(scenario_id, str, where="'scenario_id'")
        self._require_type(scenario["scenes"], list, where=f"scenario '{scenario_id}' scenes")

        for scene in scenario["scenes"]:
            self._validate_scene(scene, scenario_id)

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
            ("scene_id", "ego_state", "sensors_data", "map_data", "metadata", "objects"),
            where=where,
        )
        self._require_type(scene["scene_id"], str, where=f"'scene_id' in {where}")
        self._require_type(scene["objects"], list, where=f"'objects' in {where}")
        self._validate_map_data(scene["map_data"], scene["scene_id"], scenario_id)

        for obj in scene["objects"]:
            self._validate_object(obj, scene["scene_id"], scenario_id)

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

    def _validate_map_lane(self, lane, where):
        self._require_type(lane, dict, where=where)
        self._require_keys(lane, self.MAP_LANE_KEYS, where=where)
        self._require_type(lane["id"], str, where=f"'id' in {where}")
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
        self._require_type(polygon["id"], str, where=f"'id' in {where}")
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
        self._require_type(polyline["id"], str, where=f"'id' in {where}")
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
            self._require_type(value, str, where=f"'{field}[{idx}]' in {where}")

    def _validate_optional_str(self, value, field, where):
        if value is None:
            return
        self._require_type(value, str, where=f"'{field}' in {where}")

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
            ("track_id", "agent_class", "target_agent", "use_as_context", "use_as_past", "state"),
            where=where,
        )
        self._require_type(obj["track_id"], str, where=f"'track_id' in {where}")
        self._require_type(obj["agent_class"], str, where=f"'agent_class' in {where}")
        for flag in ("target_agent", "use_as_context", "use_as_past"):
            self._require_type(obj[flag], bool, where=f"'{flag}' in {where}")

        state = obj["state"]
        self._require_type(state, dict, where=f"'state' in {where}")
        self._require_keys(state, ("center",), where=f"'state' in {where}")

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
        scenarios = [
            scenario
            for scenario in self.data["scenarios"]
            if self.scenario_ids is None or scenario["scenario_id"] in self.scenario_ids
        ]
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
        return self._apply_trajectory_tags(sample)

    def _build_scenario_samples(self, scenario):
        """
        Slide the observation window over one scenario's scenes.

        Args:
            scenario (dict): A validated scenario record.

        Returns:
            list[dict]: Output samples produced from this scenario.
        """
        scenes = scenario["scenes"]
        scene_objects_by_track = [
            self._objects_by_track(scene)
            for scene in scenes
        ]
        samples = []
        for current_index in self.window_current_indices(len(scenes)):
            sample = self._build_sample(scenario, scenes, scene_objects_by_track, current_index)
            if sample is not None:
                samples.append(sample)
        return samples

    def _build_sample(self, scenario, scenes, scene_objects_by_track, current_index):
        """
        Build one output sample for a window centered on `current_index`.

        Only objects that are present in every required scene (all past scenes,
        the current scene, and all selected future scenes) are kept.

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
        past_idx = self.past_indices(current_index)
        future_idx = self.future_indices(len(scenes), current_index)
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
                **(current_scene["metadata"] or {}),
            },
            "objects": objects,
        }

    def _build_object(self, scene_objects_by_track, track_id, past_idx, current_index, future_idx):
        """
        Assemble one object's windowed trajectory across scenes.

        The object must appear in every past scene and the current scene. For
        the future it must appear in a contiguous run starting right after the
        current scene; the run is truncated at the first scene where it is
        missing.

        Args:
            scene_objects_by_track (list[dict]): Per-scene object indices
                keyed by track_id.
            track_id (str): The object's track id (stable across scenes).
            past_idx (list[int]): Past-scene indices (current excluded).
            current_index (int): Index of the current (observation) scene.
            future_idx (list[int]): Candidate future-scene indices.

        Returns:
            dict or None: The windowed object dict, or None if the object fails
                the past/current presence requirement or, under partial-future
                mode, has fewer than `min_future_len` future points.
        """
        # Past and current presence are mandatory.
        required_idx = past_idx + [current_index]
        scene_objects = [scene_objects_by_track[i] for i in required_idx]
        if any(track_id not in by_track for by_track in scene_objects):
            return None

        past_objects = scene_objects[:-1]
        current_obj = scene_objects[-1][track_id]

        # Keep future scenes only up to the first one where the object vanishes.
        future_objects = []
        for i in future_idx:
            by_track = scene_objects_by_track[i]
            if track_id not in by_track:
                break
            future_objects.append(by_track[track_id])

        if self.allow_partial_future:
            if len(future_objects) < self.min_future_len:
                return None
        elif len(future_objects) != self.pred_len:
            return None

        raw_class = current_obj["agent_class"]
        return {
            "track_id": current_obj["track_id"],
            "agent_class": self._canonical_class(raw_class),
            "target_agent": current_obj["target_agent"],
            "use_as_context": current_obj["use_as_context"],
            "use_as_past": current_obj["use_as_past"],
            "past_traj": [self._center(obj[track_id]) for obj in past_objects],
            "past_heading": [self._heading(obj[track_id]) for obj in past_objects],
            "past_velocity": [self._velocity(obj[track_id]) for obj in past_objects],
            "current_state": {
                "center": self._center(current_obj),
                "heading": self._heading(current_obj),
                "velocity": self._velocity(current_obj),
                "bbox": self._bbox(current_obj),
            },
            "future_traj": [self._center(obj) for obj in future_objects],
            "future_heading": [self._heading(obj) for obj in future_objects],
            "future_velocity": [self._velocity(obj) for obj in future_objects],
            "metadata": {
                "raw_class": raw_class,
            },
        }

    def _canonical_class(self, raw_class):
        if self.class_mapping is None:
            return to_canonical(raw_class, "trajzoo")
        return self.class_mapping[raw_class]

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
