#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


class Argoverse2Dataset(Dataset):
    """
    Native reader for Argoverse 2 Motion Forecasting.

    Expected extracted raw layout:
        root/
          train/<scenario_id>/scenario_<scenario_id>.parquet
          train/<scenario_id>/log_map_archive_<scenario_id>.json
          val/<scenario_id>/scenario_<scenario_id>.parquet
          val/<scenario_id>/log_map_archive_<scenario_id>.json
          test/<scenario_id>/scenario_<scenario_id>.parquet
          test/<scenario_id>/log_map_archive_<scenario_id>.json

    Returned samples follow the TrajZoo unified scene sample dict.
    """

    SPLIT_INFO = {
        "train": {
            "dir": "train",
            "sequence_len": 110,
            "has_future": True,
        },
        "val": {
            "dir": "val",
            "sequence_len": 110,
            "has_future": True,
        },
        "valid": {
            "dir": "val",
            "sequence_len": 110,
            "has_future": True,
        },
        "validation": {
            "dir": "val",
            "sequence_len": 110,
            "has_future": True,
        },
        "test": {
            "dir": "test",
            "sequence_len": 50,
            "has_future": False,
        },
    }

    TARGET_CATEGORIES = {"FOCAL_TRACK", "SCORED_TRACK"}
    CONTEXT_CATEGORIES = {"FOCAL_TRACK", "SCORED_TRACK", "UNSCORED_TRACK"}
    NON_CONTEXT_OBJECT_TYPES = {"STATIC", "BACKGROUND", "CONSTRUCTION"}
    OBJECT_CATEGORY_BY_ID = {
        "0": "TRACK_FRAGMENT",
        "1": "UNSCORED_TRACK",
        "2": "SCORED_TRACK",
        "3": "FOCAL_TRACK",
    }
    OBJECT_TYPE_BY_ID = {
        "0": "VEHICLE",
        "1": "PEDESTRIAN",
        "2": "MOTORCYCLIST",
        "3": "CYCLIST",
        "4": "BUS",
        "5": "STATIC",
        "6": "BACKGROUND",
        "7": "CONSTRUCTION",
        "8": "RIDERLESS_BICYCLE",
        "9": "UNKNOWN",
    }

    AGENT_CLASS_BY_OBJECT_TYPE = {
        "VEHICLE": "vehicle",
        "PEDESTRIAN": "pedestrian",
        "MOTORCYCLIST": "motorcyclist",
        "CYCLIST": "cyclist",
        "BUS": "bus",
        "STATIC": "static",
        "BACKGROUND": "background",
        "CONSTRUCTION": "construction",
        "RIDERLESS_BICYCLE": "riderless_bicycle",
        "UNKNOWN": "unknown",
        "AV": "ego_vehicle",
    }

    MAP_RADIUS_METERS = 90.0
    MAX_MAP_POLYLINES = 1200
    PARQUET_COLUMN_CANDIDATES = [
        "track_id",
        "timestep",
        "position_x",
        "position_y",
        "x",
        "y",
        "object_type",
        "object_category",
        "heading",
        "velocity_x",
        "velocity_y",
        "city_name",
        "focal_track_id",
    ]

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
        sample_obs_len=None,
        allow_partial_future=False,
        min_future_len=1,
    ):
        self.root = Path(root)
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
        self._map_cache = {}

        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Argoverse 2 split: {split}")

        self.split_info = self.SPLIT_INFO[self.split]
        self.has_future = self.split_info["has_future"]
        self._ensure_parquet_reader_available()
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

    @staticmethod
    def _ensure_parquet_reader_available():
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Argoverse2Dataset requires pyarrow to read scenario parquet files. "
                "Install it in this environment with: pip install pyarrow"
            ) from exc

    def _split_dir(self):
        return self.root / self.split_info["dir"]

    def _window_current_indices(self):
        sequence_len = self.split_info["sequence_len"]
        if sequence_len < self.sample_obs_len:
            return []

        if self.has_future:
            required_future_len = self.min_future_len if self.allow_partial_future else self.pred_len
            if sequence_len < self.sample_obs_len + required_future_len:
                return []
            last_current_idx = sequence_len - required_future_len - 1
        else:
            last_current_idx = sequence_len - 1

        return range(self.min_obs, last_current_idx + 1, self.sliding_window)

    def _scenario_files(self, scenario_dir, scenario_id, validate=False):
        parquet_path = scenario_dir / f"scenario_{scenario_id}.parquet"
        map_path = scenario_dir / f"log_map_archive_{scenario_id}.json"

        if validate and not parquet_path.is_file():
            matches = list(scenario_dir.glob("scenario_*.parquet"))
            parquet_path = matches[0] if matches else parquet_path

        if validate and not map_path.is_file():
            matches = list(scenario_dir.glob("log_map_archive_*.json"))
            map_path = matches[0] if matches else map_path

        return parquet_path, map_path

    def _scenario_windows(self, scenario_dir, scenario_id, validate=False):
        parquet_path, map_path = self._scenario_files(
            scenario_dir=scenario_dir,
            scenario_id=scenario_id,
            validate=validate,
        )
        if validate and not parquet_path.is_file():
            raise FileNotFoundError(f"Missing Argoverse 2 scenario parquet: {parquet_path}")

        return [
            {
                "scenario_dir": scenario_dir,
                "scenario_id": scenario_id,
                "parquet_path": parquet_path,
                "map_path": map_path,
                "current_idx": current_idx,
                "window_id": window_id,
            }
            for window_id, current_idx in enumerate(self._window_current_indices())
        ]

    def _build_index(self, scenario_ids=None):
        split_dir = self._split_dir()
        if not split_dir.is_dir():
            archive = self.root / f"{self.split_info['dir']}.tar"
            hint = f" Extract {archive} first." if archive.is_file() else ""
            raise FileNotFoundError(f"Missing Argoverse 2 split directory: {split_dir}.{hint}")

        samples = []
        scenario_count = 0

        if scenario_ids is not None:
            for scenario_id in sorted(str(item) for item in scenario_ids):
                scenario_dir = split_dir / scenario_id
                if not scenario_dir.is_dir():
                    raise FileNotFoundError(f"Missing Argoverse 2 scenario directory: {scenario_dir}")
                samples.extend(self._scenario_windows(scenario_dir, scenario_id, validate=True))
                scenario_count += 1
                if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                    break
            return samples

        for entry in os.scandir(split_dir):
            if not entry.is_dir(follow_symlinks=False):
                continue
            scenario_dir = Path(entry.path)
            samples.extend(self._scenario_windows(scenario_dir, entry.name))
            scenario_count += 1
            if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                break

        return samples

    def _read_parquet_columns(self, path):
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(path)
        available = set(parquet_file.schema_arrow.names)
        columns = [
            name for name in self.PARQUET_COLUMN_CANDIDATES
            if name in available
        ]
        return parquet_file.read(columns=columns or None).to_pydict()

    @staticmethod
    def _column(columns, *names, default=None):
        for name in names:
            if name in columns:
                return columns[name]
        return default

    def _build_tracks(self, columns):
        track_ids = self._column(columns, "track_id")
        timesteps = self._column(columns, "timestep")
        xs = self._column(columns, "position_x", "x")
        ys = self._column(columns, "position_y", "y")

        if track_ids is None or timesteps is None or xs is None or ys is None:
            raise ValueError(
                "Argoverse 2 parquet must contain track_id, timestep, position_x, and position_y."
            )

        object_types = self._column(columns, "object_type", default=["UNKNOWN"] * len(track_ids))
        object_categories = self._column(columns, "object_category", default=[None] * len(track_ids))
        headings = self._column(columns, "heading", default=[None] * len(track_ids))
        velocity_xs = self._column(columns, "velocity_x", default=[None] * len(track_ids))
        velocity_ys = self._column(columns, "velocity_y", default=[None] * len(track_ids))
        city_names = self._column(columns, "city_name", default=[])
        focal_track_ids = self._column(columns, "focal_track_id", default=[])

        tracks = {}
        timestep_values = set()

        for idx, track_id in enumerate(track_ids):
            timestep = int(timesteps[idx])
            track_id = str(track_id)
            object_type = self._normalize_token(
                object_types[idx],
                default="UNKNOWN",
                mapping=self.OBJECT_TYPE_BY_ID,
            )
            object_category = self._normalize_token(
                object_categories[idx],
                default=None,
                mapping=self.OBJECT_CATEGORY_BY_ID,
            )

            if track_id not in tracks:
                tracks[track_id] = {
                    "object_type": object_type,
                    "object_category": object_category,
                    "positions": {},
                    "states": {},
                }

            center = [float(xs[idx]), float(ys[idx])]
            tracks[track_id]["positions"][timestep] = center
            tracks[track_id]["states"][timestep] = {
                "heading": self._optional_float(headings[idx]),
                "velocity": [
                    self._optional_float(velocity_xs[idx], default=0.0),
                    self._optional_float(velocity_ys[idx], default=0.0),
                ],
                "object_type": object_type,
                "object_category": object_category,
            }
            timestep_values.add(timestep)

        city_name = self._first_non_null(city_names)
        focal_track_id = self._first_non_null(focal_track_ids)
        if focal_track_id is not None:
            focal_track_id = str(focal_track_id)

        return tracks, sorted(timestep_values), city_name, focal_track_id

    @staticmethod
    def _normalize_token(value, default=None, mapping=None):
        if value is None:
            return default
        if isinstance(value, bytes):
            value = value.decode("utf-8")

        text = str(value).strip().upper()
        if text.startswith("B'") and text.endswith("'"):
            text = text[2:-1]
        if "." in text:
            text = text.rsplit(".", 1)[-1]
        if mapping is not None and text in mapping:
            return mapping[text]
        return text if text else default

    @staticmethod
    def _optional_float(value, default=None):
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _first_non_null(values):
        for value in values or []:
            if value is not None:
                return value
        return None

    def _ego_state(self, tracks, current_time):
        for track_id, track in tracks.items():
            if track_id.upper() == "AV" or track["object_type"] == "AV":
                position = track["positions"].get(current_time)
                if position is None:
                    return None

                state = track["states"].get(current_time, {})
                return {
                    "position": position,
                    "heading": state.get("heading"),
                    "velocity": state.get("velocity"),
                }
        return None

    def _is_target_agent(self, track_id, track, focal_track_id):
        category = track.get("object_category")
        if category in self.TARGET_CATEGORIES:
            return True
        if category is not None:
            return False
        return focal_track_id is not None and str(track_id) == str(focal_track_id)

    def _use_as_context(self, track):
        category = track.get("object_category")
        object_type = track.get("object_type")
        if category not in self.CONTEXT_CATEGORIES:
            return False
        return object_type not in self.NON_CONTEXT_OBJECT_TYPES

    def _build_object(self, track_id, track, past_times, current_time, future_times, focal_track_id):
        if str(track_id).upper() == "AV" or track["object_type"] == "AV":
            return None

        positions = track["positions"]
        states = track["states"]
        required_times = past_times + [current_time]
        if any(timestep not in positions for timestep in required_times):
            return None
        if any(timestep not in states for timestep in required_times):
            return None
        future_times = self._object_future_times(positions, states, future_times)
        if future_times is None:
            return None

        object_type = track["object_type"]
        object_category = track["object_category"]
        target_agent = self._is_target_agent(track_id, track, focal_track_id)
        use_as_context = target_agent or self._use_as_context(track)
        current_state = states[current_time]

        return {
            "track_id": track_id,
            "agent_class": self.AGENT_CLASS_BY_OBJECT_TYPE.get(object_type, "unknown"),
            "target_agent": target_agent,
            "use_as_context": use_as_context,
            "use_as_past": target_agent,
            "past_traj": [positions[timestep] for timestep in past_times],
            "past_heading": [states[timestep]["heading"] for timestep in past_times],
            "past_velocity": [states[timestep]["velocity"] for timestep in past_times],
            "current_state": {
                "center": positions[current_time],
                "bbox": None,
                "heading": current_state["heading"],
                "velocity": current_state["velocity"],
            },
            "future_traj": [positions[timestep] for timestep in future_times],
            "future_heading": [states[timestep]["heading"] for timestep in future_times],
            "future_velocity": [states[timestep]["velocity"] for timestep in future_times],
            "metadata": {
                "object_type": object_type,
                "object_category": object_category,
            },
        }

    def _build_map_data(self, sample_ref, city_name, ego_state=None, objects=None):
        center = self._map_center(ego_state, objects or [])
        map_path = Path(sample_ref["map_path"])
        vector_map_path = str(map_path) if self.load_map and map_path.is_file() else None
        map_data = {
            "available": False,
            "type": "hd_map",
            "coordinate_frame": "city",
            "city_name": city_name,
            "center": center,
            "radius": self.MAP_RADIUS_METERS,
            "vector": None,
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
                map_data["vector"] = vector

        return map_data

    @staticmethod
    def _has_vector_content(vector):
        if not isinstance(vector, dict):
            return False
        return any(
            vector.get(name)
            for name in ("lanes", "crosswalks", "driveable_areas")
        )

    @staticmethod
    def _map_center(ego_state, objects):
        if ego_state is not None and ego_state.get("position") is not None:
            return ego_state.get("position")

        centers = []
        for obj in objects:
            if obj.get("target_agent"):
                center = (obj.get("current_state") or {}).get("center")
                if center is not None:
                    centers.append(center)

        if not centers:
            for obj in objects:
                center = (obj.get("current_state") or {}).get("center")
                if center is not None:
                    centers.append(center)

        if not centers:
            return None
        return np.mean(np.asarray(centers, dtype=float), axis=0).tolist()

    def _build_local_vector_map(self, map_path, center):
        if center is None:
            return None

        full_map = self._load_map_json(map_path)
        center = np.asarray(center[:2], dtype=float)

        lanes = []
        for lane in full_map.get("lanes", []):
            if not self._within_radius(lane["polyline"], center):
                continue
            lanes.append(lane)
            if len(lanes) >= self.MAX_MAP_POLYLINES:
                break

        crosswalks = [
            crosswalk
            for crosswalk in full_map.get("crosswalks", [])
            if self._within_radius(crosswalk["polygon"], center)
        ]
        driveable_areas = [
            area
            for area in full_map.get("driveable_areas", [])
            if self._within_radius(area["polygon"], center)
        ]

        return {
            "lanes": lanes,
            "crosswalks": crosswalks,
            "driveable_areas": driveable_areas,
        }

    def _load_map_json(self, map_path):
        key = str(map_path)
        if key not in self._map_cache:
            with open(map_path, "r") as f:
                self._map_cache[key] = self._parse_map_json(json.load(f))
        return self._map_cache[key]

    def _parse_map_json(self, data):
        lanes = []
        for lane_id, lane in (data.get("lane_segments") or {}).items():
            centerline = self._points_to_xy(lane.get("centerline"))
            if centerline.shape[0] < 2:
                continue

            left_boundary = self._points_to_xy(lane.get("left_lane_boundary"))
            right_boundary = self._points_to_xy(lane.get("right_lane_boundary"))

            lanes.append({
                "id": str(lane.get("id", lane_id)),
                "polyline": centerline.tolist(),
                "left_boundary": left_boundary.tolist(),
                "right_boundary": right_boundary.tolist(),
                "lane_width_meters": self._mean_lane_width(left_boundary, right_boundary),
                "lane_type": lane.get("lane_type"),
                "is_intersection": bool(lane.get("is_intersection", False)),
                "left_neighbor_id": lane.get("left_neighbor_id"),
                "right_neighbor_id": lane.get("right_neighbor_id"),
                "predecessors": lane.get("predecessors") or [],
                "successors": lane.get("successors") or [],
            })

        crosswalks = []
        for crossing_id, crossing in (data.get("pedestrian_crossings") or {}).items():
            edge1 = self._points_to_xy(crossing.get("edge1"))
            edge2 = self._points_to_xy(crossing.get("edge2"))
            polygon = self._closed_polygon(np.vstack([edge1, edge2[::-1]])) if edge1.size and edge2.size else None
            if polygon is not None and polygon.shape[0] >= 3:
                crosswalks.append({
                    "id": str(crossing.get("id", crossing_id)),
                    "polygon": polygon.tolist(),
                    "edge1": edge1.tolist(),
                    "edge2": edge2.tolist(),
                })

        driveable_areas = []
        for area_id, area in (data.get("drivable_areas") or {}).items():
            polygon = self._closed_polygon(self._points_to_xy(area.get("area_boundary")))
            if polygon is not None and polygon.shape[0] >= 3:
                driveable_areas.append({
                    "id": str(area.get("id", area_id)),
                    "polygon": polygon.tolist(),
                })

        return {
            "lanes": lanes,
            "crosswalks": crosswalks,
            "driveable_areas": driveable_areas,
        }

    @staticmethod
    def _points_to_xy(points):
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
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] < 3:
            return None
        if np.linalg.norm(points[0] - points[-1]) > 1e-6:
            points = np.vstack([points, points[0]])
        return points

    @staticmethod
    def _mean_lane_width(left_boundary, right_boundary):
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
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            return False
        distances = np.linalg.norm(points[:, :2] - center[None, :2], axis=1)
        return bool(np.min(distances) <= self.MAP_RADIUS_METERS)

    def _build_sample(self, sample_ref, columns):
        tracks, timesteps, city_name, focal_track_id = self._build_tracks(columns)
        if len(timesteps) < self.sample_obs_len:
            return self._empty_sample(sample_ref, city_name, focal_track_id)

        required_future_len = self.min_future_len if self.allow_partial_future else self.pred_len
        if self.has_future and len(timesteps) < self.sample_obs_len + required_future_len:
            return self._empty_sample(sample_ref, city_name, focal_track_id)

        current_idx = sample_ref["current_idx"]
        if current_idx >= len(timesteps):
            return self._empty_sample(sample_ref, city_name, focal_track_id)

        past_times = timesteps[current_idx - self.min_obs:current_idx]
        current_time = timesteps[current_idx]
        future_times = timesteps[current_idx + 1:current_idx + self.pred_len + 1] if self.has_future else []

        objects = []
        for track_id, track in tracks.items():
            obj = self._build_object(
                track_id=track_id,
                track=track,
                past_times=past_times,
                current_time=current_time,
                future_times=future_times,
                focal_track_id=focal_track_id,
            )
            if obj is not None and obj["agent_class"] != "ego_vehicle":
                objects.append(obj)

        ego_state = self._ego_state(tracks, current_time)
        map_data = self._build_map_data(sample_ref, city_name, ego_state=ego_state, objects=objects)

        return {
            "sample_id": (
                f"argoverse2_{self.split_info['dir']}_{sample_ref['scenario_id']}_"
                f"{sample_ref['window_id']}"
            ),
            "scenario_id": sample_ref["scenario_id"],
            "frame": current_time,
            "ego_state": ego_state,
            "sensors_data": {},
            "map_data": map_data,
            "metadata": {
                "dataset": "argoverse2",
                "city_name": city_name,
                "focal_track_id": focal_track_id,
            },
            "objects": objects,
        }

    def _object_future_times(self, positions, states, candidate_times):
        if not self.has_future:
            return list(candidate_times)

        if not self.allow_partial_future:
            future_times = list(candidate_times)
            if len(future_times) != self.pred_len:
                return None
            if any(timestep not in positions for timestep in future_times):
                return None
            if any(timestep not in states for timestep in future_times):
                return None
            return future_times

        future_times = []
        for timestep in candidate_times:
            if timestep not in positions or timestep not in states:
                break
            future_times.append(timestep)
            if len(future_times) >= self.pred_len:
                break
        if len(future_times) < self.min_future_len:
            return None
        return future_times

    def _empty_sample(self, sample_ref, city_name=None, focal_track_id=None):
        map_data = self._build_map_data(sample_ref, city_name, ego_state=None, objects=[])
        return {
            "sample_id": (
                f"argoverse2_{self.split_info['dir']}_{sample_ref['scenario_id']}_"
                f"{sample_ref['window_id']}"
            ),
            "scenario_id": sample_ref["scenario_id"],
            "frame": None,
            "ego_state": None,
            "sensors_data": {},
            "map_data": map_data,
            "metadata": {
                "dataset": "argoverse2",
                "city_name": city_name,
                "focal_track_id": focal_track_id,
            },
            "objects": [],
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_ref = self.samples[idx]
        columns = self._read_parquet_columns(sample_ref["parquet_path"])
        return self._build_sample(sample_ref, columns)
