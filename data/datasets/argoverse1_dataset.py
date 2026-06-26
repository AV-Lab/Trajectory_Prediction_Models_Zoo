#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from torch.utils.data import Dataset


class Argoverse1Dataset(Dataset):
    """
    Native reader for Argoverse 1 Forecasting v1.1.

    Expected extracted raw layout:
        root/
          forecasting_train_v1.1/train/data/*.csv
          forecasting_val_v1.1/val/data/*.csv
          forecasting_test_v1.1/test_obs/data/*.csv
          hd_maps/map_files/

    Returned samples follow the TrajZoo unified scene sample dict.
    """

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

    AGENT_CLASS_BY_OBJECT_TYPE = {
        "AGENT": "vehicle",
        "OTHERS": "unknown",
    }

    MAP_RADIUS_METERS = 90.0
    MAX_MAP_POLYLINES = 900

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
        self.object_types = set(("AGENT", "OTHERS"))
        self.max_scenarios = self._resolve_max_scenarios(max_scenarios)
        self.sliding_window = self._resolve_sliding_window(sliding_window)
        self.load_map = bool(load_map)
        self._vector_map_cache = {}

        if self.split not in self.SPLIT_INFO:
            raise ValueError(f"Unknown Argoverse 1 split: {split}")

        self.split_info = self.SPLIT_INFO[self.split]
        self.has_future = self.split_info["has_future"]
        self.map_files_path = self._find_map_files_path()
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

    def _data_dir(self):
        return self.root / self.split_info["data_dir"]

    def _find_map_files_path(self):
        return self.root / "hd_maps" / "map_files"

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

    def _scenario_windows(self, csv_path, scenario_id):
        return [
            {
                "path": csv_path,
                "scenario_id": scenario_id,
                "current_idx": current_idx,
                "window_id": window_id,
            }
            for window_id, current_idx in enumerate(self._window_current_indices())
        ]

    def _build_index(self, scenario_ids=None):
        scenario_ids = {str(sid) for sid in scenario_ids} if scenario_ids is not None else None
        data_dir = self._data_dir()

        if not data_dir.is_dir():
            raise FileNotFoundError(
                f"Missing Argoverse 1 extracted split directory: {data_dir}"
            )

        samples = []
        scenario_count = 0
        if scenario_ids is not None:
            for scenario_id in sorted(scenario_ids):
                csv_path = data_dir / f"{scenario_id}.csv"
                if not csv_path.is_file():
                    raise FileNotFoundError(f"Missing Argoverse 1 scenario CSV: {csv_path}")
                samples.extend(self._scenario_windows(csv_path, scenario_id))
                scenario_count += 1
                if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                    break
            return samples

        for csv_path in data_dir.glob("*.csv"):
            samples.extend(self._scenario_windows(csv_path, csv_path.stem))
            scenario_count += 1
            if self.max_scenarios is not None and scenario_count >= self.max_scenarios:
                break
        return samples

    def _load_rows(self, sample_ref):
        with open(sample_ref["path"], "r", newline="") as f:
            return list(csv.DictReader(f))

    def _build_tracks(self, rows):
        tracks = {}
        city_names = set()
        timestamps = set()

        for row in rows:
            object_type = row["OBJECT_TYPE"]
            timestamp = float(row["TIMESTAMP"])
            track_id = row["TRACK_ID"]
            center = [float(row["X"]), float(row["Y"])]
            city_name = row["CITY_NAME"]

            city_names.add(city_name)
            timestamps.add(timestamp)

            if track_id not in tracks:
                tracks[track_id] = {
                    "object_type": object_type,
                    "positions": {},
                }
            tracks[track_id]["positions"][timestamp] = center

        return tracks, sorted(timestamps), sorted(city_names)

    def _ego_state(self, tracks, current_time):
        for track in tracks.values():
            if track["object_type"] == "AV":
                position = track["positions"].get(current_time)
                if position is None:
                    return None
                return {"position": position}
        return None

    def _build_map_data(self, city_name, ego_state=None, objects=None):
        center = self._map_center(ego_state, objects or [])
        map_data = {
            "available": False,
            "type": "hd_map",
            "coordinate_frame": "city",
            "city_name": city_name,
            "center": center,
            "radius": self.MAP_RADIUS_METERS,
            "vector": None,
            "source": {
                "dataset": "argoverse1",
            },
        }

        city_map_id = self.CITY_MAP_IDS.get(city_name)
        if self.map_files_path.is_dir() and city_map_id is not None:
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
                    map_data["vector"] = vector
            return map_data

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
            current_state = obj.get("current_state") or {}
            center = current_state.get("center")
            if center is not None:
                centers.append(center)

        if not centers:
            return None
        return np.mean(np.asarray(centers, dtype=float), axis=0).tolist()

    def _build_local_vector_map(self, vector_map_path, center):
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
            if np.min(distances) <= self.MAP_RADIUS_METERS:
                lanes.append({
                    "id": lane["id"],
                    "polyline": polyline[:, :2].tolist(),
                })

                if len(lanes) >= self.MAX_MAP_POLYLINES:
                    break

        return {
            "lanes": lanes,
            "crosswalks": [],
            "driveable_areas": [],
        }

    def _load_vector_map(self, vector_map_path):
        key = str(vector_map_path)
        if key not in self._vector_map_cache:
            self._vector_map_cache[key] = self._parse_vector_map(vector_map_path)
        return self._vector_map_cache[key]

    @staticmethod
    def _parse_vector_map(vector_map_path):
        tree = ET.parse(vector_map_path)
        root = tree.getroot()

        nodes = {}
        for node in root.findall("node"):
            node_id = node.attrib.get("id")
            if node_id is None:
                continue
            nodes[node_id] = (
                float(node.attrib["x"]),
                float(node.attrib["y"]),
            )

        lanes = []
        for way in root.findall("way"):
            points = []
            for nd in way.findall("nd"):
                point = nodes.get(nd.attrib.get("ref"))
                if point is not None:
                    points.append(point)

            if len(points) >= 2:
                lanes.append({
                    "id": way.attrib.get("id"),
                    "polyline": np.asarray(points, dtype=np.float32),
                })

        return lanes

    def _build_object(self, track_id, track, past_times, current_time, future_times):
        if track["object_type"] == "AV":
            return None

        positions = track["positions"]
        required_times = past_times + [current_time]
        if any(timestamp not in positions for timestamp in required_times):
            return None
        future_times = self._object_future_times(positions, future_times)
        if future_times is None:
            return None

        object_type = track["object_type"]
        target_agent = object_type == "AGENT"

        return {
            "track_id": track_id,
            "agent_class": self.AGENT_CLASS_BY_OBJECT_TYPE.get(object_type, "unknown"),
            "target_agent": target_agent,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [positions[timestamp] for timestamp in past_times],
            "past_heading": [None for _ in past_times],
            "past_velocity": [None for _ in past_times],
            "current_state": {
                "center": positions[current_time],
                "bbox": None,
                "heading": None,
                "velocity": None,
            },
            "future_traj": [positions[timestamp] for timestamp in future_times],
            "future_heading": [None for _ in future_times],
            "future_velocity": [None for _ in future_times],
            "metadata": {
                "object_type": object_type,
            },
        }

    def _build_sample(self, sample_ref, rows):
        tracks, timestamps, city_names = self._build_tracks(rows)

        if len(timestamps) < self.sample_obs_len:
            return None

        required_future_len = self.min_future_len if self.allow_partial_future else self.pred_len
        if self.has_future and len(timestamps) < self.sample_obs_len + required_future_len:
            return None

        current_idx = sample_ref["current_idx"]
        if current_idx >= len(timestamps):
            return None

        past_times = timestamps[current_idx - self.min_obs:current_idx]
        current_time = timestamps[current_idx]
        future_times = timestamps[current_idx + 1:current_idx + self.pred_len + 1] if self.has_future else []

        if len(past_times) != self.min_obs:
            return None

        if self.has_future and not self.allow_partial_future and len(future_times) != self.pred_len:
            return None

        objects = []
        for track_id, track in tracks.items():
            if self.object_types is not None and track["object_type"] not in self.object_types:
                continue

            obj = self._build_object(track_id, track, past_times, current_time, future_times)
            if obj is not None:
                objects.append(obj)

        if not objects:
            return None

        city_name = city_names[0] if city_names else None
        scenario_id = sample_ref["scenario_id"]
        ego_state = self._ego_state(tracks, current_time)
        return {
            "sample_id": f"argoverse1_{self.split}_{scenario_id}_{sample_ref['window_id']}",
            "scenario_id": scenario_id,
            "frame": current_time,
            "ego_state": ego_state,
            "sensors_data": None,
            "map_data": self._build_map_data(city_name, ego_state, objects),
            "metadata": {
                "dataset": "argoverse1",
                "city_name": city_name,
            },
            "objects": objects,
        }

    def _object_future_times(self, positions, candidate_times):
        if not self.has_future:
            return list(candidate_times)

        if not self.allow_partial_future:
            future_times = list(candidate_times)
            if len(future_times) != self.pred_len:
                return None
            if any(timestamp not in positions for timestamp in future_times):
                return None
            return future_times

        future_times = []
        for timestamp in candidate_times:
            if timestamp not in positions:
                break
            future_times.append(timestamp)
            if len(future_times) >= self.pred_len:
                break
        if len(future_times) < self.min_future_len:
            return None
        return future_times

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_ref = self.samples[idx]
        rows = self._load_rows(sample_ref)
        sample = self._build_sample(sample_ref, rows)

        if sample is None:
            raise ValueError(f"No valid objects found in scenario {sample_ref['scenario_id']}.")

        return sample
