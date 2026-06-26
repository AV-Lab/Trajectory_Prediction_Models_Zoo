#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import ast
import json
import math
import mmap
import os
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


NUSCENES_DEVKIT_INSTALL_COMMAND = "python -m pip install nuscenes-devkit"
DEFAULT_MAP_RADIUS_METERS = 160.0
DEFAULT_SCENE_CACHE_SIZE = 3
NUSCENES_EGO_VEHICLE_SIZE = [4.9, 2.0, 1.7]
CAMERA_CHANNELS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
SENSOR_CHANNELS = ("LIDAR_TOP", *CAMERA_CHANNELS)
MAX_MAP_FEATURES_PER_LAYER = 1200


def _require_nuscenes_devkit():
    try:
        import importlib.util

        spec = importlib.util.find_spec("nuscenes")
    except Exception:
        spec = None

    if spec is None:
        raise ImportError(
            "NuScenesDataset requires the official nuScenes devkit. "
            "Install it in this Python environment with:\n"
            f"  {NUSCENES_DEVKIT_INSTALL_COMMAND}"
        )
    return spec


def _load_quaternion_cls():
    try:
        from pyquaternion import Quaternion
    except ImportError as exc:
        raise ImportError(
            "NuScenesDataset requires pyquaternion from nuscenes-devkit. "
            "Install the official devkit with:\n"
            f"  {NUSCENES_DEVKIT_INSTALL_COMMAND}"
        ) from exc
    return Quaternion


def _read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def iter_json_array(path, chunk_size=1 << 20):
    """
    Stream objects from a pretty-printed top-level JSON array.

    nuScenes trainval keeps sample_data, ego_pose, and sample_annotation in
    very large arrays. Loading them up front makes the GUI feel dead, so the
    dataset scans only the records needed by the selected scene.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    eof = False
    started = False
    path = Path(path)

    with open(path, "r") as f:
        while True:
            if not eof and (not buffer or len(buffer) < chunk_size):
                chunk = f.read(chunk_size)
                if chunk:
                    buffer += chunk
                else:
                    eof = True

            index = 0
            while index < len(buffer) and buffer[index].isspace():
                index += 1

            if not started:
                if index >= len(buffer):
                    if eof:
                        return
                    buffer = ""
                    continue
                if buffer[index] != "[":
                    raise ValueError(f"Expected JSON array in {path}")
                started = True
                buffer = buffer[index + 1 :]
                continue

            index = 0
            while index < len(buffer) and buffer[index].isspace():
                index += 1
            if index < len(buffer) and buffer[index] == ",":
                index += 1
                while index < len(buffer) and buffer[index].isspace():
                    index += 1

            if index < len(buffer) and buffer[index] == "]":
                return

            try:
                item, end = decoder.raw_decode(buffer, index)
            except json.JSONDecodeError:
                if eof:
                    raise
                buffer = buffer[index:]
                continue

            yield item
            buffer = buffer[end:]


def iter_json_objects_matching(path, field, values):
    values = set(values)
    if not values:
        return

    path = Path(path)
    try:
        yield from _iter_json_objects_matching_mmap(path, field, values)
        return
    except (OSError, ValueError):
        pass

    yield from _iter_json_objects_matching_lines(path, field, values)


def _iter_json_objects_matching_mmap(path, field, values):
    seen_offsets = set()
    patterns = [
        re.escape(f'"{field}": "{value}"'.encode("utf-8"))
        for value in values
    ]
    matcher = re.compile(b"|".join(patterns))
    with open(path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for match in matcher.finditer(data):
                pos = match.start()
                start = data.rfind(b"\n{", 0, pos)
                if start < 0:
                    start = data.rfind(b"{", 0, pos)
                else:
                    start += 1
                if start < 0 or start in seen_offsets:
                    continue

                close = data.find(b"\n}", pos)
                if close < 0:
                    continue
                end = data.find(b"\n", close + 1)
                if end < 0:
                    end = len(data)

                raw = bytes(data[start:end]).strip()
                if raw.endswith(b","):
                    raw = raw[:-1]
                seen_offsets.add(start)
                yield json.loads(raw)


def _iter_json_objects_matching_lines(path, field, values):
    in_object = False
    object_lines = []
    matched = False

    with open(path, "r") as f:
        for line in f:
            stripped = line.strip()
            if not in_object:
                if stripped.startswith("{"):
                    in_object = True
                    object_lines = [line]
                    matched = False
                    value = _json_line_string_value(stripped, field)
                    if value in values:
                        matched = True
                continue

            object_lines.append(line)
            value = _json_line_string_value(stripped, field)
            if value in values:
                matched = True

            if stripped in {"}", "},"}:
                if matched:
                    text = "".join(object_lines).strip()
                    if text.endswith(","):
                        text = text[:-1]
                    yield json.loads(text)
                in_object = False
                object_lines = []
                matched = False


def _json_line_string_value(stripped_line, field):
    prefix = f'"{field}"'
    if not stripped_line.startswith(prefix):
        return None
    try:
        value_text = stripped_line.split(":", 1)[1].strip()
        if value_text.endswith(","):
            value_text = value_text[:-1]
        return json.loads(value_text)
    except Exception:
        return None


def _resolve_max_scenarios(max_scenarios):
    if max_scenarios is None:
        max_scenarios = os.environ.get("TRAJZOO_MAX_SCENARIOS")
    if max_scenarios in (None, ""):
        return None
    max_scenarios = int(max_scenarios)
    if max_scenarios <= 0:
        raise ValueError("max_scenarios must be positive.")
    return max_scenarios


def _resolve_sliding_window(sliding_window):
    sliding_window = int(sliding_window)
    if sliding_window <= 0:
        raise ValueError("sliding_window must be positive.")
    return sliding_window


def _split_alias(split):
    split = (split or "train").lower()
    aliases = {
        "valid": "val",
        "validation": "val",
        "training": "train",
        "testing": "test",
        "mini": "mini_train",
    }
    return aliases.get(split, split)


def _split_uses_sensors(viz_mode, no_lidar=False):
    mode = (viz_mode or "trajectory").lower()
    if mode == "image":
        return True
    if mode in {"lidar", "lidar_hd_map"} and not no_lidar:
        return True
    return False


def _safe_xy(values):
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size < 2 or not np.isfinite(arr[:2]).all():
        return None
    return [float(arr[0]), float(arr[1])]


def _yaw_from_quaternion(rotation):
    if rotation is None or len(rotation) < 4:
        return 0.0
    w, x, y, z = [float(value) for value in rotation[:4]]
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _box_size_from_nuscenes(size):
    if size is None or len(size) < 3:
        return None
    # nuScenes stores [width, length, height]; TrajZoo visuals expect
    # [length, width, height].
    width, length, height = [max(float(value), 0.0) for value in size[:3]]
    return [length, width, height]


def _category_is_dynamic_agent(category_name):
    category_name = str(category_name or "")
    return (
        category_name.startswith("vehicle.")
        or category_name.startswith("human.pedestrian.")
        or category_name == "animal"
    )


def _map_bounds(points):
    if not points:
        return None, None
    pts = np.asarray(points, dtype=float)
    pts = pts[np.isfinite(pts[:, :2]).all(axis=1)]
    if pts.size == 0:
        return None, None
    min_xy = np.min(pts[:, :2], axis=0)
    max_xy = np.max(pts[:, :2], axis=0)
    center = ((min_xy + max_xy) * 0.5).tolist()
    radius = float(np.max(np.linalg.norm(pts[:, :2] - center, axis=1)))
    return center, max(radius, 1.0)


def _closed_polygon(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3:
        return None
    points = points[:, :2]
    if not np.isfinite(points).all():
        return None
    if np.linalg.norm(points[0] - points[-1]) > 1e-6:
        points = np.vstack([points, points[0]])
    return points.tolist()


def _clean_polyline(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2:
        return None
    points = points[:, :2]
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] < 2:
        return None
    return points.tolist()


def _geometry_in_patch(points, center, radius):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] == 0:
        return False
    points = points[:, :2]
    if not np.isfinite(points).all():
        return False

    center = np.asarray(center[:2], dtype=float)
    min_xy = np.min(points, axis=0)
    max_xy = np.max(points, axis=0)
    patch_min = center - radius
    patch_max = center + radius
    return bool(np.all(max_xy >= patch_min) and np.all(min_xy <= patch_max))


def _polygon_center(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] == 0:
        return None
    points = points[:, :2]
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] == 0:
        return None
    return np.mean(points, axis=0).tolist()


def _limit_layer(items):
    if len(items) <= MAX_MAP_FEATURES_PER_LAYER:
        return items
    return items[:MAX_MAP_FEATURES_PER_LAYER]


class NuScenesDataset(Dataset):
    """
    Raw nuScenes reader for visualization/exploration.

    This intentionally does not convert nuScenes into a pickle first. It builds
    a lightweight sample index from small metadata tables, then lazily streams
    the large annotation/sensor tables only for the scene being inspected.
    """

    MAP_RADIUS_METERS = DEFAULT_MAP_RADIUS_METERS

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
        load_sensors=None,
        viz_mode="trajectory",
        no_lidar=False,
        version=None,
        map_radius=DEFAULT_MAP_RADIUS_METERS,
        scene_cache_size=DEFAULT_SCENE_CACHE_SIZE,
        sample_obs_len=None,
        allow_partial_future=False,
        min_future_len=1,
    ):
        self.root = Path(root).expanduser()
        self.split = _split_alias(split)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.sample_obs_len = self._resolve_sample_obs_len(sample_obs_len)
        self.min_obs = self.sample_obs_len - 1
        self.allow_partial_future = bool(allow_partial_future)
        self.min_future_len = self._resolve_min_future_len(min_future_len)
        self.max_scenarios = _resolve_max_scenarios(max_scenarios)
        self.sliding_window = _resolve_sliding_window(sliding_window)
        self.load_map = bool(load_map)
        self.load_sensors = _split_uses_sensors(viz_mode, no_lidar) if load_sensors is None else bool(load_sensors)
        self.map_radius = float(map_radius or DEFAULT_MAP_RADIUS_METERS)
        self.scene_cache_size = max(0, int(scene_cache_size or 0))
        self._devkit_spec = _require_nuscenes_devkit()
        self.Quaternion = _load_quaternion_cls()

        self.version = self._resolve_version(version)
        self.table_root = self.root / self.version
        if not self.table_root.is_dir():
            raise FileNotFoundError(f"Missing nuScenes metadata directory: {self.table_root}")

        self.has_future = not self.version.endswith("test")
        self._annotation_cache = OrderedDict()
        self._sensor_cache = OrderedDict()
        self._map_json_cache = OrderedDict()
        self._map_data_cache = OrderedDict()

        self.scene = self._load_table("scene")
        self.sample = self._load_table("sample")
        self.log = self._load_table("log")
        self.map = self._load_table("map")
        self.instance = self._load_table("instance")
        self.category = self._load_table("category")
        self.sensor = self._load_table("sensor")
        self.calibrated_sensor = self._load_table("calibrated_sensor")

        self.sample_by_token = {record["token"]: record for record in self.sample}
        self.scene_by_token = {record["token"]: record for record in self.scene}
        self.log_by_token = {record["token"]: record for record in self.log}
        self.category_by_token = {record["token"]: record for record in self.category}
        self.instance_by_token = {record["token"]: record for record in self.instance}
        self.sensor_by_token = {record["token"]: record for record in self.sensor}
        self.calibrated_sensor_by_token = {
            record["token"]: record
            for record in self.calibrated_sensor
        }

        self.scene_sample_tokens = {}
        self.scene_sample_timestamps = {}
        self.scene_location = {}
        self.samples = self._build_index(scenario_ids)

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

    def _resolve_version(self, version):
        if version:
            version = str(version)
            if (self.root / version).is_dir():
                return version
            raise FileNotFoundError(f"Requested nuScenes version not found: {self.root / version}")

        candidates = []
        if self.split in {"mini_train", "mini_val"}:
            candidates.append("v1.0-mini")
        elif self.split == "test":
            candidates.extend(["v1.0-test", "v1.0-trainval"])
        else:
            candidates.extend(["v1.0-trainval", "v1.0-mini"])

        for candidate in candidates:
            if (self.root / candidate).is_dir():
                return candidate

        available = sorted(path.name for path in self.root.glob("v*.0-*") if path.is_dir())
        if available:
            return available[0]
        raise FileNotFoundError(f"Could not find a nuScenes metadata folder under {self.root}")

    def _load_table(self, name):
        path = self.table_root / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing nuScenes table: {path}")
        return _read_json(path)

    def _build_index(self, scenario_ids=None):
        scenario_ids = {str(value) for value in scenario_ids} if scenario_ids is not None else None
        split_scene_names = self._split_scene_names()
        samples = []
        scene_count = 0

        for scene in self.scene:
            scene_name = str(scene.get("name"))
            scene_token = str(scene.get("token"))
            if split_scene_names is not None and scene_name not in split_scene_names:
                continue
            if scenario_ids is not None and scene_name not in scenario_ids and scene_token not in scenario_ids:
                continue

            sample_tokens = self._sample_tokens_for_scene(scene)
            if not sample_tokens:
                continue

            current_indices = list(self._window_current_indices(len(sample_tokens)))
            if not current_indices:
                continue

            self.scene_sample_tokens[scene_token] = sample_tokens
            self.scene_sample_timestamps[scene_token] = [
                int((self.sample_by_token.get(token) or {}).get("timestamp", idx))
                for idx, token in enumerate(sample_tokens)
            ]
            self.scene_location[scene_token] = self._location_for_scene(scene)

            for window_id, current_idx in enumerate(current_indices):
                samples.append({
                    "scene_token": scene_token,
                    "scene_name": scene_name,
                    "scene_id": scene_name,
                    "scenario_id": scene_name,
                    "current_idx": int(current_idx),
                    "window_id": int(window_id),
                })

            scene_count += 1
            if self.max_scenarios is not None and scene_count >= self.max_scenarios:
                break

        return samples

    def _split_scene_names(self):
        if self.split in {"all", "trainval"}:
            return None
        splits = self._load_devkit_scene_splits()
        if self.split in splits:
            return set(splits[self.split])
        return None

    def _load_devkit_scene_splits(self):
        package_dirs = list(getattr(self._devkit_spec, "submodule_search_locations", []) or [])
        if not package_dirs:
            return {}

        splits_path = Path(package_dirs[0]) / "utils" / "splits.py"
        if not splits_path.is_file():
            return {}

        wanted = {"train_detect", "train_track", "train", "val", "test", "mini_train", "mini_val"}
        env = {"list": list, "sorted": sorted, "set": set}
        out = {}
        tree = ast.parse(splits_path.read_text())
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if not names or names[0] not in wanted:
                continue
            value = eval(compile(ast.Expression(node.value), str(splits_path), "eval"), {"__builtins__": {}}, env)
            env[names[0]] = value
            out[names[0]] = value
        return out

    def _sample_tokens_for_scene(self, scene):
        token = scene.get("first_sample_token")
        last = scene.get("last_sample_token")
        sample_tokens = []
        seen = set()
        while token and token not in seen:
            seen.add(token)
            sample_tokens.append(token)
            if token == last:
                break
            sample = self.sample_by_token.get(token)
            token = sample.get("next") if sample else ""
        return sample_tokens

    def _location_for_scene(self, scene):
        log = self.log_by_token.get(scene.get("log_token")) or {}
        return log.get("location")

    def _window_current_indices(self, num_steps):
        if num_steps < self.sample_obs_len:
            return []
        if self.has_future:
            required_future_len = self.min_future_len if self.allow_partial_future else self.pred_len
            if num_steps < self.sample_obs_len + required_future_len:
                return []
            last_current_idx = num_steps - required_future_len - 1
        else:
            last_current_idx = num_steps - 1
        return range(self.min_obs, last_current_idx + 1, self.sliding_window)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_ref = self.samples[idx]
        scene_token = sample_ref["scene_token"]
        scene = self.scene_by_token[scene_token]
        sample_tokens = self.scene_sample_tokens[scene_token]
        timestamps = self.scene_sample_timestamps[scene_token]
        current_idx = int(sample_ref["current_idx"])
        current_sample_token = sample_tokens[current_idx]
        current_sample = self.sample_by_token[current_sample_token]

        past_indices = list(range(current_idx - self.min_obs, current_idx))
        if self.has_future:
            future_stop = min(len(sample_tokens), current_idx + self.pred_len + 1)
            future_indices = list(range(current_idx + 1, future_stop))
        else:
            future_indices = [current_idx for _ in range(self.pred_len)]

        annotation_cache = self._load_scene_annotation_cache(scene_token)
        sensor_cache = self._load_scene_sensor_cache(scene_token) if self.load_sensors else None
        sensors_data, ego_state = self._build_sensors_data(current_sample_token, sensor_cache)

        objects = []
        for instance_token, track in annotation_cache["tracks"].items():
            obj = self._build_object(
                scene=scene,
                instance_token=instance_token,
                track=track,
                past_indices=past_indices,
                current_idx=current_idx,
                future_indices=future_indices,
                timestamps=timestamps,
            )
            if obj is not None:
                objects.append(obj)

        if ego_state is None:
            ego_state = self._ego_state_from_objects(objects)

        map_data = self._build_map_data(scene, ego_state=ego_state, objects=objects)

        return {
            "sample_id": f"nuscenes_{self.split}_{scene['name']}_{current_idx:03d}",
            "scenario_id": scene["name"],
            "scene_id": scene["name"],
            "frame": current_idx,
            "timestamp": float(current_sample.get("timestamp", 0)) * 1e-6,
            "ego_state": ego_state,
            "sensors_data": sensors_data,
            "map_data": map_data,
            "has_future": self.has_future,
            "metadata": {
                "dataset": "nuscenes",
                "version": self.version,
                "source_scene_id": scene["name"],
                "scene_token": scene_token,
                "sample_token": current_sample_token,
                "location": self.scene_location.get(scene_token),
                "frame_index": current_idx,
                "window_id": int(sample_ref["window_id"]),
                "description": scene.get("description"),
            },
            "objects": objects,
        }

    def _load_scene_annotation_cache(self, scene_token):
        cached = self._annotation_cache.get(scene_token)
        if cached is not None:
            self._annotation_cache.move_to_end(scene_token)
            return cached

        sample_tokens = self.scene_sample_tokens[scene_token]
        sample_token_set = set(sample_tokens)
        sample_index = {token: idx for idx, token in enumerate(sample_tokens)}
        tracks = defaultdict(dict)
        table_path = self.table_root / "sample_annotation.json"

        for ann in iter_json_objects_matching(table_path, "sample_token", sample_token_set):
            token = ann.get("sample_token")
            if token not in sample_token_set:
                continue

            instance_token = ann.get("instance_token")
            category_name = self._category_name(instance_token)
            if not _category_is_dynamic_agent(category_name):
                continue

            ann = dict(ann)
            ann["category_name"] = category_name
            tracks[instance_token][sample_index[token]] = ann

        value = {"tracks": dict(tracks)}
        self._remember_cache(self._annotation_cache, scene_token, value)
        return value

    def _load_scene_sensor_cache(self, scene_token):
        cached = self._sensor_cache.get(scene_token)
        if cached is not None:
            self._sensor_cache.move_to_end(scene_token)
            return cached

        sample_tokens = self.scene_sample_tokens[scene_token]
        sample_token_set = set(sample_tokens)
        records_by_sample = defaultdict(dict)
        ego_pose_tokens = set()
        sample_data_path = self.table_root / "sample_data.json"

        for record in iter_json_objects_matching(sample_data_path, "sample_token", sample_token_set):
            sample_token = record.get("sample_token")
            if sample_token not in sample_token_set or not bool(record.get("is_key_frame")):
                continue
            channel = self._sample_data_channel(record)
            if channel not in SENSOR_CHANNELS:
                continue
            records_by_sample[sample_token][channel] = record
            ego_pose_token = record.get("ego_pose_token")
            if ego_pose_token:
                ego_pose_tokens.add(ego_pose_token)

        ego_poses = {}
        if ego_pose_tokens:
            ego_pose_path = self.table_root / "ego_pose.json"
            for record in iter_json_objects_matching(ego_pose_path, "token", ego_pose_tokens):
                token = record.get("token")
                if token in ego_pose_tokens:
                    ego_poses[token] = record
                    if len(ego_poses) >= len(ego_pose_tokens):
                        break

        value = {
            "sample_data_by_sample": dict(records_by_sample),
            "ego_pose_by_token": ego_poses,
        }
        self._remember_cache(self._sensor_cache, scene_token, value)
        return value

    def _remember_cache(self, cache, key, value):
        if self.scene_cache_size <= 0:
            return
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self.scene_cache_size:
            cache.popitem(last=False)

    def _sample_data_channel(self, record):
        calibrated = self.calibrated_sensor_by_token.get(record.get("calibrated_sensor_token")) or {}
        sensor = self.sensor_by_token.get(calibrated.get("sensor_token")) or {}
        return sensor.get("channel")

    def _category_name(self, instance_token):
        instance = self.instance_by_token.get(instance_token) or {}
        category = self.category_by_token.get(instance.get("category_token")) or {}
        return category.get("name", "unknown")

    def _build_sensors_data(self, sample_token, sensor_cache):
        if not sensor_cache:
            return {}, None

        records = sensor_cache["sample_data_by_sample"].get(sample_token) or {}
        ego_poses = sensor_cache["ego_pose_by_token"]
        lidar_record = records.get("LIDAR_TOP")
        primary_record = lidar_record or next(iter(records.values()), None)
        ego_pose = ego_poses.get(primary_record.get("ego_pose_token")) if primary_record else None
        ego_state = self._ego_state_from_pose(ego_pose)

        images = {}
        for channel in CAMERA_CHANNELS:
            record = records.get(channel)
            if record is not None:
                images[channel] = str(self.root / record["filename"])

        sensors_data = {
            "dataset": "nuscenes",
            "sample_token": sample_token,
            "images": images,
            "ego_state": ego_state,
        }
        if "CAM_FRONT" in images:
            sensors_data["image"] = images["CAM_FRONT"]
        elif images:
            sensors_data["image"] = next(iter(images.values()))

        if lidar_record is not None:
            sensors_data["lidar"] = str(self.root / lidar_record["filename"])
            sensors_data["lidar_pose"] = self._sensor_global_pose(lidar_record, ego_poses)

        return sensors_data, ego_state

    def _ego_state_from_pose(self, ego_pose):
        if not ego_pose:
            return None
        translation = ego_pose.get("translation") or [0.0, 0.0, 0.0]
        yaw = _yaw_from_quaternion(ego_pose.get("rotation"))
        center = [float(translation[0]), float(translation[1])]
        return {
            "position": center,
            "center": center,
            "z": float(translation[2]) if len(translation) > 2 else 0.0,
            "size": list(NUSCENES_EGO_VEHICLE_SIZE),
            "size_source": "nuscenes_visual_default",
            "heading": yaw,
            "yaw": yaw,
            "z_is_bottom": True,
        }

    def _sensor_global_pose(self, sample_data_record, ego_poses):
        ego_pose = ego_poses.get(sample_data_record.get("ego_pose_token"))
        calibrated = self.calibrated_sensor_by_token.get(sample_data_record.get("calibrated_sensor_token"))
        if ego_pose is None or calibrated is None:
            return None

        ego_q = self.Quaternion(ego_pose["rotation"])
        sensor_q = self.Quaternion(calibrated["rotation"])
        ego_t = np.asarray(ego_pose["translation"], dtype=float)
        sensor_t = np.asarray(calibrated["translation"], dtype=float)
        global_t = ego_t + ego_q.rotate(sensor_t)
        global_q = ego_q * sensor_q
        yaw = float(global_q.yaw_pitch_roll[0])
        return {
            "position": [float(global_t[0]), float(global_t[1])],
            "center": [float(global_t[0]), float(global_t[1])],
            "z": float(global_t[2]),
            "rotation_matrix": np.asarray(global_q.rotation_matrix, dtype=float).tolist(),
            "heading": yaw,
            "yaw": yaw,
            "z_is_bottom": False,
        }

    def _build_object(self, scene, instance_token, track, past_indices, current_idx, future_indices, timestamps):
        needed = list(past_indices) + [current_idx]
        if any(idx not in track for idx in needed):
            return None
        future_indices = self._object_future_indices(track, future_indices)
        if future_indices is None:
            return None

        current_ann = track[current_idx]
        category_name = current_ann.get("category_name", self._category_name(instance_token))
        current_state = self._annotation_state(track, current_idx, timestamps)

        return {
            "track_id": f"{scene['name']}#{instance_token}",
            "agent_class": category_name,
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [
                _safe_xy(track[idx].get("translation"))
                for idx in past_indices
            ],
            "past_heading": [
                _yaw_from_quaternion(track[idx].get("rotation"))
                for idx in past_indices
            ],
            "past_velocity": [
                self._track_velocity(track, idx, timestamps)
                for idx in past_indices
            ],
            "current_state": current_state,
            "future_traj": [
                _safe_xy(track[idx].get("translation"))
                for idx in future_indices
            ],
            "future_heading": [
                _yaw_from_quaternion(track[idx].get("rotation"))
                for idx in future_indices
            ],
            "future_velocity": [
                self._track_velocity(track, idx, timestamps)
                for idx in future_indices
            ],
            "metadata": {
                "class": category_name,
                "category": category_name,
                "instance_token": instance_token,
                "annotation_token": current_ann.get("token"),
                "num_lidar_pts": current_ann.get("num_lidar_pts"),
                "num_radar_pts": current_ann.get("num_radar_pts"),
            },
        }

    def _object_future_indices(self, track, candidate_indices):
        if not self.has_future:
            return list(candidate_indices)

        if not self.allow_partial_future:
            future_indices = list(candidate_indices)
            if len(future_indices) != self.pred_len:
                return None
            if any(idx not in track for idx in future_indices):
                return None
            return future_indices

        future_indices = []
        for idx in candidate_indices:
            if idx not in track:
                break
            future_indices.append(idx)
            if len(future_indices) >= self.pred_len:
                break
        if len(future_indices) < self.min_future_len:
            return None
        return future_indices

    def _annotation_state(self, track, idx, timestamps):
        ann = track[idx]
        center = _safe_xy(ann.get("translation"))
        translation = ann.get("translation") or [0.0, 0.0, 0.0]
        heading = _yaw_from_quaternion(ann.get("rotation"))
        size = _box_size_from_nuscenes(ann.get("size"))
        velocity = self._track_velocity(track, idx, timestamps)
        return {
            "center": center,
            "bbox": None,
            "heading": heading,
            "yaw": heading,
            "velocity": velocity,
            "z": float(translation[2]) if len(translation) > 2 else 0.0,
            "z_is_bottom": False,
            "size": size,
            "state": {
                "z": float(translation[2]) if len(translation) > 2 else 0.0,
                "z_is_bottom": False,
                "heading": heading,
                "yaw": heading,
                "velocity": velocity,
                "speed": float(math.hypot(*velocity)),
                "size": size,
            },
        }

    @staticmethod
    def _track_velocity(track, idx, timestamps):
        current = _safe_xy(track[idx].get("translation"))
        if current is None:
            return [0.0, 0.0]

        keys = sorted(track.keys())
        prev_idx = max((key for key in keys if key < idx), default=None)
        next_idx = min((key for key in keys if key > idx), default=None)

        if prev_idx is not None and next_idx is not None:
            a_idx, b_idx = prev_idx, next_idx
        elif prev_idx is not None:
            a_idx, b_idx = prev_idx, idx
        elif next_idx is not None:
            a_idx, b_idx = idx, next_idx
        else:
            return [0.0, 0.0]

        a = _safe_xy(track[a_idx].get("translation"))
        b = _safe_xy(track[b_idx].get("translation"))
        if a is None or b is None:
            return [0.0, 0.0]

        dt = (float(timestamps[b_idx]) - float(timestamps[a_idx])) * 1e-6
        if abs(dt) <= 1e-9:
            return [0.0, 0.0]
        return [(b[0] - a[0]) / dt, (b[1] - a[1]) / dt]

    @staticmethod
    def _ego_state_from_objects(objects):
        centers = [
            (obj.get("current_state") or {}).get("center")
            for obj in objects
            if (obj.get("current_state") or {}).get("center") is not None
        ]
        if not centers:
            return None
        center = np.mean(np.asarray(centers, dtype=float), axis=0).tolist()
        return {
            "position": center,
            "center": center,
            "z": 0.0,
            "heading": 0.0,
            "yaw": 0.0,
            "z_is_bottom": False,
        }

    def _build_map_data(self, scene, ego_state=None, objects=None):
        if not self.load_map:
            return None

        center = self._map_center(ego_state, objects or [])
        map_name = self.scene_location.get(scene["token"]) or self._location_for_scene(scene)
        map_data = {
            "available": False,
            "type": "hd_map",
            "coordinate_frame": "global",
            "map_name": map_name,
            "center": center,
            "radius": self.map_radius,
            "vector": None,
            "source": {
                "dataset": "nuscenes",
                "scene": scene.get("name"),
                "map_name": map_name,
                "vector_map": None,
            },
        }

        if center is None or not map_name:
            return map_data

        map_path = self.root / "maps" / "expansion" / f"{map_name}.json"
        map_data["source"]["vector_map"] = str(map_path)
        if not map_path.is_file():
            return map_data

        cache_key = self._map_cache_key(map_name, center)
        cached = self._map_data_cache.get(cache_key)
        if cached is not None:
            self._map_data_cache.move_to_end(cache_key)
            return cached

        vector = self._build_local_vector_map(map_name, center)
        if self._has_vector_content(vector):
            map_data["available"] = True
            map_data["vector"] = vector

        self._remember_cache(self._map_data_cache, cache_key, map_data)
        return map_data

    def _map_cache_key(self, map_name, center):
        center = np.asarray(center[:2], dtype=float)
        step = max(self.map_radius * 0.5, 25.0)
        tile = np.floor(center / step).astype(np.int64)
        return (map_name, round(float(self.map_radius), 3), int(tile[0]), int(tile[1]))

    @staticmethod
    def _map_center(ego_state, objects):
        if ego_state is not None:
            center = _safe_xy(ego_state.get("position", ego_state.get("center")))
            if center is not None:
                return center

        centers = []
        for obj in objects:
            center = (obj.get("current_state") or {}).get("center")
            center = _safe_xy(center)
            if center is not None:
                centers.append(center)
        if not centers:
            return None
        return np.mean(np.asarray(centers, dtype=float), axis=0).tolist()

    @staticmethod
    def _has_vector_content(vector):
        if not isinstance(vector, dict):
            return False
        return any(vector.get(key) for key in (
            "lanes",
            "road_lines",
            "road_edges",
            "crosswalks",
            "driveable_areas",
            "stop_signs",
        ))

    def _build_local_vector_map(self, map_name, center):
        full_map = self._load_parsed_map(map_name)
        center = np.asarray(center[:2], dtype=float)

        vector = {}
        for key, items in full_map.items():
            selected = []
            for item in items:
                geometry = item.get("polyline") or item.get("polygon") or item.get("centerline")
                if geometry is None and item.get("position") is not None:
                    geometry = [item["position"]]
                if geometry is not None and _geometry_in_patch(geometry, center, self.map_radius):
                    selected.append(item)
                    if len(selected) >= MAX_MAP_FEATURES_PER_LAYER:
                        break
            vector[key] = selected
        return vector

    def _load_parsed_map(self, map_name):
        cached = self._map_json_cache.get(map_name)
        if cached is not None:
            self._map_json_cache.move_to_end(map_name)
            return cached

        path = self.root / "maps" / "expansion" / f"{map_name}.json"
        parsed = self._parse_map_json(_read_json(path))
        self._map_json_cache[map_name] = parsed
        self._map_json_cache.move_to_end(map_name)
        while len(self._map_json_cache) > 4:
            self._map_json_cache.popitem(last=False)
        return parsed

    def _parse_map_json(self, data):
        nodes = {
            record["token"]: [float(record["x"]), float(record["y"])]
            for record in data.get("node", [])
        }
        lines = {}
        for record in data.get("line", []):
            polyline = _clean_polyline([nodes[token] for token in record.get("node_tokens", []) if token in nodes])
            if polyline is not None:
                lines[record["token"]] = polyline

        polygons = {}
        for record in data.get("polygon", []):
            polygon = _closed_polygon([nodes[token] for token in record.get("exterior_node_tokens", []) if token in nodes])
            if polygon is not None:
                polygons[record["token"]] = polygon

        lanes = []
        for layer_name in ("lane", "lane_connector"):
            for record in data.get(layer_name, []):
                polygon = polygons.get(record.get("polygon_token"))
                if polygon is None:
                    continue
                lanes.append({
                    "id": record.get("token"),
                    "polyline": polygon,
                    "lane_type": record.get("lane_type", layer_name),
                    "map_feature_type": layer_name,
                    "lane_width_meters": None,
                })

        road_lines = []
        for layer_name in ("road_divider", "lane_divider"):
            for record in data.get(layer_name, []):
                polyline = lines.get(record.get("line_token"))
                if polyline is None:
                    continue
                road_lines.append({
                    "id": record.get("token"),
                    "polyline": polyline,
                    "map_feature_type": layer_name,
                    "line_type": layer_name,
                })

        road_edges = []
        driveable_areas = []
        for record in data.get("road_segment", []):
            polygon = polygons.get(record.get("polygon_token"))
            if polygon is None:
                continue
            item = {
                "id": record.get("token"),
                "polygon": polygon,
                "map_feature_type": "road_segment",
                "is_intersection": bool(record.get("is_intersection", False)),
            }
            road_edges.append(item)
            driveable_areas.append(item)

        crosswalks = []
        for record in data.get("ped_crossing", []):
            polygon = polygons.get(record.get("polygon_token"))
            if polygon is not None:
                crosswalks.append({
                    "id": record.get("token"),
                    "polygon": polygon,
                    "map_feature_type": "ped_crossing",
                })

        driveways = []
        for record in data.get("walkway", []):
            polygon = polygons.get(record.get("polygon_token"))
            if polygon is not None:
                driveways.append({
                    "id": record.get("token"),
                    "polygon": polygon,
                    "map_feature_type": "walkway",
                })

        stop_signs = []
        for record in data.get("stop_line", []):
            stop_line_type = record.get("stop_line_type")
            if stop_line_type not in {"STOP_SIGN", "YIELD"}:
                continue
            polygon = polygons.get(record.get("polygon_token"))
            center = _polygon_center(polygon)
            if center is not None:
                stop_signs.append({
                    "id": record.get("token"),
                    "position": center,
                    "map_feature_type": "stop_line",
                    "stop_line_type": stop_line_type,
                })

        return {
            "lanes": _limit_layer(lanes),
            "road_lines": _limit_layer(road_lines),
            "road_edges": _limit_layer(road_edges),
            "crosswalks": _limit_layer(crosswalks),
            "speed_bumps": [],
            "driveways": _limit_layer(driveways),
            "driveable_areas": _limit_layer(driveable_areas),
            "stop_signs": _limit_layer(stop_signs),
        }
