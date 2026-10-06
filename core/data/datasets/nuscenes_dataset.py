#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np

from .base_dataset import BaseTrajectoryDataset
from core.utils.categories import to_canonical
from core.utils.map_geometry import finite_xy, polygon_exterior_xy
from core.utils.transformation import homogeneous_transform, yaw_from_quaternion


# Camera channels exposed in sensors_data for visualization.
CAMERA_CHANNELS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def _is_dynamic_agent(category_name):
    """
    Return whether a nuScenes category is retained as a dynamic agent.

    Args:
        category_name (str): The nuScenes category (e.g. "vehicle.car").

    Returns:
        bool: True for vehicles, pedestrians, and animals; False otherwise
            (static objects, barriers, cones, etc.).
    """
    name = str(category_name or "")
    return (
        name.startswith("vehicle.")
        or name.startswith("human.pedestrian.")
        or name == "animal"
    )


class NuScenesDataset(BaseTrajectoryDataset):
    """
    Native reader for nuScenes, mapped to the TrajZoo unified sample contract.

    Uses the official nuScenes devkit to load metadata and walk the
    scene -> sample -> annotation structure. A nuScenes "scene" is a ~20 s clip
    of key frames sampled at 2 Hz; each key frame is one TrajZoo scene. Scenes
    have variable length, so window centers are computed per scenario (unlike
    the fixed-length Argoverse readers).

    Reading is lazy: the sample index is built from the (small) scene/sample
    tables up front, and per-scene annotations are gathered on demand in
    `__getitem__` via the devkit.

    Agent flags
    -----------
    nuScenes has no built-in focal/scored marker. On annotated splits, every
    emitted dynamic agent must satisfy both `required_obs_len` and
    `required_pred_len` and uses all three role flags. On the observation-only
    test split, future labels are not required and every history-qualified
    agent is marked as a target for inference.

    Each object's canonical `agent_class` comes from the shared vocabulary; the
    dataset-native category is preserved in metadata as `raw_class`.

    Categories can be filtered downstream (in the loader/preprocessor) to train
    or evaluate a category-specific predictor without dropping other agents from
    the scene context.
    """

    coordinate_frame = "global"
    coordinate_units = "meters"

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
        version,
        map_radius,
        max_map_polylines,
        lane_resolution,
        source_selection=None,
    ):
        """
        Index a nuScenes split for lazy reading.

        Args:
            root (str or Path): nuScenes dataroot (contains the version folder,
                maps/, and sensor data).
            category_mapping (str): XML category-mapping filename stem.
            split (str): Split name (e.g. "train", "val", "mini_train").
            obs_len (int): Full observation length in scenes (see base class).
            pred_len (int): Prediction horizon in scenes (see base class).
            native_fps (float): Frequency of native trajectory states.
            min_obs_len (int): Minimum accepted observation length.
            min_pred_len (int): Minimum accepted future length.
            sliding_window (int): Stride between consecutive sample anchors.
            sample_fraction (float): Deterministic fraction of scenes retained.
            sample_seed (int): Seed used for deterministic scene subsampling.
            max_scenarios (int or None): Optional cap on indexed scenes.
            load_map (bool): If True, attach local vector map data.
            version (str or None): nuScenes version folder (e.g. "v1.0-trainval",
                "v1.0-mini"). Auto-detected from `split` when None.
            map_radius (float): Radius of the local vector-map patch in metres.
            max_map_polylines (int): Maximum retained elements per map layer.
            lane_resolution (float): Lane-centerline discretization interval in
                metres.

        Returns:
            None
        """
        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=native_fps,
            sample_fps=native_fps,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            source_selection=source_selection,
        )

        self.root = Path(root).expanduser()
        self.category_mapping = str(category_mapping)
        self.split = split.lower()
        self.load_map = bool(load_map)
        self.max_scenarios = (
            None if max_scenarios is None else int(max_scenarios)
        )
        self.version = version or self._default_version(self.split)
        self.map_radius = float(map_radius)
        self.max_map_polylines = int(max_map_polylines)
        self.lane_resolution = float(lane_resolution)
        self._validate_parameters()
        self._map_cache = {}
        self._map_errors = {}

        self.nusc = self._load_devkit()
        self.has_future = not self.version.endswith("test")

        # Index: one reference per (scene, window center).
        self.samples = self._build_index()

    def _validate_parameters(self):
        """Validate configured nuScenes parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.split not in {
            "train",
            "val",
            "test",
            "mini_train",
            "mini_val",
        }:
            raise ValueError(
                "split must be train, val, test, mini_train, or mini_val."
            )
        expected_version = self._default_version(self.split)
        if self.version != expected_version:
            raise ValueError(
                f"split={self.split!r} requires version={expected_version!r}, "
                f"but version={self.version!r} was configured."
            )
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive.")
        if self.map_radius <= 0.0:
            raise ValueError("map_radius must be positive.")
        if self.max_map_polylines <= 0:
            raise ValueError("max_map_polylines must be positive.")
        if self.lane_resolution <= 0.0:
            raise ValueError("lane_resolution must be positive.")

    @staticmethod
    def _default_version(split):
        """
        Choose a nuScenes version folder from the split name.

        Args:
            split (str): The split name.

        Returns:
            str: A nuScenes version string.
        """
        if split.startswith("mini"):
            return "v1.0-mini"
        if split == "test":
            return "v1.0-test"
        return "v1.0-trainval"

    def _load_devkit(self):
        """
        Instantiate the nuScenes devkit for the configured version.

        Args:
            None

        Returns:
            NuScenes: A loaded devkit instance.

        Raises:
            ImportError: If the nuScenes devkit is not installed.
        """
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError as exc:
            raise ImportError(
                "NuScenesDataset requires the 'nuscenes-devkit' package."
            ) from exc
        return NuScenes(version=self.version, dataroot=str(self.root), verbose=False)

    # ------------------------------------------------------------------ #
    # Indexing                                                           #
    # ------------------------------------------------------------------ #

    def _split_scene_names(self):
        """
        Return the set of scene names in the configured split.

        Args:
            None

        Returns:
            set[str]: Official scene names belonging to the split.

        Raises:
            ImportError: If the official split definitions cannot be imported.
            ValueError: If the selected split has no official scene names.
        """
        try:
            from nuscenes.utils.splits import create_splits_scenes
        except ImportError as exc:
            raise ImportError(
                "Could not import the official nuScenes split definitions."
            ) from exc
        splits = create_splits_scenes()
        names = set(splits.get(self.split, ()))
        if not names:
            raise ValueError(
                f"The official nuScenes split {self.split!r} contains no scenes."
            )
        return names

    def _sample_tokens_for_scene(self, scene):
        """
        Walk a scene's linked list of sample (key-frame) tokens in order.

        Args:
            scene (dict): A nuScenes scene record.

        Returns:
            list[str]: Ordered sample tokens for the scene.
        """
        tokens = []
        token = scene["first_sample_token"]
        while token:
            tokens.append(token)
            token = self.nusc.get("sample", token)["next"]
        return tokens

    def _build_index(self):
        """
        Build the sample index: one reference per (scene, window center).

        Args:
            None.

        Returns:
            list[dict]: Sample references with "scene_token", "scene_name",
                "sample_tokens", and "current_index".
        """
        split_names = self._split_scene_names()

        scenes = []
        for scene in sorted(self.nusc.scene, key=lambda s: s["name"]):
            name = scene["name"]
            if name not in split_names:
                continue
            scenes.append(scene)

        if not scenes:
            raise ValueError(
                f"No scenes from split={self.split!r} were found in "
                f"version={self.version!r}."
            )

        scenes = self.select_sources(
            scenes, [scene["name"] for scene in scenes],
            group_ids=[scene.get("log_token") or scene["name"] for scene in scenes],
            source_paths=(
                [[
                    *sorted((self.root / self.version).glob("*.json")),
                    *sorted((self.root / "maps" / "expansion").glob("*.json")),
                ]] * len(scenes)
                if self.source_selection is not None else None
            ),
        )
        scenes = self.select_fraction(scenes)
        if self.max_scenarios is not None:
            scenes = scenes[: self.max_scenarios]

        samples = []
        for scene in scenes:
            sample_tokens = self._sample_tokens_for_scene(scene)
            centers = self.current_scene_indices(len(sample_tokens))
            for current_index in centers:
                samples.append({
                    "scene_token": scene["token"],
                    "scenario_id": scene["name"],
                    "scene_name": scene["name"],
                    "sample_tokens": sample_tokens,
                    "current_index": current_index,
                })
        return samples

    # ------------------------------------------------------------------ #
    # Sample construction                                                #
    # ------------------------------------------------------------------ #

    def _build_sample(self, sample_ref):
        """
        Build the output sample for one window of one scene.

        Args:
            sample_ref (dict): A sample reference (see `_build_index`).

        Returns:
            dict: The unified output sample.
        """
        sample_tokens = sample_ref["sample_tokens"]
        current_index = sample_ref["current_index"]

        past_idx = self.past_scene_indices(current_index)
        future_idx = self.future_scene_indices(len(sample_tokens), current_index) if self.has_future else []
        if self.has_future and future_idx is None:
            future_idx = []
        window_idx = past_idx + [current_index] + future_idx

        # Gather annotations per tracked instance across the window, plus the
        # per-scene timestamps used for velocity finite-differencing.
        tracks, timestamps = self._collect_tracks(sample_tokens, window_idx)

        objects = []
        for instance_token, ann_by_index in tracks.items():
            obj = self._build_object(
                instance_token,
                ann_by_index,
                past_idx,
                current_index,
                future_idx,
                timestamps,
            )
            if obj is not None:
                objects.append(obj)

        current_token = sample_tokens[current_index]
        ego_state = self._ego_state(current_token)
        sensors_data = self._sensors_data(current_token)

        return {
            "sample_id": f"nuscenes_{self.split}_{sample_ref['scene_name']}_{current_index:03d}",
            "scenario_id": sample_ref["scene_name"],
            "scene_id": str(current_index),
            "ego_state": ego_state,
            "sensors_data": sensors_data,
            "map_data": (
                self._build_map_data(sample_ref, ego_state, objects)
                if self.load_map
                else None
            ),
            "metadata": {
                "dataset": "nuscenes",
                "version": self.version,
                "scene_token": sample_ref["scene_token"],
                "sample_token": current_token,
                **self._sampling_metadata(),
            },
            "objects": objects,
        }

    def _collect_tracks(self, sample_tokens, window_idx):
        """
        Collect dynamic-agent annotations for the window, keyed by instance.

        Args:
            sample_tokens (list[str]): All sample tokens of the scene.
            window_idx (list[int]): The scene indices in this window.

        Returns:
            tuple:
                tracks (dict[str, dict[int, dict]]): instance_token ->
                    {scene_index: annotation record (with "category_name")}.
                timestamps (dict[int, float]): scene_index -> timestamp seconds.
        """
        tracks = {}
        timestamps = {}
        for index in window_idx:
            sample = self.nusc.get("sample", sample_tokens[index])
            timestamps[index] = float(sample["timestamp"]) * 1e-6
            for ann_token in sample["anns"]:
                ann = self.nusc.get("sample_annotation", ann_token)
                category_name = ann["category_name"]
                if not _is_dynamic_agent(category_name):
                    continue
                tracks.setdefault(ann["instance_token"], {})[index] = ann
        return tracks, timestamps

    def _build_object(
        self,
        instance_token,
        ann_by_index,
        past_idx,
        current_index,
        future_idx,
        timestamps,
    ):
        """
        Build one output object from an instance's annotations across the window.

        Args:
            instance_token (str): The instance (track) token.
            ann_by_index (dict[int, dict]): scene_index -> annotation record.
            past_idx (list[int]): Past-scene indices (current excluded).
            current_index (int): Current-scene index.
            future_idx (list[int]): Candidate future-scene indices.
            timestamps (dict[int, float]): scene_index -> timestamp seconds.

        Returns:
            dict or None: The output object, or None if the instance is missing
                its current annotation or does not satisfy `required_obs_len`.
                Past retains the consecutive suffix immediately before current;
                future is truncated at the first missing index.
        """
        if current_index not in ann_by_index:
            return None

        kept_past = self.consecutive_agent_past_indices(
            past_idx,
            lambda index: index in ann_by_index,
        )
        if kept_past is None:
            return None

        kept_future = self.consecutive_agent_future_indices(
            future_idx,
            lambda index: index in ann_by_index,
        )
        if self.has_future and len(kept_future) < self.required_pred_len:
            return None

        current_ann = ann_by_index[current_index]
        raw_class = current_ann["category_name"]

        return {
            "track_id": instance_token,
            "agent_class": to_canonical(raw_class, self.category_mapping),
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [self._center(ann_by_index[i]) for i in kept_past],
            "past_heading": [
                yaw_from_quaternion(ann_by_index[i]["rotation"])
                for i in kept_past
            ],
            "past_velocity": [
                self._velocity(ann_by_index, i, timestamps)
                for i in kept_past
            ],
            "current_state": {
                "center": self._center(current_ann),
                "heading": yaw_from_quaternion(current_ann["rotation"]),
                "velocity": self._velocity(ann_by_index, current_index, timestamps),
                "bbox": [
                    float(current_ann["translation"][0]),
                    float(current_ann["translation"][1]),
                    float(current_ann["translation"][2]),
                    float(current_ann["size"][1]),   # length (nuScenes size is [w, l, h])
                    float(current_ann["size"][0]),   # width
                    float(current_ann["size"][2]),   # height
                ],
            },
            "future_traj": [self._center(ann_by_index[i]) for i in kept_future],
            "future_heading": [
                yaw_from_quaternion(ann_by_index[i]["rotation"])
                for i in kept_future
            ],
            "future_velocity": [
                self._velocity(ann_by_index, i, timestamps)
                for i in kept_future
            ],
            "metadata": {
                "raw_class": raw_class,
                "instance_token": instance_token,
            },
        }

    @staticmethod
    def _center(ann):
        """
        Return an annotation's global [x, y] center.

        Args:
            ann (dict): A sample_annotation record.

        Returns:
            list[float]: The [x, y] translation.
        """
        translation = ann["translation"]
        return [float(translation[0]), float(translation[1])]

    def _velocity(self, ann_by_index, index, timestamps):
        """
        Estimate velocity at `index` by central difference of positions.

        Args:
            ann_by_index (dict[int, dict]): scene_index -> annotation record.
            index (int): The scene index to estimate velocity at.
            timestamps (dict[int, float]): scene_index -> timestamp seconds.

        Returns:
            list[float]: The [vx, vy] velocity, or [0.0, 0.0] if it cannot be
                estimated (isolated annotation or zero time delta).
        """
        indices = sorted(ann_by_index.keys())
        prev_index = max((i for i in indices if i < index), default=None)
        next_index = min((i for i in indices if i > index), default=None)

        if prev_index is not None and next_index is not None:
            a, b = prev_index, next_index
        elif prev_index is not None:
            a, b = prev_index, index
        elif next_index is not None:
            a, b = index, next_index
        else:
            return [0.0, 0.0]

        pa = self._center(ann_by_index[a])
        pb = self._center(ann_by_index[b])
        dt = timestamps[b] - timestamps[a]
        if abs(dt) <= 1e-9:
            return [0.0, 0.0]
        return [(pb[0] - pa[0]) / dt, (pb[1] - pa[1]) / dt]

    def _ego_state(self, sample_token):
        """
        Build the ego state from the LIDAR_TOP ego pose at the current sample.

        Ego uses the same `state` shape as objects, accessed via
        `ego_state["state"]["center"]`.

        Args:
            sample_token (str): The current sample token.

        Returns:
            dict or None: {"state": {"center", "heading"}}, or None if the ego
                pose cannot be resolved.
        """
        sample = self.nusc.get("sample", sample_token)
        lidar_token = sample["data"].get("LIDAR_TOP")
        if lidar_token is None:
            return None
        sample_data = self.nusc.get("sample_data", lidar_token)
        ego_pose = self.nusc.get("ego_pose", sample_data["ego_pose_token"])
        translation = ego_pose["translation"]
        return {
            "state": {
                "center": [float(translation[0]), float(translation[1])],
                "heading": yaw_from_quaternion(ego_pose["rotation"]),
                "bbox": None,
            }
        }

    def _sensors_data(self, sample_token):
        """
        Collect camera/lidar file paths for the current sample (visualization).

        Args:
            sample_token (str): The current sample token.

        Returns:
            dict: Ordered image paths, optional LiDAR path, and available
                camera/LiDAR calibration matrices.
        """
        sample = self.nusc.get("sample", sample_token)
        images = []
        camera_to_lidar = []
        camera_intrinsics = []
        lidar = None
        lidar_to_world = None
        lidar_to_ego = None
        lidar_token = sample["data"].get("LIDAR_TOP")
        if lidar_token is not None:
            lidar_data = self.nusc.get("sample_data", lidar_token)
            lidar = str(self.root / lidar_data["filename"])
            lidar_to_world = self._sensor_to_world_matrix(lidar_data)
            lidar_to_ego = self._sensor_to_ego_matrix(lidar_data)

        for channel in CAMERA_CHANNELS:
            token = sample["data"].get(channel)
            if token is None:
                continue
            camera_data = self.nusc.get("sample_data", token)
            images.append(str(self.root / camera_data["filename"]))

            camera_to_ego = self._sensor_to_ego_matrix(camera_data)
            if lidar_to_ego is None or camera_to_ego is None:
                camera_to_lidar.append(None)
            else:
                camera_to_lidar.append(
                    (np.linalg.inv(lidar_to_ego) @ camera_to_ego).tolist()
                )

            try:
                calibrated = self.nusc.get(
                    "calibrated_sensor", camera_data["calibrated_sensor_token"]
                )
                intrinsic = np.asarray(
                    calibrated.get("camera_intrinsic"), dtype=float
                ).reshape(3, 3)
            except (KeyError, TypeError, ValueError):
                intrinsic = None
            camera_intrinsics.append(
                intrinsic.tolist()
                if intrinsic is not None and np.isfinite(intrinsic).all()
                else None
            )

        has_calibration = (
            lidar_to_world is not None
            or any(matrix is not None for matrix in camera_to_lidar)
            or any(matrix is not None for matrix in camera_intrinsics)
        )
        calibration = None
        if has_calibration:
            calibration = {
                "lidar_to_world": (
                    lidar_to_world.tolist() if lidar_to_world is not None else None
                ),
                "camera_to_lidar": camera_to_lidar,
                "camera_intrinsics": camera_intrinsics,
            }

        return {
            "images": images,
            "lidar": lidar,
            "calibration": calibration,
        }

    def _sensor_to_ego_matrix(self, sensor_data):
        """
        Resolve a nuScenes sensor-to-ego homogeneous transform.

        Args:
            sensor_data (dict): nuScenes sample_data record.

        Returns:
            np.ndarray or None: Finite 4x4 sensor-to-ego transform.
        """
        try:
            calibrated = self.nusc.get(
                "calibrated_sensor", sensor_data["calibrated_sensor_token"]
            )
        except (KeyError, TypeError):
            return None
        return homogeneous_transform(
            calibrated.get("translation"), calibrated.get("rotation")
        )

    def _sensor_to_world_matrix(self, sensor_data):
        """
        Resolve a nuScenes sensor-to-world homogeneous transform.

        Args:
            sensor_data (dict): nuScenes sample_data record.

        Returns:
            np.ndarray or None: Finite 4x4 sensor-to-world transform.
        """
        try:
            ego_pose = self.nusc.get("ego_pose", sensor_data["ego_pose_token"])
        except (KeyError, TypeError):
            return None
        ego_to_world = homogeneous_transform(
            ego_pose.get("translation"), ego_pose.get("rotation")
        )
        sensor_to_ego = self._sensor_to_ego_matrix(sensor_data)
        if ego_to_world is None or sensor_to_ego is None:
            return None
        return ego_to_world @ sensor_to_ego

    # ------------------------------------------------------------------ #
    # Map data                                                           #
    # ------------------------------------------------------------------ #

    def _build_map_data(self, sample_ref, ego_state, objects):
        """
        Build a local nuScenes map block in the unified map_data format.

        Args:
            sample_ref (dict): A sample reference (see `_build_index`).
            ego_state (dict or None): Current ego state.
            objects (list[dict]): Built objects for the current sample.

        Returns:
            dict: A structured `map_data` payload.
        """
        center = self._map_center(ego_state, objects or [])
        location = self._scene_location(sample_ref.get("scene_token"))
        map_data = {
            "available": False,
            "coordinate_frame": "global",
            "lanes": [],
            "polygons": [],
            "polylines": [],
            "source": {
                "dataset": "nuscenes",
                "map_name": location,
                "map_root": str(self.root / "maps" / "expansion"),
            },
        }

        if center is None or location is None:
            return map_data

        nusc_map = self._load_map(location)
        if nusc_map is None:
            error = self._map_errors.get(location)
            if error:
                map_data["source"]["error"] = error
            return map_data

        vector = self._build_local_vector_map(nusc_map, center)
        if self._has_vector_content(vector):
            map_data["available"] = True
            map_data["lanes"] = vector["lanes"]
            map_data["polygons"] = vector["polygons"]
            map_data["polylines"] = vector["polylines"]
        return map_data

    def _scene_location(self, scene_token):
        """
        Resolve the nuScenes map location for a scene.

        Args:
            scene_token (str): nuScenes scene token.

        Returns:
            str or None: Map name such as "boston-seaport".
        """
        if scene_token is None:
            return None
        try:
            scene = self.nusc.get("scene", scene_token)
            log = self.nusc.get("log", scene["log_token"])
        except (KeyError, TypeError):
            return None
        return log.get("location")

    def _load_map(self, location):
        """
        Load and cache a nuScenes vector map for `location`.

        Args:
            location (str): nuScenes map name.

        Returns:
            NuScenesMap or None: Cached map object, or None if unavailable.
        """
        if location in self._map_cache:
            return self._map_cache[location]

        try:
            from nuscenes.map_expansion.map_api import NuScenesMap

            self._map_cache[location] = NuScenesMap(
                dataroot=str(self.root),
                map_name=location,
            )
        except Exception as exc:
            self._map_cache[location] = None
            self._map_errors[location] = str(exc)
        return self._map_cache[location]

    def _build_local_vector_map(self, nusc_map, center):
        """
        Query and convert local nuScenes map records around `center`.

        Args:
            nusc_map (NuScenesMap): Loaded nuScenes map API object.
            center (Sequence[float]): [x, y] map center.

        Returns:
            dict: Unified lanes, polygons, and polylines.
        """
        center = np.asarray(center[:2], dtype=float)
        if center.shape[0] < 2 or not np.isfinite(center[:2]).all():
            return None

        records = nusc_map.get_records_in_radius(
            float(center[0]),
            float(center[1]),
            self.map_radius,
            [
                "lane",
                "lane_connector",
                "road_divider",
                "lane_divider",
                "ped_crossing",
                "drivable_area",
                "road_segment",
            ],
            mode="intersect",
        )

        lanes = self._build_map_lanes(nusc_map, records)
        road_lines = self._build_map_lines(
            nusc_map,
            records,
            ("road_divider", "lane_divider"),
            "road_line",
        )
        road_edges = self._build_map_polygons(
            nusc_map,
            records,
            "road_segment",
            "road_edge",
            as_polyline=True,
        )
        crosswalks = self._build_map_polygons(
            nusc_map,
            records,
            "ped_crossing",
            "crosswalk",
        )
        driveable_areas = self._build_map_polygons(
            nusc_map,
            records,
            "drivable_area",
            "drivable_area",
        )

        return {
            "lanes": lanes,
            "polygons": crosswalks + driveable_areas,
            "polylines": road_lines + road_edges,
        }

    def _build_map_lanes(self, nusc_map, records):
        """
        Build lane centerline records from nuScenes lane/lane_connector tokens.

        Args:
            nusc_map (NuScenesMap): Loaded map API object.
            records (dict): Layer tokens from `get_records_in_radius`.

        Returns:
            list[dict]: Unified lane records with centerline geometry.
        """
        lane_tokens = list(records.get("lane") or [])
        connector_tokens = list(records.get("lane_connector") or [])
        connector_token_set = set(connector_tokens)
        tokens = lane_tokens + connector_tokens
        lanes = []
        for token, points in nusc_map.discretize_lanes(
            tokens,
            self.lane_resolution,
        ).items():
            polyline = finite_xy(points)
            if len(polyline) < 2:
                continue
            lanes.append({
                "id": str(token),
                "centerline": polyline,
                "predecessors": [],
                "successors": [],
                "left_neighbor": None,
                "right_neighbor": None,
                "is_intersection": token in connector_token_set,
                "has_traffic_control": None,
                "turn_direction": None,
            })
            if len(lanes) >= self.max_map_polylines:
                break

        retained_tokens = {lane["id"] for lane in lanes}
        for lane in lanes:
            token = lane["id"]
            lane["predecessors"] = [
                str(incoming)
                for incoming in nusc_map.get_incoming_lane_ids(token)
                if str(incoming) in retained_tokens
            ]
            lane["successors"] = [
                str(outgoing)
                for outgoing in nusc_map.get_outgoing_lane_ids(token)
                if str(outgoing) in retained_tokens
            ]
        return lanes

    def _build_map_lines(self, nusc_map, records, layer_names, output_type):
        """
        Build line layer records.

        Args:
            nusc_map (NuScenesMap): Loaded map API object.
            records (dict): Layer tokens from `get_records_in_radius`.
            layer_names (Iterable[str]): nuScenes line layer names.
            output_type (str): Unified polyline type.

        Returns:
            list[dict]: Line records with polyline geometry.
        """
        lines = []
        for layer_name in layer_names:
            for token in records.get(layer_name) or []:
                record = nusc_map.get(layer_name, token)
                polyline = self._line_xy(nusc_map, record.get("line_token"))
                if len(polyline) < 2:
                    continue
                lines.append({
                    "id": str(token),
                    "type": output_type,
                    "polyline": polyline,
                })
                if len(lines) >= self.max_map_polylines:
                    return lines
        return lines

    def _build_map_polygons(
        self,
        nusc_map,
        records,
        layer_name,
        output_type,
        as_polyline=False,
    ):
        """
        Build polygon layer records.

        Args:
            nusc_map (NuScenesMap): Loaded map API object.
            records (dict): Layer tokens from `get_records_in_radius`.
            layer_name (str): nuScenes polygon layer name.
            output_type (str): Unified geometry type.
            as_polyline (bool): Store geometry under `polyline` instead of
                `polygon` for layers rendered as lines.

        Returns:
            list[dict]: Polygon records.
        """
        items = []
        for token in records.get(layer_name) or []:
            record = nusc_map.get(layer_name, token)
            for polygon in self._record_polygons(nusc_map, record, layer_name):
                if len(polygon) < 3:
                    continue
                key = "polyline" if as_polyline else "polygon"
                items.append({
                    "id": str(token),
                    "type": output_type,
                    key: polygon,
                })
                if len(items) >= self.max_map_polylines:
                    return items
        return items

    def _record_polygons(self, nusc_map, record, layer_name):
        """
        Extract polygon coordinate lists from a nuScenes map record.

        Args:
            nusc_map (NuScenesMap): Loaded map API object.
            record (dict): Map layer record.
            layer_name (str): nuScenes polygon layer name.

        Returns:
            list[list[list[float]]]: Polygon exterior coordinates.
        """
        if layer_name == "drivable_area":
            polygon_tokens = record.get("polygon_tokens") or []
        else:
            polygon_tokens = [record.get("polygon_token")]

        polygons = []
        for polygon_token in polygon_tokens:
            if polygon_token is None:
                continue
            polygon = polygon_exterior_xy(
                nusc_map.extract_polygon(polygon_token)
            )
            if len(polygon) >= 3:
                polygons.append(polygon)
        return polygons

    def _line_xy(self, nusc_map, line_token):
        """
        Extract line coordinates from a nuScenes line token.

        Args:
            nusc_map (NuScenesMap): Loaded map API object.
            line_token (str): Map line token.

        Returns:
            list[list[float]]: XY coordinates.
        """
        if line_token is None:
            return []
        line = nusc_map.extract_line(line_token)
        return finite_xy(line.coords)

    @staticmethod
    def _has_vector_content(vector):
        """
        Return whether a parsed vector map holds any usable geometry.

        Args:
            vector (dict or None): Local vector map block.

        Returns:
            bool: True if at least one rendered layer has data.
        """
        if not isinstance(vector, dict):
            return False
        return any(vector.get(name) for name in ("lanes", "polygons", "polylines"))

    @staticmethod
    def _map_center(ego_state, objects):
        """
        Choose the map center: ego if available, else mean of current objects.

        Args:
            ego_state (dict or None): Current ego state.
            objects (list[dict]): Built sample objects.

        Returns:
            list[float] or None: [x, y] center.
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
        return sample
