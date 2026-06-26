#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import threading
import time

from data.datasets.dataset_factory import build_dataset
from gui.debug_timing import GuiDebugTimer
from gui.result_utils import build_scene_index, map_info_from_data
from visualization.adapters import build_visualization_context


class DatasetExplorer:
    """
    Dataset-only provider for the shared TrajZoo GUI.

    It returns the same render payload shape as the prediction inspector, but
    without model outputs. This keeps exploration separate from evaluation.
    """

    def __init__(
        self,
        dataset_name,
        data_path,
        split,
        obs_len,
        pred_len,
        sliding_window=1,
        max_scenarios=None,
        scenario_ids=None,
        load_map=False,
        no_lidar=False,
        max_objects=None,
        viz_mode="trajectory",
    ):
        self.debug = GuiDebugTimer("trajzoo-data")
        init_started = time.perf_counter()
        self.debug.log(
            f"DatasetExplorer init begin dataset={dataset_name} split={split} "
            f"max_scenarios={max_scenarios}"
        )
        self.no_lidar = no_lidar
        self.max_objects = max_objects
        self.viz_mode = viz_mode

        step_started = time.perf_counter()
        self.dataset = build_dataset({
            "name": dataset_name,
            "root": data_path,
            "split": split,
            "obs_len": obs_len,
            "pred_len": pred_len,
            "sliding_window": sliding_window,
            "max_scenarios": max_scenarios,
            "scenario_ids": scenario_ids,
            "load_map": load_map,
            "viz_mode": self.viz_mode,
            "no_lidar": self.no_lidar,
        })
        self.debug.log("build_dataset", step_started)

        step_started = time.perf_counter()
        self.scene_to_indices = build_scene_index(self.dataset.samples)
        self.scene_names = sorted(self.scene_to_indices.keys())
        self.debug.log(f"build_scene_index scenes={len(self.scene_names)}", step_started)
        self.debug.log("DatasetExplorer init complete", init_started)

    def inspect_scene(self, scene_name, frame_offset=0):
        indices = self.scene_to_indices[scene_name]
        frame_offset = max(0, min(int(frame_offset), len(indices) - 1))
        sample_idx = indices[frame_offset]
        return self.inspect_sample(sample_idx, frame_offset=frame_offset, num_scene_frames=len(indices))

    def inspect_sample(self, sample_idx, frame_offset=0, num_scene_frames=1):
        debug = getattr(self, "debug", None)
        total_started = time.perf_counter()
        step_started = time.perf_counter()
        sample = self.dataset[sample_idx]
        if debug is not None:
            debug.log(f"inspect_sample dataset[{sample_idx}]", step_started)

        step_started = time.perf_counter()
        viz_context = build_visualization_context(
            sample,
            mode=self.viz_mode,
            no_lidar=self.no_lidar,
        )
        if debug is not None:
            debug.log(f"inspect_sample build_visualization_context mode={self.viz_mode}", step_started)

        step_started = time.perf_counter()
        items = self._build_items(sample)
        if debug is not None:
            debug.log(f"inspect_sample build_items objects={len(items)}", step_started)

        step_started = time.perf_counter()
        map_info = map_info_from_data(viz_context["map_data"])
        if debug is not None:
            debug.log("inspect_sample map_info_from_data", step_started)

        stats = {
            "sample_id": sample.get("sample_id"),
            "scenario_id": sample.get("scenario_id"),
            "metadata": sample.get("metadata"),
            "frame": sample.get("frame"),
            "frame_offset": frame_offset,
            "num_scene_frames": num_scene_frames,
            "ego_center": viz_context["ego_state"].get("center") if viz_context["ego_state"] else None,
            "agent_center": items[0]["current"] if items else None,
            "num_objects": len(items),
            "mean_ade": None,
            "mean_fde": None,
            "worst": None,
            "viz_mode": viz_context["mode"],
            "image_path": viz_context["image_path"],
            "map_info": map_info,
            "messages": viz_context["messages"],
        }

        if debug is not None:
            debug.log(f"inspect_sample total frame_offset={frame_offset}", total_started)

        return {
            "items": items,
            "point_cloud": viz_context["point_cloud"],
            "map_layers": viz_context["map_layers"],
            "map_polylines": viz_context["map_polylines"],
            "map_data": viz_context["map_data"],
            "image_path": viz_context["image_path"],
            "ego_state": viz_context["ego_state"],
            "stats": stats,
        }

    def _build_items(self, sample):
        objects = self._ordered_objects(sample.get("objects", []))
        if self.max_objects is not None:
            objects = objects[: int(self.max_objects)]

        items = []
        for obj in objects:
            current_state = obj.get("current_state") or {}
            current = current_state.get("center")
            if current is None:
                continue

            item = {
                "track_id": obj.get("track_id"),
                "agent_class": obj.get("agent_class", "unknown"),
                "target_agent": bool(obj.get("target_agent", True)),
                "use_as_context": bool(obj.get("use_as_context", True)),
                "current": current,
                "current_state": current_state,
                "bbox": current_state.get("bbox"),
                "past": self._valid_points(obj.get("past_traj")),
                "ground_truth": self._valid_points(obj.get("future_traj")),
            }
            items.append(item)
        return items

    @staticmethod
    def _ordered_objects(objects):
        return sorted(
            list(objects),
            key=lambda obj: (
                not bool(obj.get("target_agent")),
                not bool(obj.get("use_as_context")),
                str(obj.get("track_id")),
            ),
        )

    @staticmethod
    def _valid_points(points):
        if points is None:
            return []
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            return []
        points = points[np.isfinite(points[:, :2]).all(axis=1)]
        return points[:, :2].tolist()


class LazyDatasetExplorer(DatasetExplorer):
    """
    Async-loading variant for exploration GUI startup.

    The window can open immediately with an empty scene list, then this object
    fills dataset/scene_to_indices/scene_names from a worker thread.
    """

    def __init__(
        self,
        dataset_name,
        data_path,
        split,
        obs_len,
        pred_len,
        sliding_window=1,
        max_scenarios=None,
        scenario_ids=None,
        load_map=False,
        no_lidar=False,
        max_objects=None,
        viz_mode="trajectory",
    ):
        self.debug = GuiDebugTimer("trajzoo-data")
        self.debug.log(
            f"LazyDatasetExplorer created dataset={dataset_name} split={split} "
            f"max_scenarios={max_scenarios}"
        )
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.split = split
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.sliding_window = sliding_window
        self.max_scenarios = max_scenarios
        self.scenario_ids = scenario_ids
        self.load_map = load_map
        self.no_lidar = no_lidar
        self.max_objects = max_objects
        self.viz_mode = viz_mode

        self.dataset = None
        self.scene_to_indices = {}
        self.scene_names = []
        self.is_loading = True
        self.loading_error = None
        self.loading_message = "Loading scenarios..."
        self._load_lock = threading.Lock()
        self._load_started = False
        self._load_thread = None

    def start_loading(self):
        with self._load_lock:
            if self._load_started:
                self.debug.log("start_loading skipped already started")
                return
            self._load_started = True
            self.debug.log("start_loading thread create")
            self._load_thread = threading.Thread(target=self._load_dataset_worker, daemon=True)
            self._load_thread.start()
            self.debug.log("start_loading thread started")

    def _load_dataset_worker(self):
        total_started = time.perf_counter()
        self.debug.log("dataset worker begin")
        try:
            step_started = time.perf_counter()
            dataset = build_dataset({
                "name": self.dataset_name,
                "root": self.data_path,
                "split": self.split,
                "obs_len": self.obs_len,
                "pred_len": self.pred_len,
                "sliding_window": self.sliding_window,
                "max_scenarios": self.max_scenarios,
                "scenario_ids": self.scenario_ids,
                "load_map": self.load_map,
                "viz_mode": self.viz_mode,
                "no_lidar": self.no_lidar,
            })
            self.debug.log("dataset worker build_dataset", step_started)

            step_started = time.perf_counter()
            scene_to_indices = build_scene_index(dataset.samples)
            scene_names = sorted(scene_to_indices.keys())
            self.debug.log(
                f"dataset worker build_scene_index scenes={len(scene_names)} "
                f"samples={len(getattr(dataset, 'samples', []))}",
                step_started,
            )
            error = None
            if not scene_names:
                error = (
                    f"No scenarios found for {self.dataset_name} / {self.split}. "
                    "Check the dataset path, split, obs_len/pred_len, and scenario filters."
                )
            with self._load_lock:
                self.dataset = dataset
                self.scene_to_indices = scene_to_indices
                self.scene_names = scene_names
                self.loading_error = error
            self.debug.log(f"dataset worker published scenes={len(scene_names)}")
        except Exception as exc:
            with self._load_lock:
                self.loading_error = str(exc)
                self.scene_to_indices = {}
                self.scene_names = []
            self.debug.log(f"dataset worker error {exc!r}")
        finally:
            with self._load_lock:
                self.is_loading = False
                self.loading_message = ""
            self.debug.log("dataset worker complete", total_started)

    def inspect_scene(self, scene_name, frame_offset=0):
        if self.is_loading:
            raise RuntimeError("Dataset is still loading.")
        if self.loading_error:
            raise RuntimeError(self.loading_error)
        return super().inspect_scene(scene_name, frame_offset=frame_offset)
