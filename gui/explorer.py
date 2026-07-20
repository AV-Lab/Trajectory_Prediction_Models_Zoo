#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import threading

from training.registry import build_component, component_config

from .validate import validate_viz_mode_data
from .scene_provider import SceneProvider


def _build_dataset_params(
    data_path,
    split,
    obs_len,
    pred_len,
    sliding_window,
    max_scenarios,
    scenario_ids,
    load_map,
    dataset_params,
):
    params = dict(dataset_params or {})
    params.update({
        "root": data_path,
        "split": split,
        "obs_len": obs_len,
        "pred_len": pred_len,
        "sliding_window": sliding_window,
        "load_map": load_map,
    })
    if max_scenarios is not None:
        params["max_scenarios"] = max_scenarios
    if scenario_ids is not None:
        params["scenario_ids"] = scenario_ids
    return params


class DatasetExplorer(SceneProvider):
    """
    Dataset-only provider for the shared TrajZoo GUI.

    It returns the same render payload shape as the prediction explorer, but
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
        dataset_params=None,
    ):
        super().__init__(no_lidar=no_lidar, max_objects=max_objects, viz_mode=viz_mode)

        dataset_params = _build_dataset_params(
            data_path=data_path,
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            sliding_window=sliding_window,
            max_scenarios=max_scenarios,
            scenario_ids=scenario_ids,
            load_map=load_map,
            dataset_params=dataset_params,
        )

        self.dataset = build_component("dataset", component_config(
            "dataset",
            dataset_name,
            dataset_params,
        ))

        self.set_dataset(self.dataset)

    def inspect_sample(self, sample_idx, frame_offset=0, num_scene_frames=1):
        sample = self.dataset[sample_idx]
        viz_context = self.visualization_context(sample)
        items = self._build_items(sample)
        stats = self.common_stats(sample, viz_context, frame_offset, num_scene_frames, items)
        stats.update({
            "num_objects": len(items),
            "mean_ade": None,
            "mean_fde": None,
            "worst": None,
        })

        return self.payload(items, viz_context, stats)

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
            tags = obj.get("tags") or {}

            item = {
                "track_id": obj.get("track_id"),
                "agent_class": obj.get("agent_class", "unknown"),
                "motion_pattern": tags.get("motion_pattern"),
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


class AsyncDatasetExplorer(DatasetExplorer):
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
        dataset_params=None,
    ):
        SceneProvider.__init__(self, no_lidar=no_lidar, max_objects=max_objects, viz_mode=viz_mode)
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.split = split
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.sliding_window = sliding_window
        self.max_scenarios = max_scenarios
        self.scenario_ids = scenario_ids
        self.load_map = load_map
        self.dataset_params = dict(dataset_params or {})

        self.is_loading = True
        self.loading_error = None
        self.loading_message = "Loading scenarios..."
        self._load_lock = threading.Lock()
        self._load_started = False
        self._load_thread = None

    def start_loading(self):
        with self._load_lock:
            if self._load_started:
                return
            self._load_started = True
            self._load_thread = threading.Thread(target=self._load_dataset_worker, daemon=True)
            self._load_thread.start()

    def _load_dataset_worker(self):
        try:
            dataset_params = _build_dataset_params(
                data_path=self.data_path,
                split=self.split,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
                sliding_window=self.sliding_window,
                max_scenarios=self.max_scenarios,
                scenario_ids=self.scenario_ids,
                load_map=self.load_map,
                dataset_params=self.dataset_params,
            )

            dataset = build_component("dataset", component_config(
                "dataset",
                self.dataset_name,
                dataset_params,
            ))

            scene_to_indices, scene_names = self.index_dataset(dataset)
            error = None
            if not scene_names:
                error = (
                    f"No scenarios found for {self.dataset_name} / {self.split}. "
                    "Check the dataset path, split, obs_len/pred_len, and scenario filters."
                )
            else:
                validate_viz_mode_data(
                    dataset=dataset,
                    scene_to_indices=scene_to_indices,
                    scene_names=scene_names,
                    viz_mode=self.viz_mode,
                    no_lidar=self.no_lidar,
                )
            with self._load_lock:
                self.dataset = dataset
                self.scene_to_indices = scene_to_indices
                self.scene_names = scene_names
                self.loading_error = error
        except Exception as exc:
            with self._load_lock:
                self.loading_error = str(exc)
                self.scene_to_indices = {}
                self.scene_names = []
        finally:
            with self._load_lock:
                self.is_loading = False
                self.loading_message = ""

    def inspect_scene(self, scene_name, frame_offset=0):
        if self.is_loading:
            raise RuntimeError("Dataset is still loading.")
        if self.loading_error:
            raise RuntimeError(self.loading_error)
        return super().inspect_scene(scene_name, frame_offset=frame_offset)
