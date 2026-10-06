#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import threading

from core.data.taggers import TrajectoryTagger
from core.training.registry import build_component, component_config

from .validate_viz_mode import validate_viz_mode_support
from .scenario_provider import ScenarioProvider


def _build_exploration_dataset_config(
    data_path,
    split,
    obs_len,
    pred_len,
    min_obs_len,
    min_pred_len,
    sliding_window,
    max_scenarios,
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
    if min_obs_len is not None:
        params["min_obs_len"] = min_obs_len
    if min_pred_len is not None:
        params["min_pred_len"] = min_pred_len
    if max_scenarios is not None:
        params["max_scenarios"] = max_scenarios
    return params


class DatasetExplorer(ScenarioProvider):
    """
    Asynchronous dataset-only provider for the shared TrajZoo GUI.

    The GUI can open while the dataset loads in a background thread. Once
    loading finishes, this provider exposes scenario navigation and returns the
    same render payload shape as the prediction explorer, without model output.
    """

    def __init__(
        self,
        dataset_name,
        data_path,
        split,
        obs_len,
        pred_len,
        min_obs_len,
        min_pred_len,
        sliding_window,
        load_map,
        load_lidar,
        viz_mode,
        max_scenarios=None,
        dataset_params=None,
        predictor=None,
    ):
        super().__init__(load_lidar=load_lidar, viz_mode=viz_mode)
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.split = split
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.min_obs_len = min_obs_len
        self.min_pred_len = min_pred_len
        self.sliding_window = sliding_window
        self.max_scenarios = max_scenarios
        self.load_map = load_map
        self.dataset_params = dict(dataset_params or {})
        self.predictor = predictor
        self.tagger = TrajectoryTagger()

        self.is_loading = True
        self.loading_error = None
        self.loading_message = "Loading scenarios..."
        self._load_lock = threading.Lock()
        self._load_started = False
        self._load_thread = None

    def inspect_sample(self, sample_idx, frame_offset=0, num_scene_frames=1):
        sample = self.dataset[sample_idx]
        viz_context = self.visualization_context(sample)
        prediction = (
            self.predictor.predict(sample)
            if self.predictor is not None
            else None
        )
        items = self._build_items(sample, prediction)
        stats = self.common_stats(sample, viz_context, frame_offset, num_scene_frames, items)

        return self.payload(items, viz_context, stats)

    def _build_items(self, sample, prediction=None):
        """Convert canonical objects and optional predictions into GUI items."""
        objects = sample.get("objects", [])
        predictions_by_track = {}

        if prediction is not None:
            trajectories = prediction["trajectories"]
            probabilities = prediction.get("probabilities")
            covariances = prediction.get("covariances")
            track_ids = prediction["track_ids"]

            for track_index, track_id in enumerate(track_ids):
                predictions_by_track[track_id] = {
                    "predictions": trajectories[track_index],
                    "probabilities": (
                        None
                        if probabilities is None
                        else probabilities[track_index]
                    ),
                    "covariances": (
                        None
                        if covariances is None
                        else covariances[track_index]
                    ),
                }

        items = []
        for obj in objects:
            current_state = obj.get("current_state") or {}
            current = current_state.get("center")
            if current is None:
                continue
            metadata = obj["metadata"]
            trajectory = [*obj["past_traj"], current, *obj["future_traj"]]
            motion_pattern = self.tagger.tag_trajectory(trajectory)
            item = {
                "track_id": obj["track_id"],
                "agent_class": obj.get("agent_class", "unknown"),
                "motion_pattern": motion_pattern,
                "target_agent": bool(obj["target_agent"]),
                "use_as_context": bool(obj["use_as_context"]),
                "current": current,
                "current_state": current_state,
                "bbox": current_state.get("bbox") or metadata.get("image_bbox"),
                "past": obj["past_traj"],
                "ground_truth": obj["future_traj"],
            }
            prediction = predictions_by_track.get(obj["track_id"])
            item.update(prediction or {})
            items.append(item)
        return items

    def start_loading(self):
        with self._load_lock:
            if self._load_started:
                return
            self._load_started = True
            self._load_thread = threading.Thread(target=self._load_dataset_worker, daemon=True)
            self._load_thread.start()

    def _load_dataset_worker(self):
        try:
            dataset_params = _build_exploration_dataset_config(
                data_path=self.data_path,
                split=self.split,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
                min_obs_len=self.min_obs_len,
                min_pred_len=self.min_pred_len,
                sliding_window=self.sliding_window,
                max_scenarios=self.max_scenarios,
                load_map=self.load_map,
                dataset_params=self.dataset_params,
            )

            dataset = build_component("dataset", component_config(
                "dataset",
                self.dataset_name,
                dataset_params,
            ))

            scenario_to_indices, scenario_ids = self.index_scenarios(dataset)
            error = None
            with self._load_lock:
                self.dataset = dataset
                self.scenario_to_indices = scenario_to_indices
                self.scenario_ids = scenario_ids

            if not scenario_ids:
                error = (
                    f"No scenarios found for {self.dataset_name} / {self.split}. "
                    "Check the dataset path, split, obs_len/pred_len, and scenario filters."
                )
            else:
                validate_viz_mode_support(self)

            with self._load_lock:
                self.loading_error = error
        except Exception as exc:
            with self._load_lock:
                self.loading_error = str(exc)
                self.scenario_to_indices = {}
                self.scenario_ids = []
        finally:
            with self._load_lock:
                self.is_loading = False
                self.loading_message = ""

    def inspect_scenario(self, scenario_id, frame_offset=0):
        if self.is_loading:
            raise RuntimeError("Dataset is still loading.")
        if self.loading_error:
            raise RuntimeError(self.loading_error)
        return super().inspect_scenario(scenario_id, frame_offset=frame_offset)
