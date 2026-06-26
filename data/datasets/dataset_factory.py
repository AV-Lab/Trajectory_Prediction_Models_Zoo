#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

from .argoverse1_dataset import Argoverse1Dataset
from .argoverse2_dataset import Argoverse2Dataset
from .nuscenes_dataset import NuScenesDataset
from .trajzoo_dataset import TrajZooDataset
from .waymo_dataset import WaymoMotionDataset


def build_dataset(cfg):
    name = cfg["name"].lower()
    root = Path(cfg["root"])
    split = cfg["split"]
    obs_len = cfg["obs_len"]
    pred_len = cfg["pred_len"]
    sample_obs_len = cfg.get("sample_obs_len")
    allow_partial_future = cfg.get("allow_partial_future", False)
    min_future_len = cfg.get("min_future_len", 1)

    if name in {"argoverse1", "argoverse_1", "av1"}:
        return Argoverse1Dataset(
            root=root,
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            sample_obs_len=sample_obs_len,
            allow_partial_future=allow_partial_future,
            min_future_len=min_future_len,
            scenario_ids=cfg.get("scenario_ids"),
            max_scenarios=cfg.get("max_scenarios"),
            sliding_window=cfg.get("sliding_window", 1),
            load_map=cfg.get("load_map"),
        )

    if name in {"argoverse2", "argoverse_2", "av2"}:
        return Argoverse2Dataset(
            root=root,
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            sample_obs_len=sample_obs_len,
            allow_partial_future=allow_partial_future,
            min_future_len=min_future_len,
            scenario_ids=cfg.get("scenario_ids"),
            max_scenarios=cfg.get("max_scenarios"),
            sliding_window=cfg.get("sliding_window", 1),
            load_map=cfg.get("load_map"),
        )

    if name in {"trajzoo_dataset", "trajzoo"}:
        return TrajZooDataset(
            root=root,
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            sample_obs_len=sample_obs_len,
            allow_partial_future=allow_partial_future,
            min_future_len=min_future_len,
            sliding_window=cfg.get("sliding_window", 1),
        )

    if name in {"waymo", "waymo_motion", "waymo_motion_dataset"}:
        return WaymoMotionDataset(
            root=root,
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            sample_obs_len=sample_obs_len,
            allow_partial_future=allow_partial_future,
            min_future_len=min_future_len,
            scenario_ids=cfg.get("scenario_ids"),
            max_scenarios=cfg.get("max_scenarios"),
            sliding_window=cfg.get("sliding_window", 1),
            load_map=cfg.get("load_map"),
        )

    if name in {"nuscenes", "nuScenes", "nusc", "nu_scenes"}:
        return NuScenesDataset(
            root=root,
            split=split,
            obs_len=obs_len,
            pred_len=pred_len,
            sample_obs_len=sample_obs_len,
            allow_partial_future=allow_partial_future,
            min_future_len=min_future_len,
            scenario_ids=cfg.get("scenario_ids"),
            max_scenarios=cfg.get("max_scenarios"),
            sliding_window=cfg.get("sliding_window", 1),
            load_map=cfg.get("load_map"),
            load_sensors=cfg.get("load_sensors"),
            viz_mode=cfg.get("viz_mode", "trajectory"),
            no_lidar=cfg.get("no_lidar", False),
            version=cfg.get("version"),
        )

    raise ValueError(f"Unknown dataset: {name}")
