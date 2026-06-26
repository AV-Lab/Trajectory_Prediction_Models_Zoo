#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from gui.runner import run_gui
from .dataset_explorer import LazyDatasetExplorer


def run_exploration_gui(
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
    gui_backend="vispy",
):
    explorer = LazyDatasetExplorer(
        dataset_name=dataset_name,
        data_path=data_path,
        split=split,
        obs_len=obs_len,
        pred_len=pred_len,
        sliding_window=sliding_window,
        max_scenarios=max_scenarios,
        scenario_ids=scenario_ids,
        load_map=load_map,
        no_lidar=no_lidar,
        max_objects=max_objects,
        viz_mode=viz_mode,
    )
    run_gui(explorer, backend=gui_backend)
