#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .prediction_inspector import ScenarioInspector
from .runner import run_gui
from .dataset_checks import ensure_scenarios_available


def run_inspection_gui(
    checkpoint_path,
    dataset_name,
    data_path,
    split,
    device="cpu",
    obs_len=None,
    pred_len=None,
    no_lidar=False,
    max_objects=None,
    viz_mode="trajectory",
    gui_backend="vispy",
):
    inspector = ScenarioInspector(
        checkpoint_path=checkpoint_path,
        dataset_name=dataset_name,
        data_path=data_path,
        split=split,
        device=device,
        obs_len=obs_len,
        pred_len=pred_len,
        no_lidar=no_lidar,
        max_objects=max_objects,
        viz_mode=viz_mode,
    )
    ensure_scenarios_available(
        inspector,
        dataset_name=dataset_name,
        split=split,
        obs_len=inspector.components["obs_len"],
        pred_len=inspector.components["pred_len"],
    )
    run_gui(inspector, backend=gui_backend)
