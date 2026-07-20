#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

from gui.explorer import AsyncDatasetExplorer
from gui.runner import run_gui
from training.config import coerce_component_params, parse_component_param_args
from visualization.adapters import SUPPORTED_VIZ_MODES


def build_args(argv=None):
    parser = argparse.ArgumentParser(description="Explore TrajZoo datasets without a trained model.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--obs_len", type=int, required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--max_scenarios", type=int, default=None)
    parser.add_argument("--scenario_ids", nargs="+", default=None)
    parser.add_argument(
        "--viz_mode",
        type=str,
        default="trajectory",
        choices=sorted(SUPPORTED_VIZ_MODES),
    )
    args, unknown = parser.parse_known_args(argv)
    raw_dataset_params = parse_component_param_args(unknown, ("dataset",))
    args.dataset_params = coerce_component_params(
        "dataset",
        args.dataset,
        raw_dataset_params["dataset"],
    )
    return args


def _load_map_for_mode(viz_mode):
    viz_mode = (viz_mode or "trajectory").lower()
    return "hd_map" in viz_mode


def _no_lidar_for_mode(viz_mode):
    viz_mode = (viz_mode or "trajectory").lower()
    return "lidar" not in viz_mode


def run_exploration_gui(
    dataset_name,
    data_path,
    split,
    obs_len,
    pred_len,
    max_scenarios=None,
    scenario_ids=None,
    viz_mode="trajectory",
    dataset_params=None,
):
    explorer = AsyncDatasetExplorer(
        dataset_name=dataset_name,
        data_path=data_path,
        split=split,
        obs_len=obs_len,
        pred_len=pred_len,
        sliding_window=1,
        max_scenarios=max_scenarios,
        scenario_ids=scenario_ids,
        load_map=_load_map_for_mode(viz_mode),
        no_lidar=_no_lidar_for_mode(viz_mode),
        viz_mode=viz_mode,
        dataset_params=dataset_params,
    )
    run_gui(explorer)


def main():
    args = build_args()
    try:
        run_exploration_gui(
            dataset_name=args.dataset,
            data_path=args.data_path,
            split=args.split,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            max_scenarios=args.max_scenarios,
            scenario_ids=args.scenario_ids,
            viz_mode=args.viz_mode,
            dataset_params=args.dataset_params,
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
