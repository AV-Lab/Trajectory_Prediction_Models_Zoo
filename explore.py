#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

from exploration import run_exploration_gui
from visualization.adapters import SUPPORTED_VIZ_MODES


def build_args():
    parser = argparse.ArgumentParser(description="Explore TrajZoo datasets without a trained model.")
    parser.add_argument("--dataset", type=str, default="trajzoo_dataset")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--obs_len", type=int, required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--sliding_window", type=int, default=1)
    parser.add_argument("--max_scenarios", type=int, default=None)
    parser.add_argument("--scenario_ids", nargs="+", default=None)
    parser.add_argument("--no_map", action="store_true")
    parser.add_argument("--no_lidar", action="store_true")
    parser.add_argument("--max_objects", type=int, default=None)
    parser.add_argument("--gui_backend", type=str, default="vispy", choices=["vispy"])
    parser.add_argument(
        "--viz_mode",
        type=str,
        default="trajectory",
        choices=sorted(SUPPORTED_VIZ_MODES),
    )
    return parser.parse_args()


def _should_load_map(viz_mode, no_map):
    if no_map:
        return False
    viz_mode = (viz_mode or "trajectory").lower()
    return "hd_map" in viz_mode


def main():
    args = build_args()
    try:
        run_exploration_gui(
            dataset_name=args.dataset,
            data_path=args.data_path,
            split=args.split,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            sliding_window=args.sliding_window,
            max_scenarios=args.max_scenarios,
            scenario_ids=args.scenario_ids,
            load_map=_should_load_map(args.viz_mode, args.no_map),
            no_lidar=args.no_lidar,
            max_objects=args.max_objects,
            viz_mode=args.viz_mode,
            gui_backend=args.gui_backend,
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
