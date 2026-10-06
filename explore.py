#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Launch the GUI for exploring a TrajZoo dataset without a trained model.

The command validates dataset and visualization options, builds an asynchronous
dataset explorer, and opens the shared inspection GUI.
"""

import argparse

from gui.dataset_explorer import DatasetExplorer
from gui.app import run_gui
from core.training.config import (
    coerce_component_params,
    parse_component_param_args,
    resolve_dataset_sample_fps,
)
from core.training.registry import fetch_component
from core.utils.sequence_lengths import (
    resolve_minimum_sequence_length,
    resolve_sequence_length,
)
from visualization.adapters import VIZ_MODES


def build_args(argv=None):
    """Parse and validate dataset-exploration command-line arguments.

    Args:
        argv (list[str] or None): Arguments to parse, or ``None`` for the
            process command line.

    Returns:
        argparse.Namespace: Parsed exploration and dataset-specific options.
    """
    parser = argparse.ArgumentParser(description="Explore TrajZoo datasets without a trained model.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--split", type=str, required=True)
    parser.add_argument("--obs_len", type=str, required=True)
    parser.add_argument("--pred_len", type=str, required=True)
    parser.add_argument("--min_obs_len", type=str, default=None)
    parser.add_argument("--min_pred_len", type=str, default=None)
    parser.add_argument("--sliding_window", type=int, default=1)
    parser.add_argument("--max_scenarios", type=int, default=None)
    parser.add_argument("--viz_mode", type=str, default="trajectory", choices=sorted(VIZ_MODES))

    args, extra_args = parser.parse_known_args(argv)
    # Validate and parse dataset-specific parameters.
    raw_params = parse_component_param_args(extra_args, ("dataset",))
    # Match the raw dataset parameters against the selected dataset's YAML specification.
    args.dataset_params = coerce_component_params(
        "dataset",
        args.dataset,
        raw_params["dataset"],
    )
    sample_fps = resolve_dataset_sample_fps(
        fetch_component("dataset", args.dataset),
        args.dataset_params,
    )
    args.obs_len = resolve_sequence_length(
        args.obs_len, sample_fps, "obs_len"
    )
    args.pred_len = resolve_sequence_length(
        args.pred_len, sample_fps, "pred_len"
    )
    if args.min_obs_len is not None:
        args.min_obs_len = resolve_minimum_sequence_length(
            args.min_obs_len, sample_fps, "min_obs_len"
        )
    if args.min_pred_len is not None:
        args.min_pred_len = resolve_minimum_sequence_length(
            args.min_pred_len, sample_fps, "min_pred_len"
        )
    return args


def _load_map_for_mode(viz_mode):
    """Return whether the visualization mode requires an HD map."""
    return "hd_map" in viz_mode.lower()


def _load_lidar_for_mode(viz_mode):
    """Return whether the visualization mode requires LiDAR data."""
    return "lidar" in viz_mode.lower()


def main():
    """Build the asynchronous dataset explorer and launch its GUI."""
    try:
        args = build_args()
        explorer = DatasetExplorer(
            dataset_name=args.dataset,
            data_path=args.data_path,
            split=args.split,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            min_obs_len=args.min_obs_len,
            min_pred_len=args.min_pred_len,
            sliding_window=args.sliding_window,
            load_map=_load_map_for_mode(args.viz_mode),
            load_lidar=_load_lidar_for_mode(args.viz_mode),
            viz_mode=args.viz_mode,
            max_scenarios=args.max_scenarios,
            dataset_params=args.dataset_params,
        )

        run_gui(explorer)

    except ValueError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
