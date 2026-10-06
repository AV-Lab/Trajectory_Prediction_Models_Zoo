#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect predictions from a trained TrajZoo model in the GUI."""

import argparse

import torch

from gui.app import run_gui
from gui.dataset_explorer import DatasetExplorer
from predictor import Predictor
from core.training.config import coerce_component_params, resolve_dataset_sample_fps
from core.training.registry import fetch_component, list_component_names
from visualization.adapters import VIZ_MODES
from core.utils.sequence_lengths import (
    resolve_minimum_sequence_length,
)


def _config_model_names():
    """Return registry model names that can run without a checkpoint."""
    return tuple(
        name
        for name in list_component_names("model")
        if not fetch_component("model", name).metadata["trainable"]
    )


def build_args(argv=None):
    """Parse prediction-inspection arguments."""
    parser = argparse.ArgumentParser(description="Inspect TrajZoo model predictions in the GUI.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint_path")
    source.add_argument("--model", choices=_config_model_names())
    parser.add_argument("--params", help="Optional tuned-parameter YAML applied to --model.")
    parser.add_argument("--dataset", required=True, choices=list_component_names("dataset"))
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--obs_len", type=str)
    parser.add_argument("--pred_len", type=str)
    parser.add_argument("--min_obs_len", type=str)
    parser.add_argument("--min_pred_len", type=str)
    parser.add_argument("--sliding_window", type=int, default=1)
    parser.add_argument("--num_modes", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--viz_mode", default="trajectory", choices=sorted(VIZ_MODES))
    args = parser.parse_args(argv)

    if args.checkpoint_path is not None:
        print(
            "Observation and prediction lengths will be restored from the "
            "checkpoint."
        )
        if args.min_obs_len is not None or args.min_pred_len is not None:
            print(
                "The provided minimum observation and prediction lengths "
                "will be used when loading the dataset."
            )
        if args.params is not None:
            print("The parameter file is ignored when loading a checkpoint.")
    elif args.obs_len is None or args.pred_len is None:
        parser.error("--obs_len and --pred_len are required with --model.")
    if args.model is not None and args.num_modes is not None:
        parser.error("--num_modes is only valid with --checkpoint_path.")
    if args.num_modes is not None and args.num_modes <= 0:
        parser.error("--num_modes must be positive.")
    if args.sliding_window < 1:
        parser.error("--sliding_window must be at least 1.")
    return args


def _load_map_for_mode(viz_mode):
    """Return whether the visualization mode requires an HD map."""
    return "hd_map" in viz_mode.lower()


def _load_lidar_for_mode(viz_mode):
    """Return whether the visualization mode requires LiDAR data."""
    return "lidar" in viz_mode.lower()


def main(argv=None):
    """Load a checkpoint and open the prediction-inspection GUI."""
    args = build_args(argv)
    dataset_defaults = coerce_component_params("dataset", args.dataset, {})
    sample_fps = resolve_dataset_sample_fps(
        fetch_component("dataset", args.dataset),
        dataset_defaults,
    )

    if args.checkpoint_path is not None:
        predictor = Predictor.from_checkpoint(
            args.checkpoint_path,
            device=args.device,
            num_modes=args.num_modes,
        )
    else:
        predictor = Predictor.from_config(
            model_name=args.model,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            fps=sample_fps,
            params=args.params,
            device=args.device,
        )

    data_config = predictor.config.get("data", {})
    obs_len = data_config.get("obs_len", predictor.config.get("obs_len"))
    pred_len = data_config.get("pred_len", predictor.config.get("pred_len"))
    min_obs_len = None
    min_pred_len = None
    if args.min_obs_len is not None:
        min_obs_len = resolve_minimum_sequence_length(
            args.min_obs_len, sample_fps, "min_obs_len"
        )
    if args.min_pred_len is not None:
        min_pred_len = resolve_minimum_sequence_length(
            args.min_pred_len, sample_fps, "min_pred_len"
        )

    explorer = DatasetExplorer(
        predictor=predictor,
        dataset_name=args.dataset,
        data_path=args.data_path,
        split=args.split,
        obs_len=obs_len,
        pred_len=pred_len,
        min_obs_len=min_obs_len,
        min_pred_len=min_pred_len,
        sliding_window=args.sliding_window,
        load_map=_load_map_for_mode(args.viz_mode),
        load_lidar=_load_lidar_for_mode(args.viz_mode),
        viz_mode=args.viz_mode,
    )
    run_gui(explorer)


if __name__ == "__main__":
    main()
