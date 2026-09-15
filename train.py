#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TrajZoo training entrypoint.

Responsibilities are intentionally split as follows:

train.py
    Parses the command, resolves its configuration, builds a training
    pipeline, and starts fitting.

training/config.py
    Parses the training command, applies component defaults, validates params
    against registry specs, and returns structured config.

training/registry/
    Stores, fetches, validates, and builds components from specs.

training/pipeline.py
    Builds and holds the datasets, dataloaders, model, and trainer for one
    resolved training run.

training/trainers/
    Owns optimization, validation loss, scheduling, and checkpointing.
"""

import argparse
import random

import numpy as np
import torch

from training.config import build_config, parse_component_param_args
from training.pipeline import TrainingPipeline
from training.registry import list_component_names


DEFAULT_COMPONENTS = {
    "model": "lstm",
    "trainer": "auto",
    "dataloader": "track",
    "head": "auto",
    "loss": "mse",
    "optimizer": "adam",
    "preprocessor": "displacement",
    "postprocessor": "position",
    "scheduler": "none",
    "trajectory_encoder": "auto",
    "map_preprocessor": "none",
    "map_encoder": "none",
    "interaction_preprocessor": "auto",
    "interaction_encoder": "auto",
}

COMPONENT_TYPES = ("dataset", *DEFAULT_COMPONENTS)


def build_parser():
    """
    Build the top-level CLI argument parser.

    Only flags argparse itself understands are declared here (dataset/data
    split selection, sequence lengths, training loop settings, and which
    named component to use for each pluggable type). Per-component param
    overrides (`--component.param value`) are parsed separately by
    `parse_component_param_args`, since their valid names depend on which
    component was selected.

    Returns:
        argparse.ArgumentParser: The configured parser.
    """
    parser = argparse.ArgumentParser(
        description="Train a TrajZoo predictor.",
        epilog=(
            "Component params use --component.param value, for example "
            "--model.hidden_dim 256 --optimizer.lr 0.0005. "
            "Trajectory caching during fit defaults to enabled; disable it "
            "with --trajectory_preprocessor.cache_features false "
            "(alias of --preprocessor.cache_features)."
        ),
    )

    parser.add_argument("--dataset", required=True, choices=list_component_names("dataset"), help="Dataset component name.")
    parser.add_argument("--data_path", required=True, help="Dataset root path.")
    parser.add_argument("--val_split", default=None, help="Validation split. Omit to train without validation.")
    parser.add_argument("--train_fraction", type=float, default=1.0)
    parser.add_argument("--val_fraction", type=float, default=1.0)
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument("--sampling_path", help="Fitted clustering JSON for track undersampling; hierarchical artifacts use mean curvature caps and balanced speed allocation.")
    parser.add_argument("--max_tracks_per_cluster", type=int, help="Positive per-cluster epoch cap, required only for flat version-1 artifacts; forbidden with hierarchical artifacts.")
    parser.add_argument("--sampling_seed", type=int, default=42, help="Seed for without-replacement training subset selection (default: 42).")
    parser.add_argument("--sampling_refresh", choices=["epoch", "fixed"], default="epoch", help="Redraw the training subset each epoch, or keep the first epoch's subset fixed (default: epoch).")
    parser.add_argument("--obs_len", type=str, default=None, help="Observation length as points (8) or duration (3.2s).")
    parser.add_argument("--pred_len", type=str, default=None, help="Prediction length as points (12) or duration (4.8s).")
    parser.add_argument("--min_obs_len", type=str, default=None)
    parser.add_argument("--min_pred_len", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None, help="Optional training seed for Python, NumPy, and PyTorch (0 <= seed < 2**32); does not force deterministic kernels.")
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--light_map_diagnostics_every", type=int, default=0, help="Log LightMap fusion diagnostics for the first 3 updates and every N updates after that; 0 disables logging.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", dest="model", default=DEFAULT_COMPONENTS["model"], choices=list_component_names("model"), help=f"Model component name (default: {DEFAULT_COMPONENTS['model']}).")
    parser.add_argument("--trainer", default=DEFAULT_COMPONENTS["trainer"], choices=["auto", *list_component_names("trainer")], help="Training strategy component (default: selected by the model).")
    parser.add_argument("--dataloader", dest="dataloader", default=DEFAULT_COMPONENTS["dataloader"], choices=list_component_names("dataloader"), help=f"Dataloader component name (default: {DEFAULT_COMPONENTS['dataloader']}).")
    parser.add_argument("--head", default=DEFAULT_COMPONENTS["head"], choices=["auto", "none", *list_component_names("head")], help=f"Prediction head name (default: {DEFAULT_COMPONENTS['head']}).")
    parser.add_argument("--loss", dest="loss", default=DEFAULT_COMPONENTS["loss"], choices=["auto", "none", *list_component_names("loss")], help=f"Loss component name (default: {DEFAULT_COMPONENTS['loss']}).")
    parser.add_argument("--optimizer", dest="optimizer", default=DEFAULT_COMPONENTS["optimizer"], choices=["none", *list_component_names("optimizer")], help=f"Optimizer component name (default: {DEFAULT_COMPONENTS['optimizer']}).")
    parser.add_argument("--preprocessor", default=DEFAULT_COMPONENTS["preprocessor"], choices=["none", *list_component_names("preprocessor")], help=f"Preprocessor component name (default: {DEFAULT_COMPONENTS['preprocessor']}).")
    parser.add_argument("--postprocessor", default=DEFAULT_COMPONENTS["postprocessor"], choices=["none", *list_component_names("postprocessor")], help=f"Postprocessor component name (default: {DEFAULT_COMPONENTS['postprocessor']}).")
    parser.add_argument("--scheduler", default=DEFAULT_COMPONENTS["scheduler"], choices=["none", *list_component_names("scheduler")], help=f"Scheduler component name (default: {DEFAULT_COMPONENTS['scheduler']}).")
    parser.add_argument("--trajectory_encoder", default=DEFAULT_COMPONENTS["trajectory_encoder"], choices=["auto", "none", *list_component_names("trajectory_encoder")], help=f"Trajectory-history encoder component name (default: {DEFAULT_COMPONENTS['trajectory_encoder']}).")
    parser.add_argument("--map_preprocessor", default=DEFAULT_COMPONENTS["map_preprocessor"], choices=["none", *list_component_names("map_preprocessor")], help=f"Map preprocessor component name (default: {DEFAULT_COMPONENTS['map_preprocessor']}).")
    parser.add_argument("--map_encoder", default=DEFAULT_COMPONENTS["map_encoder"], choices=["none", *list_component_names("map_encoder")], help=f"Map encoder component name (default: {DEFAULT_COMPONENTS['map_encoder']}).")
    parser.add_argument("--interaction_preprocessor", default=DEFAULT_COMPONENTS["interaction_preprocessor"], choices=["auto", "none", *list_component_names("interaction_preprocessor")], help=f"Interaction preprocessor component name (default: {DEFAULT_COMPONENTS['interaction_preprocessor']}).")
    parser.add_argument("--interaction_encoder", default=DEFAULT_COMPONENTS["interaction_encoder"], choices=["auto", "none", *list_component_names("interaction_encoder")], help=f"Interaction encoder component name (default: {DEFAULT_COMPONENTS['interaction_encoder']}).")

    return parser


def parse_args(argv=None):
    """
    Parse CLI args, splitting known top-level flags from per-component
    param overrides.

    Args:
        argv (list[str] or None): Argument strings to parse, or None to use
            `sys.argv[1:]`.

    Returns:
        tuple[argparse.Namespace, dict]: Parsed top-level args, and the raw
            per-component param overrides (see `parse_component_param_args`).
    """
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must satisfy 0 <= seed < 2**32.")
    if args.light_map_diagnostics_every < 0:
        parser.error("--light_map_diagnostics_every must be nonnegative.")
    raw_component_params = parse_component_param_args(unknown, COMPONENT_TYPES)
    return args, raw_component_params


def main(argv=None):
    """
    Parse CLI args and run a full train/validate loop.

    Resolves the command into a complete configuration, constructs a
    ``TrainingPipeline``, and calls ``fit()``.

    Args:
        argv (list[str] or None): Argument strings to parse, or None to use
            `sys.argv[1:]`.

    Returns:
        None
    """
    args, raw_component_params = parse_args(argv)
    cfg = build_config(args, raw_component_params, DEFAULT_COMPONENTS)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        # Seeds CPU and CUDA RNGs without enabling deterministic algorithms.
        torch.manual_seed(args.seed)
    pipeline = TrainingPipeline.from_config(cfg)
    if args.light_map_diagnostics_every:
        from training.light_map_diagnostics import LightMapDiagnostics

        with LightMapDiagnostics(
            pipeline.model, getattr(pipeline.trainer, "optimizer", None),
            args.save_dir, every=args.light_map_diagnostics_every,
        ):
            pipeline.fit()
    else:
        pipeline.fit()


if __name__ == "__main__":
    main()
