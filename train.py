#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TrajZoo training entrypoint.

Responsibilities are intentionally split as follows:

train.py
    Shows the visible training recipe: build datasets, preprocessors,
    dataloaders, model, loss, optimizer, scheduler, Trainer, then call fit.

training/config.py
    Parses the training command, applies component defaults, validates params
    against registry specs, and returns structured config.

training/registry/
    Stores, fetches, validates, and builds components from specs.

training/trainer.py
    Owns the training loop: train epoch, validation epoch, checkpointing.
"""

import torch
import argparse

from training.config import build_config, parse_component_param_args
from training.registry import (
    build_component,
    build_model,
    build_trainer,
    list_component_names,
)


DEFAULT_COMPONENTS = {
    "model": "lstm_autoregressive",
    "trainer": "auto",
    "dataloader": "track",
    "head": "auto",
    "loss": "mse",
    "optimizer": "adam",
    "preprocessor": "displacement",
    "postprocessor": "trajectory",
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
            "--model.hidden_dim 256 --optimizer.lr 0.0005."
        ),
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=list_component_names("dataset"),
        help="Dataset component name.",
    )
    parser.add_argument("--data_path", required=True, help="Dataset root path.")
    parser.add_argument("--val_split", default=None, help="Validation split. Omit to train without validation.")
    parser.add_argument("--train_fraction", type=float, default=1.0)
    parser.add_argument("--val_fraction", type=float, default=1.0)
    parser.add_argument("--dataset_seed", type=int, default=42)
    parser.add_argument(
        "--obs_len",
        default=10,
        help="Observation length as points (8) or duration (3.2s).",
    )
    parser.add_argument(
        "--pred_len",
        default=20,
        help="Prediction length as points (12) or duration (4.8s).",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument(
        "--model",
        "--model_name",
        dest="model",
        default=DEFAULT_COMPONENTS["model"],
        choices=list_component_names("model"),
        help=f"Model component name (default: {DEFAULT_COMPONENTS['model']}).",
    )
    parser.add_argument(
        "--trainer",
        default=DEFAULT_COMPONENTS["trainer"],
        choices=["auto", *list_component_names("trainer")],
        help="Training strategy component (default: selected by the model).",
    )
    parser.add_argument(
        "--dataloader",
        "--loader",
        "--loader_name",
        dest="dataloader",
        default=DEFAULT_COMPONENTS["dataloader"],
        choices=list_component_names("dataloader"),
        help=f"Dataloader component name (default: {DEFAULT_COMPONENTS['dataloader']}).",
    )
    parser.add_argument(
        "--head",
        default=DEFAULT_COMPONENTS["head"],
        choices=["auto", "none", *list_component_names("head")],
        help=f"Prediction head name (default: {DEFAULT_COMPONENTS['head']}).",
    )
    parser.add_argument(
        "--loss",
        "--loss_name",
        dest="loss",
        default=DEFAULT_COMPONENTS["loss"],
        choices=["auto", "none", *list_component_names("loss")],
        help=f"Loss component name (default: {DEFAULT_COMPONENTS['loss']}).",
    )
    parser.add_argument(
        "--optimizer",
        "--optimizer_name",
        dest="optimizer",
        default=DEFAULT_COMPONENTS["optimizer"],
        choices=["none", *list_component_names("optimizer")],
        help=f"Optimizer component name (default: {DEFAULT_COMPONENTS['optimizer']}).",
    )
    parser.add_argument(
        "--preprocessor",
        default=DEFAULT_COMPONENTS["preprocessor"],
        choices=["none", *list_component_names("preprocessor")],
        help=f"Preprocessor component name (default: {DEFAULT_COMPONENTS['preprocessor']}).",
    )
    parser.add_argument(
        "--postprocessor",
        default=DEFAULT_COMPONENTS["postprocessor"],
        choices=["none", *list_component_names("postprocessor")],
        help=f"Postprocessor component name (default: {DEFAULT_COMPONENTS['postprocessor']}).",
    )
    parser.add_argument(
        "--scheduler",
        default=DEFAULT_COMPONENTS["scheduler"],
        choices=["none", *list_component_names("scheduler")],
        help=f"Scheduler component name (default: {DEFAULT_COMPONENTS['scheduler']}).",
    )
    parser.add_argument(
        "--trajectory_encoder",
        default=DEFAULT_COMPONENTS["trajectory_encoder"],
        choices=[
            "auto",
            "none",
            *list_component_names("trajectory_encoder"),
        ],
        help=(
            "Trajectory-history encoder component name "
            f"(default: {DEFAULT_COMPONENTS['trajectory_encoder']})."
        ),
    )
    parser.add_argument(
        "--map_preprocessor",
        default=DEFAULT_COMPONENTS["map_preprocessor"],
        choices=["none", *list_component_names("map_preprocessor")],
        help=f"Map preprocessor component name (default: {DEFAULT_COMPONENTS['map_preprocessor']}).",
    )
    parser.add_argument(
        "--map_encoder",
        default=DEFAULT_COMPONENTS["map_encoder"],
        choices=["none", *list_component_names("map_encoder")],
        help=f"Map encoder component name (default: {DEFAULT_COMPONENTS['map_encoder']}).",
    )
    parser.add_argument(
        "--interaction_preprocessor",
        default=DEFAULT_COMPONENTS["interaction_preprocessor"],
        choices=[
            "auto",
            "none",
            *list_component_names("interaction_preprocessor"),
        ],
        help=(
            "Interaction preprocessor component name "
            f"(default: {DEFAULT_COMPONENTS['interaction_preprocessor']})."
        ),
    )
    parser.add_argument(
        "--interaction_encoder",
        default=DEFAULT_COMPONENTS["interaction_encoder"],
        choices=[
            "auto",
            "none",
            *list_component_names("interaction_encoder"),
        ],
        help=(
            "Interaction encoder component name "
            f"(default: {DEFAULT_COMPONENTS['interaction_encoder']})."
        ),
    )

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
    raw_component_params = parse_component_param_args(unknown, COMPONENT_TYPES)
    return args, raw_component_params


def main(argv=None):
    """
    Parse CLI args and run a full train/validate loop.

    Builds the train (and optional validation) dataset, preprocessors,
    dataloaders, model, loss, optimizer, and scheduler from the resolved
    config, wires them into a `Trainer`, and calls `fit`.

    Args:
        argv (list[str] or None): Argument strings to parse, or None to use
            `sys.argv[1:]`.

    Returns:
        None
    """
    args, raw_component_params = parse_args(argv)
    cfg = build_config(args, raw_component_params, DEFAULT_COMPONENTS)
    trainer_name = cfg["trainer"]["name"]

    print("[train] building train dataset", flush=True)
    train_dataset = build_component("dataset", cfg["datasets"]["train"])
    print(f"[train] train dataset samples={len(train_dataset)}", flush=True)

    val_dataset = None
    if cfg["datasets"]["val"] is not None:
        print("[train] building validation dataset", flush=True)
        val_dataset = build_component("dataset", cfg["datasets"]["val"])
        print(f"[train] validation dataset samples={len(val_dataset)}", flush=True)

    print(f"[train] building dataloaders loader={cfg['dataloader']['name']}", flush=True)
    train_loader = build_component(
        "dataloader",
        cfg["dataloader"],
        dataset=train_dataset,
        shuffle=trainer_name != "offline",
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = build_component(
            "dataloader",
            cfg["dataloader"],
            dataset=val_dataset,
            shuffle=False,
        )

    print("[train] building model", flush=True)
    model = build_model(cfg)
    print(f"[train] building trainer strategy={trainer_name}", flush=True)
    trainer = build_trainer(
        cfg,
        model=model,
        device=torch.device(cfg["training"]["device"]),
    )

    print("[train] starting training", flush=True)
    trainer.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()
