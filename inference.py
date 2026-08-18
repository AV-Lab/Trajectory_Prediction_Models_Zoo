#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

import torch

from evaluation import (
    build_checkpoint_evaluation,
    build_config_evaluation,
    evaluate_metrics,
)
from predictor import Predictor
from training.config import parse_component_param_args
from training.registry import list_component_names


def add_common_inference_args(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=str)
    source.add_argument(
        "--model",
        choices=list_component_names("model"),
        help="Analytical model constructed directly from registry configuration.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=list_component_names("dataset"),
        help="Required for config-built models; optional checkpoint consistency check.",
    )
    parser.add_argument(
        "--dataloader",
        default=None,
        choices=list_component_names("dataloader"),
        help="Dataloader used by a config-built model (default: track).",
    )
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument(
        "--obs_len",
        help="Observation length as points (8) or duration (3.2s).",
    )
    parser.add_argument(
        "--pred_len",
        help="Prediction length as points (12) or duration (4.8s).",
    )
    parser.add_argument(
        "--num_modes",
        type=int,
        default=None,
        help="Override the number of trajectory modes returned for evaluation.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")


def build_args(argv=None):
    parser = argparse.ArgumentParser(description="TrajZoo inference and evaluation")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    metrics = subparsers.add_parser("metrics", help="Stream evaluation metrics without saving predictions.")
    add_common_inference_args(metrics)
    metrics.add_argument("--eval_protocol", type=str, default="standard", choices=["standard", "online"])
    metrics.add_argument("--min_obs_len", type=int, default=-1)
    metrics.add_argument("--min_pred_len", type=int, default=-1)
    metrics.add_argument("--sliding_window", type=int, default=1)
    metrics.add_argument("--output_dir", type=str, default="outputs/evaluation")
    metrics.add_argument("--batch_size", type=int, default=32)
    metrics.add_argument("--num_workers", type=int, default=4)
    metrics.add_argument(
        "--sample_fraction",
        type=float,
        default=1.0,
        help="Fraction of the evaluation split to evaluate.",
    )

    args, unknown = parser.parse_known_args(argv)
    component_params = parse_component_param_args(
        unknown,
        ("model", "dataset", "dataloader"),
    )

    if args.checkpoint is not None:
        if any(component_params.values()):
            parser.error(
                "--model.*, --dataset.*, and --dataloader.* overrides are only "
                "valid with --model."
            )
        if args.obs_len is not None or args.pred_len is not None:
            parser.error("--obs_len and --pred_len are restored from the checkpoint.")
        if args.dataloader is not None:
            parser.error("--dataloader is restored from the checkpoint.")
    else:
        if args.dataset is None:
            parser.error("--dataset is required with --model.")
        if args.obs_len is None or args.pred_len is None:
            parser.error("--obs_len and --pred_len are required with --model.")

    args.component_params = component_params
    if args.num_modes is not None and args.num_modes <= 0:
        parser.error("--num_modes must be positive.")
    if not 0.0 < args.sample_fraction <= 1.0:
        parser.error("--sample_fraction must be in the interval (0, 1].")
    return args


def print_metrics_summary(results):
    def format_metric(value):
        return "n/a" if value is None else f"{value:.6f}"

    print("\nEvaluation summary")
    print(f"  protocol: {results['eval_protocol']}")
    print(f"  samples:  {results['num_scene_samples']}")
    print(f"  tracks:   {results['num_tracks']}")
    print(f"  ADE:      {format_metric(results['ade'])}")
    print(f"  FDE:      {format_metric(results['fde'])}")

    if results["num_multimodal_tracks"]:
        min_prefix = (
            "scene-min"
            if results.get("multimodal_selection") == "scene_joint"
            else "min"
        )
        print(
            f"  {min_prefix}ADE:   "
            f"{format_metric(results['min_ade'])}"
        )
        print(
            f"  {min_prefix}FDE:   "
            f"{format_metric(results['min_fde'])}"
        )

    calibration = results.get("calibration")
    if calibration is not None:
        print(f"  ECE:      {format_metric(calibration['ece'])}")
        print(
            "  MSNE:     "
            f"{format_metric(calibration['mean_normalized_mahalanobis'])}"
        )

    print(f"  saved:    {results['metrics_path']}")


def main(argv=None):
    args = build_args(argv)

    if args.checkpoint is not None:
        predictor = Predictor.load_from_checkpoint(
            checkpoint_path=args.checkpoint,
            device=args.device,
        )
        evaluation_config = build_checkpoint_evaluation(
            predictor=predictor,
            dataset_name=args.dataset,
            data_path=args.data_path,
            split=args.split,
        )
    else:
        evaluation_config = build_config_evaluation(
            model_name=args.model,
            dataset_name=args.dataset,
            dataloader_name=args.dataloader or "track",
            data_path=args.data_path,
            split=args.split,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            component_params=args.component_params,
        )
        predictor = Predictor.from_config(
            config=evaluation_config,
            device=args.device,
        )

    if args.num_modes is not None:
        if not hasattr(predictor.model, "num_modes"):
            raise ValueError(
                f"{predictor.model.__class__.__name__} does not support "
                "--num_modes."
            )
        set_num_modes = getattr(predictor.model, "set_num_modes", None)
        if callable(set_num_modes):
            set_num_modes(args.num_modes)
        else:
            predictor.model.num_modes = args.num_modes

    results = evaluate_metrics(
        predictor=predictor,
        evaluation_config=evaluation_config,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        eval_protocol=args.eval_protocol,
        min_obs_len=args.min_obs_len,
        min_pred_len=args.min_pred_len,
        sliding_window=args.sliding_window,
        sample_fraction=args.sample_fraction,
    )
    print_metrics_summary(results)


if __name__ == "__main__":
    main()
