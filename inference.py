#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

import torch

from evaluation import evaluate_checkpoint, generate_submission
from gui import run_inspection_gui


def print_metrics_summary(results):
    print("\nEvaluation summary")
    print("-" * 60)
    print(f"checkpoint       : {results['checkpoint']}")
    print(f"dataset/split    : {results['dataset']} / {results['split']}")
    print(f"eval protocol    : {results.get('eval_protocol', 'standard')}")
    print(f"obs len          : {results.get('sample_obs_len', results.get('obs_len'))} / {results.get('model_obs_len', results.get('obs_len'))} used/model")
    print(f"pred len         : {results.get('pred_len')}")
    print(f"scene samples    : {results['num_scene_samples']}")
    print(f"tracks evaluated : {results['num_tracks']}")
    print(f"eval loss        : {_format_metric(results.get('eval_loss'))}")
    print(f"ADE              : {_format_metric(results.get('ade'))}")
    print(f"FDE              : {_format_metric(results.get('fde'))}")

    uncertainty = results.get("uncertainty") or {}
    if uncertainty:
        print("\nUncertainty")
        for name, stats in uncertainty.items():
            print(
                f"{name:16}: "
                f"mean={_format_metric(stats.get('mean'))}, "
                f"min={_format_metric(stats.get('min'))}, "
                f"max={_format_metric(stats.get('max'))}"
            )

    calibration = results.get("calibration")
    if calibration:
        print("\nCalibration")
        print(f"kind             : {calibration.get('kind')}")
        print(f"points           : {calibration.get('num_points')}")
        print(f"ECE              : {_format_metric(calibration.get('ece'))}")
        print(f"mean m^2         : {_format_metric(calibration.get('mean_mahalanobis_squared'))}")
        print(f"mean m^2 / 2     : {_format_metric(calibration.get('mean_normalized_mahalanobis'))}")
        if results.get("calibration_plot"):
            print(f"calibration plot : {results['calibration_plot']}")

    print(f"\nSaved metrics    : {results['metrics_path']}")


def print_submission_summary(results):
    print("\nSubmission summary")
    print("-" * 60)
    print(f"checkpoint       : {results['checkpoint']}")
    print(f"dataset/split    : {results['dataset']} / {results['split']}")
    print(f"scene samples    : {results['num_scene_samples']}")
    print(f"predictions      : {results['written_predictions']}")
    print(f"skipped samples  : {results['skipped_samples']}")
    print(f"output file      : {results['output_path']}")
    print("\nSubmit this file manually to the benchmark leaderboard.")


def _format_metric(value):
    if value is None:
        return "n/a"
    return f"{float(value):.6f}"


def build_args():
    parser = argparse.ArgumentParser(description="TrajZoo inference and evaluation")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    metrics = subparsers.add_parser("metrics", help="Stream evaluation metrics without saving predictions.")
    metrics.add_argument("--checkpoint", type=str, required=True)
    metrics.add_argument("--dataset", type=str, default="trajzoo_dataset")
    metrics.add_argument("--data_path", type=str, required=True)
    metrics.add_argument("--split", type=str, default="test")
    metrics.add_argument("--output_dir", type=str, default="outputs/evaluation")
    metrics.add_argument("--batch_size", type=int, default=32)
    metrics.add_argument("--num_workers", type=int, default=4)
    metrics.add_argument("--obs_len", type=int, default=None)
    metrics.add_argument("--pred_len", type=int, default=None)
    metrics.add_argument("--eval_protocol", type=str, default="standard", choices=["standard", "online"])
    metrics.add_argument("--online_obs_len", type=int, default=2)
    metrics.add_argument("--min_future_len", type=int, default=1)
    metrics.add_argument("--sliding_window", type=int, default=1)
    metrics.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    inspect = subparsers.add_parser("inspect", help="Open interactive scenario inspection GUI.")
    inspect.add_argument("--checkpoint", type=str, required=True)
    inspect.add_argument("--dataset", type=str, default="trajzoo_dataset")
    inspect.add_argument("--data_path", type=str, required=True)
    inspect.add_argument("--split", type=str, default="test")
    inspect.add_argument("--obs_len", type=int, default=None)
    inspect.add_argument("--pred_len", type=int, default=None)
    inspect.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    inspect.add_argument("--no_lidar", action="store_true")
    inspect.add_argument("--max_objects", type=int, default=None)
    inspect.add_argument("--gui_backend", type=str, default="vispy", choices=["vispy"])
    inspect.add_argument(
        "--viz_mode",
        type=str,
        default="trajectory",
        choices=[
            "trajectory",
            "image",
            "lidar",
            "hd_map",
            "lidar_hd_map",
        ],
    )

    submission = subparsers.add_parser("submission", help="Generate a leaderboard submission file.")
    submission.add_argument("--checkpoint", type=str, required=True)
    submission.add_argument("--dataset", type=str, default="argoverse1")
    submission.add_argument("--data_path", type=str, required=True)
    submission.add_argument("--split", type=str, default="test")
    submission.add_argument("--output_path", type=str, required=True)
    submission.add_argument("--batch_size", type=int, default=128)
    submission.add_argument("--obs_len", type=int, default=None)
    submission.add_argument("--pred_len", type=int, default=None)
    submission.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return parser.parse_args()


def main():
    args = build_args()

    if args.mode == "metrics":
        results = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            dataset_name=args.dataset,
            data_path=args.data_path,
            split=args.split,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            eval_protocol=args.eval_protocol,
            online_obs_len=args.online_obs_len,
            min_future_len=args.min_future_len,
            sliding_window=args.sliding_window,
        )
        print_metrics_summary(results)

    elif args.mode == "inspect":

        try:
            run_inspection_gui(
                checkpoint_path=args.checkpoint,
                dataset_name=args.dataset,
                data_path=args.data_path,
                split=args.split,
                device=args.device,
                obs_len=args.obs_len,
                pred_len=args.pred_len,
                no_lidar=args.no_lidar,
                max_objects=args.max_objects,
                viz_mode=args.viz_mode,
                gui_backend=args.gui_backend,
            )
        except ValueError as exc:
            print(f"Error: {exc}")
            raise SystemExit(1) from exc

    elif args.mode == "submission":
        results = generate_submission(
            checkpoint_path=args.checkpoint,
            dataset_name=args.dataset,
            data_path=args.data_path,
            split=args.split,
            output_path=args.output_path,
            batch_size=args.batch_size,
            device=args.device,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
        )
        print_submission_summary(results)


if __name__ == "__main__":
    main()
