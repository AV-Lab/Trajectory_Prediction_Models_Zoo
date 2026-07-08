#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

import torch

from evaluation import evaluate_checkpoint
from gui import run_inspection_gui
from visualization.adapters import SUPPORTED_VIZ_MODES


def add_common_inference_args(parser):
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="trajzoo_dataset")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--obs_len", type=int, default=None)
    parser.add_argument("--pred_len", type=int, default=None)
    parser.add_argument("--eval_protocol", type=str, default="standard", choices=["standard", "online"])
    parser.add_argument("--online_obs_len", type=int, default=2)
    parser.add_argument("--min_future_len", type=int, default=1)
    parser.add_argument("--sliding_window", type=int, default=1)


def build_args():
    parser = argparse.ArgumentParser(description="TrajZoo inference and evaluation")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    metrics = subparsers.add_parser("metrics", help="Stream evaluation metrics without saving predictions.")
    add_common_inference_args(metrics)
    metrics.add_argument("--output_dir", type=str, default="outputs/evaluation")
    metrics.add_argument("--batch_size", type=int, default=32)
    metrics.add_argument("--num_workers", type=int, default=4)

    inspect = subparsers.add_parser("inspect", help="Open interactive scenario inspection GUI.")
    add_common_inference_args(inspect)
    inspect.add_argument("--max_scenarios", type=int, default=None)
    inspect.add_argument("--scenario_ids", nargs="+", default=None)
    inspect.add_argument(
        "--viz_mode",
        type=str,
        default="trajectory",
        choices=sorted(SUPPORTED_VIZ_MODES),
    )

    return parser.parse_args()


def main():
    args = build_args()

    if args.mode == "metrics":
        evaluate_checkpoint(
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
                viz_mode=args.viz_mode,
            )
        except ValueError as exc:
            print(f"Error: {exc}")
            raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
