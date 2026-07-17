#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse

import torch

from evaluation import evaluate_metrics
from predictor import Predictor


def add_common_inference_args(parser):
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="trajzoo_dataset")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")


def build_args():
    parser = argparse.ArgumentParser(description="TrajZoo inference and evaluation")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    metrics = subparsers.add_parser("metrics", help="Stream evaluation metrics without saving predictions.")
    add_common_inference_args(metrics)
    metrics.add_argument("--eval_protocol", type=str, default="standard", choices=["standard", "online"])
    metrics.add_argument("--online_obs_len", type=int, default=2)
    metrics.add_argument("--min_future_len", type=int, default=1)
    metrics.add_argument("--sliding_window", type=int, default=1)
    metrics.add_argument("--output_dir", type=str, default="outputs/evaluation")
    metrics.add_argument("--batch_size", type=int, default=32)
    metrics.add_argument("--num_workers", type=int, default=4)

    return parser.parse_args()


def main():
    args = build_args()

    predictor = Predictor.load_from_checkpoint(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    evaluate_metrics(
        predictor=predictor,
        dataset_name=args.dataset,
        data_path=args.data_path,
        split=args.split,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        eval_protocol=args.eval_protocol,
        online_obs_len=args.online_obs_len,
        min_future_len=args.min_future_len,
        sliding_window=args.sliding_window,
    )


if __name__ == "__main__":
    main()
