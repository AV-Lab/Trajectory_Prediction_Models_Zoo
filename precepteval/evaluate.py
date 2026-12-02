"""Evaluate a checkpoint on ground-truth or tracked histories."""

import argparse
import math
from pathlib import Path

import torch

from core.data.dataset_compatibility import (
    checkpoint_input_contract,
    resolve_dataset_input_contract,
    validate_input_contract,
)
from core.training.registry import list_component_names
from evaluate import _build_dataset, _save_results, print_metrics_summary
from predictor import Predictor

from .matcher import MODES, run_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, nargs="+", default=["predictor"])
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--dataset", choices=list_component_names("dataset"), required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--dataset.sample_fps", dest="sample_fps", type=float,
        help="Evaluation sample rate. Defaults to the checkpoint rate where supported.",
    )
    parser.add_argument("--detections-path", type=Path)
    parser.add_argument("--detection-format", choices=("waymo", "kitti", "nuscenes"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sample_fraction", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/perception_evaluation"))
    args = parser.parse_args(argv)
    modes = tuple(dict.fromkeys(args.mode))
    if "detector_tracker_predictor" in modes and (args.detections_path is None or not args.detection_format):
        parser.error("detector_tracker_predictor requires --detections-path and --detection-format.")
    if not 0 < args.sample_fraction <= 1:
        parser.error("--sample_fraction must be in (0, 1].")
    if args.sample_fps is not None and (
        not math.isfinite(args.sample_fps) or args.sample_fps <= 0
    ):
        parser.error("--dataset.sample_fps must be finite and positive.")

    predictor = Predictor.from_checkpoint(args.checkpoint_path, device=args.device)
    obs_len, pred_len = predictor.model.obs_len, predictor.model.pred_len
    args.sliding_window = None
    dataset, config = _build_dataset(args, predictor, obs_len, pred_len)
    contract = resolve_dataset_input_contract(dataset, config)
    validate_input_contract(checkpoint_input_contract(predictor.config), contract)
    if contract["sample_fps"] is None:
        raise ValueError("Perception evaluation requires a resolved sample_fps.")

    for mode, results, calibration in run_evaluation(
        predictor, dataset, modes, sample_fps=contract["sample_fps"],
        distance_unit=contract["coordinate_units"] or "unknown",
        detections_path=args.detections_path, detection_format=args.detection_format,
        num_workers=args.num_workers,
    ):
        results.update({
            "checkpoint": args.checkpoint_path,
            "dataset": args.dataset,
            "split": args.split,
            "input_contract": contract,
        })
        output_dir = args.output_dir / mode if len(modes) > 1 else args.output_dir
        _save_results(results, calibration, output_dir)
        print(f"\n{mode}")
        print_metrics_summary(results)


if __name__ == "__main__":
    main()
