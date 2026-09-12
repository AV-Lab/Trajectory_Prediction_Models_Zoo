#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cluster full-trajectory train descriptors for dataset balancing."""

import argparse
from pathlib import Path

from clustering import cluster_motion_dataset
from training.config import (
    _set_shared_param,
    coerce_component_params,
    parse_component_param_args,
    resolve_dataset_sample_fps,
)
from training.registry import (
    build_component,
    fetch_component,
    list_component_names,
    resolve_component_config,
)
from utils.sequence_lengths import resolve_sequence_length


COMPONENT_TYPES = ("dataset", "dataloader")


def build_parser():
    """Build the intentionally small clustering command-line interface."""
    parser = argparse.ArgumentParser(
        description="Cluster full-trajectory train features for balancing.",
        allow_abbrev=False,
        epilog=(
            "Component params use --component.param value, for example "
            "--dataset.recording_cache_size 24."
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list_component_names("dataset"),
    )
    parser.add_argument("--data_path", required=True)
    parser.add_argument(
        "--dataloader",
        default="track",
        choices=list_component_names("dataloader"),
    )
    parser.add_argument("--obs_len", required=True)
    parser.add_argument("--pred_len", required=True)
    parser.add_argument("--sliding_window", type=int)
    parser.add_argument("--sample_fraction", type=float)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--output_dir", default="outputs/clustering")
    parser.add_argument(
        "--curvature_k", type=int, default=10,
        help="Maximum curvature groups per category using centered cumulative distance; limited by distinct vectors.",
    )
    parser.add_argument(
        "--speed_k", type=int, default=3,
        help="Maximum speed subgroups within each curvature group.",
    )
    parser.add_argument("--cluster_seed", type=int, default=42)
    parser.add_argument(
        "--cluster_dir",
        help=("Fitted artifact directory; defaults to "
              "clustering/clustered/<dataset>_motion_c<C>_s<S>."),
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Write category overviews and speed-subgroup detail PNGs to --output_dir.",
    )
    parser.add_argument(
        "--num_representatives", type=int, default=10,
        help="Additional nearest examples per speed subgroup, besides its exemplar.",
    )
    return parser


def parse_args(argv=None):
    """Parse top-level flags and existing component parameter overrides."""
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    try:
        raw_component_params = parse_component_param_args(unknown, COMPONENT_TYPES)
    except ValueError as error:
        parser.error(str(error))
    for name in ("curvature_k", "speed_k"):
        if getattr(args, name) <= 0:
            parser.error("--{} must be positive.".format(name))
    if args.cluster_dir is None:
        args.cluster_dir = str(
            Path(__file__).resolve().parent / "clustering" / "clustered"
            / "{}_motion_c{}_s{}".format(args.dataset, args.curvature_k, args.speed_k)
        )
    return args, raw_component_params


def resolve_sampling_config(args, raw_component_params):
    """Resolve only the existing dataset and dataloader components."""
    dataset_spec = fetch_component("dataset", args.dataset)
    dataset_params = coerce_component_params(
        "dataset",
        args.dataset,
        raw_component_params["dataset"],
    )
    sample_fps = resolve_dataset_sample_fps(dataset_spec, dataset_params)
    if sample_fps is None:
        raise ValueError(
            "dataset/{} must define sample_fps or native_fps for motion "
            "features.".format(args.dataset)
        )

    obs_len = resolve_sequence_length(args.obs_len, sample_fps, "obs_len")
    pred_len = resolve_sequence_length(args.pred_len, sample_fps, "pred_len")
    for name, value in (
        ("root", str(args.data_path)), ("split", "train"),
        ("obs_len", obs_len), ("pred_len", pred_len),
    ):
        _set_shared_param(dataset_params, name, value, "dataset")
    for name, value in (("min_obs_len", -1), ("min_pred_len", -1), ("load_map", False)):
        if name in dataset_spec.params:
            _set_shared_param(dataset_params, name, value, "dataset")
    for name in ("sliding_window", "sample_fraction"):
        value = getattr(args, name)
        if value is not None:
            _set_shared_param(dataset_params, name, value, "dataset")

    dataset_config = resolve_component_config(
        "dataset",
        {"name": args.dataset, "params": dataset_params},
    )

    dataloader_params = coerce_component_params(
        "dataloader",
        args.dataloader,
        raw_component_params["dataloader"],
    )
    _set_shared_param(dataloader_params, "shuffle", False, "dataloader")
    for name in ("batch_size", "num_workers"):
        value = getattr(args, name)
        if value is not None:
            _set_shared_param(dataloader_params, name, value, "dataloader")
    dataloader_config = resolve_component_config(
        "dataloader",
        {"name": args.dataloader, "params": dataloader_params},
    )
    return {
        "dataset": dataset_config,
        "dataloader": dataloader_config,
        "sample_fps": sample_fps,
        "obs_len": obs_len,
        "pred_len": pred_len,
    }


def main(argv=None):
    """Build existing components and fit category-wise motion clusters."""
    args, raw_component_params = parse_args(argv)
    config = resolve_sampling_config(args, raw_component_params)

    print("[cluster] building train dataset")
    dataset = build_component("dataset", config["dataset"])
    if not dataset.has_future:
        raise ValueError("Clustering requires train data with future ground truth.")

    print("[cluster] building dataloader={}".format(config["dataloader"]["name"]))
    dataloader = build_component(
        "dataloader",
        config["dataloader"],
        dataset=dataset,
    )
    print("[cluster] extracting full-trajectory motion features")
    summary = cluster_motion_dataset(
        dataloader,
        obs_len=config["obs_len"],
        pred_len=config["pred_len"],
        sample_fps=config["sample_fps"],
        cluster_dir=args.cluster_dir,
        curvature_k=args.curvature_k,
        speed_k=args.speed_k,
        random_seed=args.cluster_seed,
        visualize=args.visualize,
        num_representatives=args.num_representatives,
        output_dir=args.output_dir,
        dataset_config=config["dataset"],
        dataloader_config=config["dataloader"],
    )
    print("Clustering summary")
    print("trajectories: {}".format(summary["num_samples"]))
    print("curvature metric: {}".format(summary["curvature_metric"]))
    print("requested maximum groups: curvature={} | speed per curvature={}".format(
        args.curvature_k, args.speed_k,
    ))
    for category, groups in summary["cluster_counts"].items():
        effective = summary["effective_counts"][category]
        print("{}: curvature fitted={} | occupied={}".format(
            category, effective["curvature_fit_k"], len(groups),
        ))
        for curvature_id, group in groups.items():
            print("  curvature {}: {} trajectories | speed fitted={} occupied={} | counts={}".format(
                curvature_id, group["count"], effective["speed_fit_k"][curvature_id],
                len(group["speed_counts"]), group["speed_counts"],
            ))
    print("saved: {}".format(summary["artifact_path"]))
    for path in summary["plots"]:
        print("plot:  {}".format(path))


if __name__ == "__main__":
    main()
