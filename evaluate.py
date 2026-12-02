#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate a TrajZoo predictor and save aggregate trajectory metrics."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from core.evaluation import evaluate_metrics
from core.evaluation.metrics.uncertainty_estimation import FORECAST_SCORE_COLUMNS
from predictor import Predictor
from core.training.config import coerce_component_params, resolve_dataset_sample_fps
from core.data.dataset_compatibility import (
    checkpoint_input_contract,
    resolve_dataset_input_contract,
    validate_input_contract,
)
from core.training.registry import (
    build_component,
    fetch_component,
    list_component_names,
    resolve_component_config,
    validate_compatible,
)


def _config_model_names():
    """Return registry model names that can run without a checkpoint."""
    return tuple(
        name
        for name in list_component_names("model")
        if not fetch_component("model", name).metadata["trainable"]
    )


def build_args(argv=None):
    """Parse metric-evaluation arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a TrajZoo predictor.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint_path")
    source.add_argument("--model", choices=_config_model_names())
    parser.add_argument("--params", help="Optional tuned-parameter YAML applied to --model.")
    parser.add_argument("--dataset", required=True, choices=list_component_names("dataset"))
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--obs_len", type=str)
    parser.add_argument("--pred_len", type=str)
    parser.add_argument("--sliding_window", type=int, default=None)
    parser.add_argument("--num_modes", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", default="outputs/evaluation")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--sample_fraction", type=float, default=1.0)
    parser.add_argument(
        "--dataset.common_coordinates", dest="common_coordinates",
        type=lambda value: value.lower(), choices=("true", "false"), default=None,
        help="Opt in/out of common metric coordinates; omitted restores the checkpoint setting.",
    )
    parser.add_argument(
        "--dataset.sample_fps", dest="sample_fps", type=float, default=None,
        help="Evaluation output frequency; omitted restores checkpoint frequency where supported.",
    )

    args = parser.parse_args(argv)
    if args.checkpoint_path is not None:
        print("Observation and prediction lengths will be restored from the checkpoint.")
        if args.params is not None:
            print("The parameter file is ignored when loading a checkpoint.")
    elif args.obs_len is None or args.pred_len is None:
        parser.error("--obs_len and --pred_len are required with --model.")
    if args.model is not None and args.num_modes is not None:
        parser.error("--num_modes is only valid with --checkpoint_path.")
    if args.num_modes is not None and args.num_modes <= 0:
        parser.error("--num_modes must be positive.")
    if args.sliding_window is not None and args.sliding_window < 1:
        parser.error("--sliding_window must be at least 1.")
    if not 0.0 < args.sample_fraction <= 1.0:
        parser.error("--sample_fraction must be in the interval (0, 1].")
    if args.common_coordinates is not None:
        args.common_coordinates = args.common_coordinates == "true"
    if args.sample_fps is not None and (
        not math.isfinite(args.sample_fps) or args.sample_fps <= 0
    ):
        parser.error("--dataset.sample_fps must be finite and positive.")
    return args


def _dataloader_from_predictor(predictor):
    """Resolve the evaluator's dataloader from the predictor configuration."""
    checkpoint_dataloader = predictor.config.get("dataloader")
    if checkpoint_dataloader is not None:
        return checkpoint_dataloader["name"], checkpoint_dataloader.get("params", {})

    model_spec = fetch_component("model", predictor.config["model"]["name"])
    dataloader_name = model_spec.metadata.get("default_dataloader")
    compatible = model_spec.compatibility.get("dataloaders", [])
    if dataloader_name is None and len(compatible) == 1:
        dataloader_name = compatible[0]
    if dataloader_name is None:
        raise ValueError(
            f"model/{model_spec.name} must declare metadata.default_dataloader "
            "when it supports multiple dataloaders."
        )
    return dataloader_name, {}


def _checkpoint_load_map(predictor):
    """Read the map-loading contract stored in a checkpoint configuration.

    Native reader configurations must explicitly agree on ``load_map``.
    For older checkpoints saved with ``prepared_dataset``, infer map loading
    from the predictor's map preprocessor.
    """
    datasets = predictor.config.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError(
            "Checkpoint configuration does not contain dataset definitions."
        )

    split_flags = {}
    for split, config in datasets.items():
        if config is None:
            continue
        if isinstance(config, dict) and config.get("name") == "prepared_dataset":
            # Older prepared views may retain maps for other consumers.
            split_flags[split] = (
                getattr(predictor.model, "map_preprocessor", None) is not None
            )
            continue
        params = config.get("params") if isinstance(config, dict) else None
        if not isinstance(params, dict) or "load_map" not in params:
            raise ValueError(
                "Checkpoint dataset {!r} does not explicitly define "
                "load_map.".format(split)
            )
        split_flags[split] = bool(params["load_map"])

    unique_flags = set(split_flags.values())
    if len(unique_flags) != 1:
        raise ValueError(
            "Checkpoint contains inconsistent load_map values across splits: "
            "{}".format(split_flags)
        )
    return unique_flags.pop()


def _dataset_runtime_params(args, predictor=None):
    """Restore physical checkpoint settings without changing locked native rates."""
    spec = fetch_component("dataset", args.dataset)
    params = coerce_component_params("dataset", args.dataset, {})
    expected = (
        checkpoint_input_contract(predictor.config)
        if predictor is not None and args.checkpoint_path is not None else None
    )
    requested_common = getattr(args, "common_coordinates", None)
    common = requested_common if requested_common is not None else (
        expected.get("common_coordinates", False) if expected else False
    )
    if "common_coordinates" in spec.params:
        params["common_coordinates"] = common
    elif requested_common is not None or common:
        raise ValueError(f"dataset/{spec.name} does not support common_coordinates.")

    requested_fps = getattr(args, "sample_fps", None)
    fps = requested_fps if requested_fps is not None else (
        expected.get("sample_fps") if expected else None
    )
    if fps is not None and "sample_fps" in spec.params:
        params["sample_fps"] = float(fps)
    elif fps is not None:
        native_fps = resolve_dataset_sample_fps(spec, params)
        if native_fps is None or not math.isclose(float(fps), native_fps):
            raise ValueError(
                f"dataset/{spec.name} has a fixed native sample_fps={native_fps}; "
                f"requested/checkpoint sample_fps={fps}."
            )
    return params


def _build_dataset(args, predictor, obs_len, pred_len):
    """Build the evaluation dataset with all available future GT points."""
    dataset_spec = fetch_component("dataset", args.dataset)
    params = _dataset_runtime_params(args, predictor)
    params.update({
        "root": str(args.data_path),
        "split": str(args.split),
        "obs_len": obs_len,
        "pred_len": pred_len,
    })
    params["sliding_window"] = args.sliding_window if args.sliding_window is not None else 1
    if "load_map" in dataset_spec.params and args.checkpoint_path is not None:
        params["load_map"] = _checkpoint_load_map(predictor)
        model_uses_map = (
            getattr(predictor.model, "map_preprocessor", None) is not None
        )
        if params["load_map"] != model_uses_map:
            raise ValueError(
                "Checkpoint dataset load_map={} conflicts with model "
                "map_preprocessor={}.".format(
                    params["load_map"],
                    type(predictor.model.map_preprocessor).__name__
                    if model_uses_map else None,
                )
            )
    if "sample_fraction" in dataset_spec.params:
        params["sample_fraction"] = args.sample_fraction

    config = resolve_component_config(
        "dataset", {"name": args.dataset, "params": params}
    )
    dataset = build_component("dataset", config, allow_partial_future=True)
    if getattr(dataset, "has_future", True) is False:
        raise ValueError(
            f"The {config['name']} split {args.split!r} has no future ground truth."
        )
    return dataset, config


def _build_dataloader(dataset, name, params, batch_size, num_workers):
    """Build the internally resolved evaluation dataloader."""
    loader_params = coerce_component_params("dataloader", name, dict(params))
    loader_params.update({
        "batch_size": batch_size,
        "num_workers": num_workers,
        "shuffle": False,
    })
    return build_component(
        "dataloader",
        {"name": name, "params": loader_params},
        dataset=dataset,
        shuffle=False,
    )


def _configure_runtime_num_modes(predictor, num_modes):
    """Apply a model's explicit runtime mode-count hook when available.

    Fixed-output models must retain the mode count used to construct their
    trained decoder.  Their predictions are reduced by ``Predictor`` after the
    full output has been produced.  Models that can safely change how many
    samples they generate may opt in by implementing ``set_num_modes``.
    """
    if num_modes is None:
        return
    setter = getattr(predictor.model, "set_num_modes", None)
    if callable(setter):
        setter(num_modes)


def _save_sparsification_plot(results, output_path, *, error_name="mse"):
    """Draw the curves on the same step grid used to integrate AUSE."""
    suffix = "" if error_name == "mse" else f"_{error_name}"
    curves = results.get(f"sparsification{suffix}")
    if curves is None:
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fractions = [*curves["removed_fraction"], 1.0]
    ranked = curves[f"uncertainty_{error_name}"]
    oracle = curves[f"oracle_{error_name}"]
    ranked = [*ranked, ranked[-1]]
    oracle = [*oracle, oracle[-1]]
    figure, axis = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    axis.step(fractions, ranked, where="post", label="Uncertainty ranking")
    axis.step(fractions, oracle, where="post", label="Oracle")
    axis.fill_between(fractions, oracle, ranked, step="post", alpha=0.18)
    axis.set(
        xlim=(0, 1),
        ylim=(0, None),
        xlabel="Forecasts removed",
        ylabel=f"Normalized {error_name.upper()}",
        title=f"Sparsification (AUSE = {results[f'ause{suffix}']:.6f})",
    )
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return str(output_path)


def _save_results(results, uncertainty_metrics, output_dir):
    """Save evaluation metrics, forecast scores, and plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results["calibration_plot"] = uncertainty_metrics.save_plot(
        output_dir / "calibration_curve.png"
    )
    if "ause" in results:
        for metric in FORECAST_SCORE_COLUMNS[:-1]:
            suffix = "" if metric == "mse" else f"_{metric}"
            results[f"sparsification{suffix}_plot"] = _save_sparsification_plot(
                results, output_dir / f"sparsification{suffix}.png", error_name=metric
            )
    forecast_scores = results.pop("forecast_scores", None)
    if forecast_scores is not None:
        scores_path = output_dir / "forecast_scores.csv"
        np.savetxt(
            scores_path, forecast_scores, delimiter=",", fmt="%.17g",
            header=",".join(FORECAST_SCORE_COLUMNS), comments="",
        )
        results["forecast_scores_path"] = str(scores_path)
    metrics_path = output_dir / "metrics.json"
    results["metrics_path"] = str(metrics_path)
    with metrics_path.open("w") as file:
        json.dump(results, file, indent=2)


def print_metrics_summary(results):
    """Print the metrics returned by the evaluator."""
    def formatted(value):
        return "n/a" if value is None else f"{value:.6f}"

    print("\nEvaluation summary")
    print(f"  samples:  {results['num_scene_samples']}")
    print(f"  tracks:   {results['num_tracks']}")
    print(f"  ADE:      {formatted(results['ade'])}")
    print(f"  FDE:      {formatted(results['fde'])}")
    hit_rate = results.get("hit_rate")
    if hit_rate is not None:
        for threshold, value in hit_rate.items():
            print(f"  HR@{threshold}:  {100.0 * value:.2f}%")
    if results["num_multimodal_tracks"]:
        prefix = "scene-min" if results.get("multimodal_selection") == "scene_joint" else "min"
        print(f"  {prefix}ADE:   {formatted(results['min_ade'])}")
        print(f"  {prefix}FDE:   {formatted(results['min_fde'])}")
    if results["brier_min_ade"] is not None:
        print(f"  Brier-minADE: {formatted(results['brier_min_ade'])}")
        print(f"  Brier-minFDE: {formatted(results['brier_min_fde'])}")
    if "ause" in results:
        print(f"  AUSE ({results['num_ause_forecasts']} forecasts)")
        for metric in FORECAST_SCORE_COLUMNS[:-1]:
            suffix = "" if metric == "mse" else f"_{metric}"
            print(f"    {metric.upper()}: {formatted(results[f'ause{suffix}'])}")
    calibration = results.get("calibration")
    if calibration is not None:
        print(f"  Predictive NLL: {formatted(calibration['predictive_nll'])}")
        multimodal = calibration["best_mode"] is not None
        primary_prefix = "Top-1 " if multimodal else ""
        if calibration["top1"] is not None:
            _print_calibration_summary(
                calibration["top1"], primary_prefix, formatted
            )
        if multimodal:
            _print_calibration_summary(
                calibration["best_mode"], "Best-mode ", formatted
            )
        _print_uncertainty_diagnostics(
            calibration.get("diagnostics"),
            formatted,
            primary_prefix.strip() or "Single-mode",
        )
    min_prefix = "scene-min" if results.get("multimodal_selection") == "scene_joint" else "min"
    categories = results.get("by_category") or {}
    _print_trajectory_breakdown("By category", categories, formatted, min_prefix)
    _print_trajectory_breakdown(
        "By trajectory tag", results.get("by_motion_type"), formatted, min_prefix,
    )
    for category, metrics in sorted(categories.items()):
        _print_trajectory_breakdown(
            f"Trajectory tags within {category}", metrics.get("by_motion_type"),
            formatted, min_prefix,
        )
    print(f"  saved:    {results['metrics_path']}")


def _print_trajectory_breakdown(title, groups, formatted, min_prefix):
    """Display already-computed category/tag metrics without regrouping tracks."""
    if not groups:
        return
    thresholds = list(dict.fromkeys(
        threshold for metrics in groups.values()
        for threshold in (metrics.get("hit_rate") or {})
    ))
    multimodal = any(metrics.get("num_multimodal_tracks", 0) for metrics in groups.values())
    header = ["Group", "Tracks", "ADE", "FDE"]
    if multimodal:
        header += [f"{min_prefix}ADE", f"{min_prefix}FDE"]
    header += [f"HR@{threshold}" for threshold in thresholds]
    rows = [header]
    for label, metrics in sorted(groups.items()):
        row = [label, str(metrics["num_tracks"]),
               formatted(metrics.get("ade")), formatted(metrics.get("fde"))]
        if multimodal:
            row += [formatted(metrics.get("min_ade")), formatted(metrics.get("min_fde"))]
        rates = metrics.get("hit_rate") or {}
        row += [
            "n/a" if rates.get(threshold) is None else f"{100.0 * rates[threshold]:.2f}%"
            for threshold in thresholds
        ]
        rows.append(row)
    widths = [max(len(value) for value in column) for column in zip(*rows)]
    print(f"\n{title}")
    for row in rows:
        print("  " + "  ".join(
            value.ljust(width) if index == 0 else value.rjust(width)
            for index, (value, width) in enumerate(zip(row, widths))
        ))
    print()


def _print_calibration_summary(calibration, prefix, formatted):
    """Print ECE and MSNE for one calibration mode selection."""
    overall = calibration["overall"]
    at_one_second = calibration["at_1s"]
    at_final = calibration["at_final"]
    print(f"  {prefix}ECE:      {formatted(overall['ece'])}")
    if at_one_second is not None:
        print(f"  {prefix}ECE@1s:   {formatted(at_one_second['ece'])}")
    print(f"  {prefix}ECE@final: {formatted(at_final['ece'])}")
    print(f"  {prefix}MSNE:     {formatted(overall['mean_normalized_mahalanobis'])}")
    if at_one_second is not None:
        print(
            f"  {prefix}MSNE@1s:  "
            f"{formatted(at_one_second['mean_normalized_mahalanobis'])}"
        )
    print(
        f"  {prefix}MSNE@final: "
        f"{formatted(at_final['mean_normalized_mahalanobis'])}"
    )


def _print_uncertainty_diagnostics(diagnostics, formatted, primary_label):
    """Print compact distribution-tail diagnostics when available."""
    if not diagnostics:
        return
    for name, label in (
        ("top1_mahalanobis_squared", f"{primary_label} d²"),
        ("best_mode_mahalanobis_squared", "Best-mode d²"),
        ("top1_standard_deviation", f"{primary_label} std"),
        ("best_mode_standard_deviation", "Best-mode std"),
    ):
        values = diagnostics.get(name)
        if values is None:
            continue
        pairs = ", ".join(
            f"q{100 * quantile:g}={formatted(value)}"
            for quantile, value in zip(values["quantiles"], values["values"])
        )
        print(f"  {label} quantiles: {pairs}")


def main(argv=None):
    """Reconstruct the predictor, evaluate it, and print the results."""
    args = build_args(argv)
    if args.checkpoint_path is not None:
        predictor = Predictor.from_checkpoint(
            args.checkpoint_path,
            device=args.device,
            num_modes=args.num_modes,
        )
    else:
        dataset_params = _dataset_runtime_params(args)
        sample_fps = resolve_dataset_sample_fps(
            fetch_component("dataset", args.dataset), dataset_params
        )
        predictor = Predictor.from_config(
            model_name=args.model,
            obs_len=args.obs_len,
            pred_len=args.pred_len,
            params=args.params,
            device=args.device,
            fps=sample_fps,
        )

    dataloader_name, dataloader_params = _dataloader_from_predictor(predictor)
    model_spec = fetch_component("model", predictor.config["model"]["name"])
    validate_compatible(model_spec, "dataloaders", dataloader_name, "dataloader")

    data_config = predictor.config.get("data", {})
    obs_len = data_config.get("obs_len", predictor.config.get("obs_len"))
    pred_len = data_config.get("pred_len", predictor.config.get("pred_len"))
    _configure_runtime_num_modes(predictor, args.num_modes)

    dataset, dataset_config = _build_dataset(args, predictor, obs_len, pred_len)
    input_contract = resolve_dataset_input_contract(dataset, dataset_config)
    if args.checkpoint_path is not None:
        validate_input_contract(checkpoint_input_contract(predictor.config), input_contract)
    sample_fps = input_contract["sample_fps"]
    if sample_fps is None:
        raise ValueError("Evaluation requires a resolved dataset sample_fps.")
    distance_unit = input_contract["coordinate_units"]
    if distance_unit is None:
        # Preserve ordinary legacy custom sources without pretending their
        # unknown physical convention is safe for cross-dataset comparison.
        distance_unit = "unknown"
    dataloader = _build_dataloader(
        dataset,
        dataloader_name,
        dataloader_params,
        args.batch_size,
        args.num_workers,
    )
    results, uncertainty_metrics = evaluate_metrics(
        predictor,
        dataloader,
        pred_len,
        sample_fps=sample_fps,
        distance_unit=distance_unit,
        include_forecast_scores=True,
    )
    results.update({
        "model": predictor.config["model"]["name"],
        "model_params": predictor.config["model"].get("params", {}),
        "dataset": dataset_config["name"],
        "source_dataset": input_contract["dataset_name"],
        "dataset_params": dataset_config["params"],
        "input_contract": input_contract,
        "data_path": str(args.data_path),
        "split": args.split,
        "obs_len": obs_len,
        "pred_len": pred_len,
        "sliding_window": getattr(dataset, "sliding_window", args.sliding_window or 1),
        "num_scene_samples": len(dataset),
    })
    _save_results(results, uncertainty_metrics, args.output_dir)
    print_metrics_summary(results)


if __name__ == "__main__":
    main()
