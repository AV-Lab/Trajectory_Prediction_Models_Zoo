#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path

import torch

from evaluation.metrics import (
    TrajectoryMetricsAccumulator,
    UncertaintyMetricsAccumulator,
)
from training.registry import build_component, component_config, fetch_component

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def _move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _resolve_protocol(
    name,
    model_obs_len,
    pred_len,
    online_obs_len,
    min_future_len,
    sliding_window,
):
    name = str(name or "standard").lower()
    if name not in {"standard", "online"}:
        raise ValueError("eval_protocol must be either 'standard' or 'online'.")

    min_future_len = int(min_future_len)
    if not 1 <= min_future_len <= pred_len:
        raise ValueError("min_future_len must be between 1 and pred_len.")

    if name == "online":
        sample_obs_len = int(online_obs_len)
        if not 2 <= sample_obs_len <= model_obs_len:
            raise ValueError("online_obs_len must be between 2 and the model obs_len.")
        return {
            "name": name,
            "sample_obs_len": sample_obs_len,
            "allow_partial_future": True,
            "min_future_len": min_future_len,
            "sliding_window": 1,
            "future_policy": "available_until_track_end",
        }

    sliding_window = int(sliding_window)
    if sliding_window < 1:
        raise ValueError("sliding_window must be at least 1.")
    return {
        "name": name,
        "sample_obs_len": model_obs_len,
        "allow_partial_future": False,
        "min_future_len": min_future_len,
        "sliding_window": sliding_window,
        "future_policy": "full_horizon_required",
    }


def _build_evaluation_dataset(
    training_dataset_config,
    requested_dataset_name,
    data_path,
    split,
    obs_len,
    pred_len,
    protocol,
    load_map,
):
    if not isinstance(training_dataset_config, dict):
        raise ValueError("Checkpoint config does not contain a resolved training dataset.")

    checkpoint_dataset_name = training_dataset_config.get("name")
    if not checkpoint_dataset_name:
        raise ValueError("Checkpoint training dataset config does not contain a name.")

    if requested_dataset_name is not None:
        requested_name = fetch_component("dataset", requested_dataset_name).name
        if requested_name != checkpoint_dataset_name:
            raise ValueError(
                f"Checkpoint was trained with dataset {checkpoint_dataset_name!r}, but "
                f"evaluation requested {requested_dataset_name!r}."
            )

    params = dict(training_dataset_config.get("params", {}))
    params.update({
        "split": split,
        "obs_len": obs_len,
        "pred_len": pred_len,
        "sample_obs_len": protocol["sample_obs_len"],
        "allow_partial_future": protocol["allow_partial_future"],
        "min_future_len": protocol["min_future_len"],
        "sliding_window": protocol["sliding_window"],
    })
    if data_path is not None:
        params["root"] = data_path
    if "load_map" in params:
        params["load_map"] = load_map
    if "sample_fraction" in params:
        params["sample_fraction"] = 1.0
    params.pop("scenario_ids", None)
    params.pop("max_scenarios", None)

    dataset_config = component_config(
        "dataset",
        checkpoint_dataset_name,
        params,
    )
    dataset = build_component("dataset", dataset_config)
    if getattr(dataset, "has_future", True) is False:
        raise ValueError(
            f"The {checkpoint_dataset_name} split {split!r} does not contain future ground truth."
        )
    return dataset, dataset_config


def _build_evaluation_loader(config, dataset, batch_size, num_workers):
    loader_cfg = {
        "name": config["dataloader"]["name"],
        "params": dict(config["dataloader"].get("params", {})),
    }
    loader_cfg["params"].update({
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "shuffle": False,
    })
    return build_component(
        "dataloader",
        loader_cfg,
        dataset=dataset,
        shuffle=False,
    )


def _flatten_scene_tracks(value, scene_layout):
    if value is None:
        return None
    if isinstance(value, dict):
        return {
            key: _flatten_scene_tracks(item, scene_layout)
            for key, item in value.items()
        }
    if not isinstance(value, torch.Tensor) or not scene_layout:
        return value
    return value.reshape(value.size(0) * value.size(1), *value.shape[2:])


def _select_tracks(value, track_mask):
    if value is None or track_mask is None:
        return value
    if isinstance(value, dict):
        return {key: _select_tracks(item, track_mask) for key, item in value.items()}
    if not isinstance(value, torch.Tensor):
        return value
    if value.dim() == 0 or value.size(0) != track_mask.numel():
        return value
    return value[track_mask]


def _progress(loader, split):
    if tqdm is None:
        return loader
    return tqdm(loader, desc=f"metrics {split}", total=len(loader), leave=False)


@torch.no_grad()
def evaluate_metrics(
    predictor,
    dataset_name,
    data_path,
    split,
    output_dir,
    batch_size=32,
    num_workers=0,
    eval_protocol="standard",
    online_obs_len=2,
    min_future_len=1,
    sliding_window=1,
):
    """Build evaluation data, run a restored model, and save metrics."""
    config = predictor.config
    model = predictor.model
    device = predictor.device
    model.eval()

    obs_len = int(config["data"]["obs_len"])
    pred_len = int(config["data"]["pred_len"])
    protocol = _resolve_protocol(
        name=eval_protocol,
        model_obs_len=obs_len,
        pred_len=pred_len,
        online_obs_len=online_obs_len,
        min_future_len=min_future_len,
        sliding_window=sliding_window,
    )
    dataset, dataset_config = _build_evaluation_dataset(
        training_dataset_config=config.get("datasets", {}).get("train"),
        requested_dataset_name=dataset_name,
        data_path=data_path,
        split=split,
        obs_len=obs_len,
        pred_len=pred_len,
        protocol=protocol,
        load_map=getattr(model, "map_preprocessor", None) is not None,
    )
    loader = _build_evaluation_loader(
        config=config,
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    trajectory_metrics = TrajectoryMetricsAccumulator()
    uncertainty_metrics = UncertaintyMetricsAccumulator(config["head"]["name"])
    num_batches = 0
    skipped_batches = 0

    for raw_batch in _progress(loader, split):
        num_batches += 1
        batch = _move_to_device(model.preprocess(raw_batch), device)
        model_output = batch["output"]
        target = model_output["target"]
        if target.numel() == 0:
            skipped_batches += 1
            continue

        raw_prediction = model(batch["input"])
        prediction = model.postprocess(raw_prediction, batch["input"])
        scene_layout = target.dim() == 4

        raw_prediction = _flatten_scene_tracks(raw_prediction, scene_layout)
        prediction = _flatten_scene_tracks(prediction, scene_layout)
        target = _flatten_scene_tracks(target, scene_layout)
        future_trajectory = _flatten_scene_tracks(
            model_output["future_traj"],
            scene_layout,
        )
        future_mask = model_output.get("mask", model_output.get("future_mask"))
        if future_mask is None:
            future_mask = torch.ones(
                model_output["target"].shape[:-1],
                dtype=torch.bool,
                device=device,
            )
        future_mask = _flatten_scene_tracks(future_mask, scene_layout)

        target_tracks = model_output.get("target_agent")
        target_tracks = _flatten_scene_tracks(target_tracks, scene_layout)
        if target_tracks is not None:
            target_tracks = target_tracks.to(device=device, dtype=torch.bool)
            if target_tracks.numel() != target.size(0):
                raise ValueError(
                    "target_agent mask length does not match the processed track count."
                )
            if not target_tracks.any():
                skipped_batches += 1
                continue

        prediction = _select_tracks(prediction, target_tracks)
        raw_prediction = _select_tracks(raw_prediction, target_tracks)
        target = _select_tracks(target, target_tracks)
        future_trajectory = _select_tracks(future_trajectory, target_tracks)
        future_mask = _select_tracks(future_mask, target_tracks)

        trajectory_metrics.update(prediction, future_trajectory, future_mask)
        uncertainty_metrics.update(raw_prediction, target, future_mask)

    if num_batches == 0 or skipped_batches == num_batches:
        raise ValueError(
            f"No valid future ground truth was found for {dataset_config['name']} "
            f"split {split!r}."
        )

    results = {
        "mode": "metrics",
        "checkpoint": predictor.checkpoint_path,
        "dataset": dataset_config["name"],
        "dataset_params": dataset_config["params"],
        "data_path": str(data_path),
        "split": split,
        "obs_len": obs_len,
        "sample_obs_len": protocol["sample_obs_len"],
        "pred_len": pred_len,
        "eval_protocol": protocol["name"],
        "allow_partial_future": protocol["allow_partial_future"],
        "min_future_len": protocol["min_future_len"],
        "future_policy": protocol["future_policy"],
        "requested_sliding_window": int(sliding_window),
        "effective_sliding_window": protocol["sliding_window"],
        "num_scene_samples": len(dataset),
        "num_batches": num_batches,
        "skipped_batches": skipped_batches,
        "target_agent_only": True,
        **trajectory_metrics.compute(),
        **uncertainty_metrics.compute(),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if results["calibration"] is not None:
        results["calibration_plot"] = uncertainty_metrics.save_plot(
            output_dir / "calibration_curve.png"
        )
    else:
        results["calibration_plot"] = None

    metrics_path = output_dir / "metrics.json"
    results["metrics_path"] = str(metrics_path)
    with metrics_path.open("w") as file:
        json.dump(results, file, indent=2)
    return results
