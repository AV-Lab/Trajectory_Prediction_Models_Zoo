#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path

import torch

from evaluation.metrics import (
    TrajectoryMetricsAccumulator,
    UncertaintyMetricsAccumulator,
)
from training.registry import build_component, resolve_component_config

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def _resolve_protocol(
    name,
    model_obs_len,
    pred_len,
    online_obs_len,
    min_future_len,
    sliding_window,
    minimum_observations=2,
):
    name = str(name or "standard").lower()
    if name not in {"standard", "online"}:
        raise ValueError("eval_protocol must be either 'standard' or 'online'.")

    min_future_len = int(min_future_len)
    if not 1 <= min_future_len <= pred_len:
        raise ValueError("min_future_len must be between 1 and pred_len.")

    if name == "online":
        sample_obs_len = int(online_obs_len)
        minimum_observations = int(minimum_observations)
        if not minimum_observations <= sample_obs_len <= model_obs_len:
            raise ValueError(
                "online_obs_len must be between the model's minimum observation "
                f"length ({minimum_observations}) and model obs_len ({model_obs_len})."
            )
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
    base_dataset_config,
    obs_len,
    pred_len,
    protocol,
    load_map,
    sample_fraction,
):
    if not isinstance(base_dataset_config, dict) or not base_dataset_config.get("name"):
        raise ValueError("Evaluation config does not contain a resolved dataset.")

    params = dict(base_dataset_config.get("params", {}))
    params.update({
        "obs_len": obs_len,
        "pred_len": pred_len,
        "sample_obs_len": protocol["sample_obs_len"],
        "allow_partial_future": protocol["allow_partial_future"],
        "min_future_len": protocol["min_future_len"],
        "sliding_window": protocol["sliding_window"],
    })
    if "load_map" in params:
        params["load_map"] = load_map
    if "sample_fraction" in params:
        params["sample_fraction"] = float(sample_fraction)
    params.pop("scenario_ids", None)
    params.pop("max_scenarios", None)

    dataset_config = resolve_component_config(
        "dataset",
        {"name": base_dataset_config["name"], "params": params},
    )
    dataset = build_component("dataset", dataset_config)
    if getattr(dataset, "has_future", True) is False:
        raise ValueError(
            f"The {dataset_config['name']} split {params.get('split')!r} does not "
            "contain future ground truth."
        )
    return dataset, dataset_config


def _build_evaluation_loader(dataloader_config, dataset, batch_size, num_workers):
    loader_cfg = {
        "name": dataloader_config["name"],
        "params": dict(dataloader_config.get("params", {})),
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


def _object_observation(obj):
    past = torch.as_tensor(obj.get("past_traj", []), dtype=torch.float32)
    if past.numel() == 0:
        past = torch.empty(0, 2, dtype=torch.float32)
    current_state = obj.get("current_state")
    if current_state is not None:
        current = torch.as_tensor(current_state["center"], dtype=torch.float32)
        past = torch.cat([past, current.unsqueeze(0)], dim=0)
    if past.dim() != 2 or past.size(-1) != 2:
        raise ValueError("Observed trajectory must have shape [T, 2].")
    return past


def _object_target(obj, pred_len):
    future = torch.as_tensor(obj.get("future_traj", []), dtype=torch.float32)
    if future.numel() == 0:
        future = torch.empty(0, 2, dtype=torch.float32)
    if future.dim() != 2 or future.size(-1) != 2:
        raise ValueError("Future trajectory must have shape [T, 2].")

    future = future[:pred_len]
    target = torch.zeros(pred_len, 2, dtype=torch.float32)
    mask = torch.zeros(pred_len, dtype=torch.bool)
    if future.size(0):
        target[:future.size(0)] = future
        mask[:future.size(0)] = True
    return target, mask


def _select_prediction_tracks(prediction, track_mask, scene_prediction=False):
    selected = {}
    for key, value in prediction.items():
        if value is None:
            selected[key] = None
            continue
        if scene_prediction:
            if value.size(0) != 1:
                raise ValueError("Scene predict() must return one scene per call.")
            value = value.squeeze(0)
        selected[key] = value[track_mask]
    return selected


def _evaluate_track_batch(
    predictor,
    raw_batch,
    pred_len,
    minimum_observations,
    trajectory_metrics,
    uncertainty_metrics,
):
    trajectories = []
    targets = []
    masks = []
    for obj in raw_batch.get("objects", []):
        if not bool(obj.get("use_as_past", True)):
            continue
        if not bool(obj.get("target_agent", True)):
            continue
        observation = _object_observation(obj)
        target, mask = _object_target(obj, pred_len)
        if observation.size(0) < minimum_observations or not mask.any():
            continue
        trajectories.append(observation)
        targets.append(target)
        masks.append(mask)

    if not trajectories:
        return False

    prediction = predictor.predict(trajectories)
    target = torch.stack(targets)
    mask = torch.stack(masks)
    trajectory_metrics.update(prediction, target, mask)
    uncertainty_metrics.update(prediction, target, mask)
    return True


def _evaluate_scene_batch(
    predictor,
    raw_batch,
    pred_len,
    minimum_observations,
    trajectory_metrics,
    uncertainty_metrics,
):
    updated = False
    samples = raw_batch.get("samples", [])
    selected_scenes = raw_batch.get("objects", [])
    for sample_index, sample in enumerate(samples):
        selected_objects = (
            selected_scenes[sample_index]
            if sample_index < len(selected_scenes)
            else []
        )
        targets = []
        masks = []
        target_tracks = []
        for obj in selected_objects:
            observation = _object_observation(obj)
            target, mask = _object_target(obj, pred_len)
            targets.append(target)
            masks.append(mask)
            target_tracks.append(
                bool(
                    obj.get(
                        "evaluation_target_agent",
                        obj.get("target_agent", True),
                    )
                )
                and observation.size(0) >= minimum_observations
                and bool(mask.any())
            )

        if not target_tracks or not any(target_tracks):
            continue

        selected_sample = dict(sample)
        selected_sample["objects"] = selected_objects
        prediction = predictor.predict(selected_sample)
        track_mask = torch.tensor(
            target_tracks,
            dtype=torch.bool,
            device=prediction["trajectories"].device,
        )
        prediction = _select_prediction_tracks(
            prediction, track_mask, scene_prediction=True
        )
        target = torch.stack(targets)[target_tracks]
        mask = torch.stack(masks)[target_tracks]
        trajectory_metrics.update(prediction, target, mask)
        uncertainty_metrics.update(prediction, target, mask)
        updated = True
    return updated


def _progress(loader, split):
    if tqdm is None:
        return loader
    return tqdm(loader, desc=f"metrics {split}", total=len(loader), leave=False)


@torch.no_grad()
def evaluate_metrics(
    predictor,
    evaluation_config,
    output_dir,
    batch_size=32,
    num_workers=0,
    eval_protocol="standard",
    online_obs_len=2,
    min_future_len=1,
    sliding_window=1,
    sample_fraction=1.0,
):
    """Build configured evaluation data, run the model, and save metrics."""
    model = predictor.model
    model.eval()

    obs_len = int(evaluation_config["obs_len"])
    pred_len = int(evaluation_config["pred_len"])
    base_dataset_config = evaluation_config["dataset"]
    split = base_dataset_config["params"]["split"]
    protocol = _resolve_protocol(
        name=eval_protocol,
        model_obs_len=obs_len,
        pred_len=pred_len,
        online_obs_len=online_obs_len,
        min_future_len=min_future_len,
        sliding_window=sliding_window,
        minimum_observations=getattr(model, "minimum_observations", 2),
    )
    dataset, dataset_config = _build_evaluation_dataset(
        base_dataset_config=base_dataset_config,
        obs_len=obs_len,
        pred_len=pred_len,
        protocol=protocol,
        load_map=getattr(model, "map_preprocessor", None) is not None,
        sample_fraction=sample_fraction,
    )
    loader = _build_evaluation_loader(
        dataloader_config=evaluation_config["dataloader"],
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    scene_joint = bool(
        getattr(model, "scene_joint_evaluation", False)
    )
    trajectory_metrics = TrajectoryMetricsAccumulator(
        scene_joint=scene_joint,
    )
    uncertainty_metrics = UncertaintyMetricsAccumulator()
    num_batches = 0
    skipped_batches = 0

    for raw_batch in _progress(loader, split):
        num_batches += 1
        evaluator = (
            _evaluate_scene_batch
            if raw_batch.get("layout") == "scene"
            else _evaluate_track_batch
        )
        updated = evaluator(
            predictor=predictor,
            raw_batch=raw_batch,
            pred_len=pred_len,
            minimum_observations=getattr(model, "minimum_observations", 2),
            trajectory_metrics=trajectory_metrics,
            uncertainty_metrics=uncertainty_metrics,
        )
        if not updated:
            skipped_batches += 1

    if num_batches == 0 or skipped_batches == num_batches:
        raise ValueError(
            f"No valid future ground truth was found for {dataset_config['name']} "
            f"split {split!r}."
        )

    results = {
        "mode": "metrics",
        "model": evaluation_config["model"]["name"],
        "model_params": evaluation_config["model"].get("params", {}),
        "model_source": evaluation_config["model_source"],
        "output_representation": evaluation_config["output_representation"],
        "checkpoint": evaluation_config.get("checkpoint"),
        "dataset": dataset_config["name"],
        "dataset_params": dataset_config["params"],
        "data_path": str(dataset_config["params"]["root"]),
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
        "multimodal_selection": (
            "scene_joint" if scene_joint else "per_track"
        ),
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
