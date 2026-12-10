#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from time import perf_counter

import torch

from core.data.taggers import TrajectoryTagger
from core.evaluation.accumulators import (
    TrajectoryMetricsAccumulator,
    UncertaintyEstimationAccumulator,
)
from core.evaluation.metrics import UncertaintyMetricsAccumulator

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def _prediction_objects(batch):
    """Return prediction-aligned objects from track or scene batches."""
    objects = batch["objects"]
    layout = batch.get("layout")
    if layout == "track":
        return list(objects)
    if layout == "scene":
        return [
            obj
            for scene_objects in objects
            for obj in scene_objects
            if bool(obj["use_as_past"])
        ]
    raise ValueError(f"Unsupported evaluation batch layout: {layout!r}.")


def _scored_forecast_keys(batch, targets, mask):
    """Identify score rows by input scenario and frame, and matched GT track."""
    scenes = zip(batch["scenario_ids"], batch["scene_ids"], strict=True)
    if batch["layout"] == "scene":
        scenes = (
            scene_key
            for scene_key, objects in zip(scenes, batch["objects"], strict=True)
            for obj in objects
            if obj["use_as_past"]
        )
    return [
        (*scene_key, target["track_id"])
        for scene_key, target, valid in zip(scenes, targets, mask.any(dim=-1).tolist(), strict=True)
        if valid
    ]


def _ground_truth(objects, pred_len):
    """Build target tensors and labels from GT objects in forecast order."""
    targets = torch.zeros(len(objects), pred_len, 2, dtype=torch.float32)
    masks = torch.zeros(len(objects), pred_len, dtype=torch.bool)
    categories = [None] * len(objects)
    raw_classes = [None] * len(objects)

    for index, obj in enumerate(objects):
        if obj is None:
            continue
        categories[index] = str(obj["agent_class"])
        raw_class = (obj["metadata"] or {}).get("raw_class")
        if raw_class is not None:
            raw_classes[index] = str(raw_class)
        if not obj["target_agent"]:
            continue
        future = torch.as_tensor(obj["future_traj"], dtype=torch.float32)
        if future.ndim != 2 or future.size(-1) != 2:
            raise ValueError("future_traj must have shape [T, 2].")
        length = min(future.size(0), pred_len)
        targets[index, :length] = future[:length]
        masks[index, :length] = True
    return targets, masks, categories, raw_classes


def _motion_types(objects, target, mask, tagger, distance_unit):
    """Tag current + evaluated GT future, never history, predictions or padding."""
    labels = []
    for obj, future, valid in zip(objects, target, mask):
        label = "unclassified"
        center = ((obj or {}).get("current_state") or {}).get("center")
        if distance_unit == "meters" and center is not None and valid.any():
            points = [center[:2], *future[valid].tolist()]
            if len(points) >= tagger.min_points:
                label = tagger.tag_trajectory(points)
        labels.append(label)
    return labels


def _progress(dataloader):
    """Wrap a dataloader with a progress bar when tqdm is installed."""
    if tqdm is None:
        return dataloader
    try:
        total = len(dataloader)
    except TypeError:
        total = None
    return tqdm(dataloader, desc="metrics", total=total, leave=False)


@torch.no_grad()
def evaluate_metrics(
    predictor, dataloader, pred_len, sample_fps=None, distance_unit="meters",
    *, include_forecast_scores=False, include_forecast_keys=False, target_resolver=None,
    allow_empty=False,
):
    """Evaluate trajectory accuracy and optional predictive uncertainty.

    Args:
        predictor (Predictor): Reconstructed prediction interface.
        dataloader: Iterable yielding the model's registered batch contract.
        pred_len (int): Maximum evaluated prediction horizon.
        sample_fps (float or None): Dataset sampling frequency used to locate
            the one-second prediction. When omitted, one-second calibration is
            not computed.
        distance_unit (str): Only metre-space trajectories receive motion tags.
        include_forecast_scores (bool): Include per-forecast scores for export.
        include_forecast_keys (bool): Include scenario, scene, and matched GT IDs
            for the exported score rows.
        target_resolver (callable or None): Resolve each model-facing object to
            its matched GT object, or None to leave that forecast unscored.
        allow_empty (bool): Return zero-track metrics when no targets are scored.

    Returns:
        tuple[dict, UncertaintyMetricsAccumulator]: Computed metrics and the
            uncertainty accumulator used to optionally render calibration.
    """
    trajectory_metrics = TrajectoryMetricsAccumulator()
    uncertainty_metrics = UncertaintyMetricsAccumulator(sample_fps=sample_fps)
    uncertainty_estimation = UncertaintyEstimationAccumulator()
    forecast_keys = []
    tagger = TrajectoryTagger()
    num_batches = 0
    predictor_runtime = 0.0
    device = torch.device(getattr(predictor, "device", None) or "cpu")

    for batch in _progress(dataloader):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        prediction = predictor.predict(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        predictor_runtime += perf_counter() - start
        objects = _prediction_objects(batch)
        if [obj.get("track_id") for obj in objects] != list(prediction["track_ids"]):
            raise ValueError("Prediction track IDs do not align with evaluator objects.")
        if target_resolver is not None:
            objects = [target_resolver(obj) for obj in objects]
        target, mask, categories, raw_classes = _ground_truth(objects, pred_len)
        trajectory_metrics.update(
            prediction, target, mask, categories, raw_classes,
            motion_types=_motion_types(objects, target, mask, tagger, distance_unit),
        )
        uncertainty_metrics.update(
            prediction, target, mask, categories, raw_classes
        )
        recorded_scores = uncertainty_estimation.update(prediction, target, mask)
        if include_forecast_scores and include_forecast_keys and recorded_scores:
            forecast_keys.extend(_scored_forecast_keys(batch, objects, mask))
        num_batches += 1

    if num_batches == 0 and not allow_empty:
        raise ValueError("The evaluation dataloader produced no batches.")

    results = {
        "num_batches": num_batches,
        "predictor_runtime_seconds": predictor_runtime,
        **trajectory_metrics.compute(),
        **uncertainty_metrics.compute(),
        **uncertainty_estimation.compute(include_forecast_scores=include_forecast_scores),
        "by_motion_type": trajectory_metrics.compute_by_motion_type(),
        "motion_tagging": {
            "enabled": distance_unit == "meters",
            "distance_unit": distance_unit,
            "input": "current_position+evaluated_ground_truth_future",
            "thresholds": {key: getattr(tagger, key) for key in tagger._DEFAULT_THRESHOLDS},
            "unclassified": "Non-metric coordinates, missing current position, or too few valid points.",
            "partial_futures": "Only available points within the evaluated horizon; padding excluded.",
        },
    }
    if include_forecast_keys and "forecast_scores" in results:
        results["forecast_score_keys"] = forecast_keys
    trajectory_categories = trajectory_metrics.compute_by_category()
    uncertainty_categories = uncertainty_metrics.compute_by_category()
    results["by_category"] = {
        category: {
            **trajectory_categories.get(category, {}),
            **uncertainty_categories.get(category, {}),
        }
        for category in sorted(
            set(trajectory_categories) | set(uncertainty_categories)
        )
    }
    trajectory_raw_classes = trajectory_metrics.compute_by_raw_class()
    uncertainty_raw_classes = uncertainty_metrics.compute_by_raw_class()
    results["by_raw_class"] = {
        raw_class: {
            **trajectory_raw_classes.get(raw_class, {}),
            **uncertainty_raw_classes.get(raw_class, {}),
        }
        for raw_class in sorted(
            set(trajectory_raw_classes) | set(uncertainty_raw_classes)
        )
    }
    if results["num_tracks"] == 0 and not allow_empty:
        raise ValueError("No valid future ground truth was found for evaluation.")
    return results, uncertainty_metrics
