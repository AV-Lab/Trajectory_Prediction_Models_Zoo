#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from core.data.taggers import TrajectoryTagger
from core.evaluation.metrics import (
    TrajectoryMetricsAccumulator,
    UncertaintyMetricsAccumulator,
)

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


def _ground_truth(batch, pred_len, prediction_track_ids):
    """Build aligned future targets and masks from a loader batch.

    Args:
        batch (dict): Unified model-facing loader batch.
        pred_len (int): Maximum evaluated prediction horizon.
        prediction_track_ids (Sequence): Track IDs in prediction order.

    Returns:
        tuple: Future positions ``[N,T,2]``, Boolean mask ``[N,T]``, aligned
            canonical categories, and optional native classes.
    """
    objects = _prediction_objects(batch)
    object_track_ids = [obj.get("track_id") for obj in objects]
    prediction_track_ids = list(prediction_track_ids)
    if object_track_ids != prediction_track_ids:
        raise ValueError(
            "Prediction track IDs do not align with evaluator objects."
        )

    targets = torch.zeros(len(objects), pred_len, 2, dtype=torch.float32)
    masks = torch.zeros(len(objects), pred_len, dtype=torch.bool)
    categories = [str(obj["agent_class"]) for obj in objects]
    raw_classes = []
    for obj in objects:
        metadata = obj["metadata"]
        raw_class = None
        if metadata is not None and "raw_class" in metadata:
            raw_class = metadata["raw_class"]
        raw_classes.append(None if raw_class is None else str(raw_class))

    for index, obj in enumerate(objects):
        if not obj["target_agent"]:
            continue
        future = torch.as_tensor(obj["future_traj"], dtype=torch.float32)
        if future.ndim != 2 or future.size(-1) != 2:
            raise ValueError("future_traj must have shape [T, 2].")
        length = min(future.size(0), pred_len)
        targets[index, :length] = future[:length]
        masks[index, :length] = True
    return targets, masks, categories, raw_classes


def _motion_types(batch, target, mask, tagger, distance_unit):
    """Tag current + evaluated GT future, never history, predictions or padding."""
    labels = []
    for obj, future, valid in zip(_prediction_objects(batch), target, mask):
        label = "unclassified"
        center = (obj.get("current_state") or {}).get("center")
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

    Returns:
        tuple[dict, UncertaintyMetricsAccumulator]: Computed metrics and the
            uncertainty accumulator used to optionally render calibration.
    """
    trajectory_metrics = TrajectoryMetricsAccumulator()
    uncertainty_metrics = UncertaintyMetricsAccumulator(sample_fps=sample_fps)
    tagger = TrajectoryTagger()
    num_batches = 0

    for batch in _progress(dataloader):
        prediction = predictor.predict(batch)
        target, mask, categories, raw_classes = _ground_truth(
            batch,
            pred_len,
            prediction["track_ids"],
        )
        trajectory_metrics.update(
            prediction, target, mask, categories, raw_classes,
            motion_types=_motion_types(batch, target, mask, tagger, distance_unit),
        )
        uncertainty_metrics.update(
            prediction, target, mask, categories, raw_classes
        )
        num_batches += 1

    if num_batches == 0:
        raise ValueError("The evaluation dataloader produced no batches.")

    results = {
        "num_batches": num_batches,
        **trajectory_metrics.compute(),
        **uncertainty_metrics.compute(),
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
    if results["num_tracks"] == 0:
        raise ValueError("No valid future ground truth was found for evaluation.")
    return results, uncertainty_metrics
