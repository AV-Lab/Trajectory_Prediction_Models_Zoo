#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from evaluation.metrics import (
    TrajectoryMetricsAccumulator,
    UncertaintyMetricsAccumulator,
)

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def _ground_truth(batch, pred_len):
    """Build aligned future targets and masks from a loader batch.

    Args:
        batch (dict): Unified model-facing loader batch.
        pred_len (int): Maximum evaluated prediction horizon.

    Returns:
        tuple[Tensor, Tensor]: Future positions ``[N,T,2]`` and their Boolean
            validity mask ``[N,T]``.
    """
    objects = batch["objects"]
    targets = torch.zeros(len(objects), pred_len, 2, dtype=torch.float32)
    masks = torch.zeros(len(objects), pred_len, dtype=torch.bool)

    for index, obj in enumerate(objects):
        if not obj["target_agent"]:
            continue
        future = torch.as_tensor(obj["future_traj"], dtype=torch.float32)
        if future.ndim != 2 or future.size(-1) != 2:
            raise ValueError("future_traj must have shape [T, 2].")
        length = min(future.size(0), pred_len)
        targets[index, :length] = future[:length]
        masks[index, :length] = True
    return targets, masks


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
def evaluate_metrics(predictor, dataloader, pred_len):
    """Evaluate trajectory accuracy and optional predictive uncertainty.

    Args:
        predictor (Predictor): Reconstructed prediction interface.
        dataloader: Iterable yielding the model's registered batch contract.
        pred_len (int): Maximum evaluated prediction horizon.

    Returns:
        tuple[dict, UncertaintyMetricsAccumulator]: Computed metrics and the
            uncertainty accumulator used to optionally render calibration.
    """
    trajectory_metrics = TrajectoryMetricsAccumulator()
    uncertainty_metrics = UncertaintyMetricsAccumulator()
    num_batches = 0

    for batch in _progress(dataloader):
        prediction = predictor.predict(batch)
        target, mask = _ground_truth(batch, pred_len)
        trajectory_metrics.update(prediction, target, mask)
        uncertainty_metrics.update(prediction, target, mask)
        num_batches += 1

    if num_batches == 0:
        raise ValueError("The evaluation dataloader produced no batches.")

    results = {
        "num_batches": num_batches,
        **trajectory_metrics.compute(),
        **uncertainty_metrics.compute(),
    }
    if results["num_tracks"] == 0:
        raise ValueError("No valid future ground truth was found for evaluation.")
    return results, uncertainty_metrics
