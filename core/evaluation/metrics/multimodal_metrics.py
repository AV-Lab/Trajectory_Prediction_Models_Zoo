#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .unimodal_metrics import (
    displacement_scores,
    final_valid_indices,
    select_modes,
    selected_forecast_scores,
)


def best_mode_errors(ade_by_mode, fde_by_mode, valid_lengths, probabilities, scene_joint):
    """Select one best-FDE mode and compute its errors for each track."""
    if ade_by_mode.size(1) <= 1:
        return None
    if scene_joint:
        modes = fde_by_mode.sum(dim=0).argmin().expand(fde_by_mode.size(0))
    else:
        modes = fde_by_mode.argmin(dim=-1)
    ade = select_modes(ade_by_mode, modes)
    fde = select_modes(fde_by_mode, modes)
    errors = {
        "min_ade": ade * valid_lengths if scene_joint else ade,
        "min_fde": fde,
        "valid_lengths": valid_lengths if scene_joint else None,
        "brier_min_ade": None,
        "brier_min_fde": None,
    }
    if probabilities is not None:
        penalty = (1.0 - select_modes(probabilities, modes)).square()
        errors["brier_min_ade"] = ade + penalty
        errors["brier_min_fde"] = fde + penalty
    return errors


def trajectory_batch_metrics(
    trajectories, probabilities, deterministic, target, mask, scene_joint,
):
    """Score a batch of forecasts for both trajectory metric sets."""
    valid_lengths = mask.sum(dim=-1)
    final_indices = final_valid_indices(mask)
    multimodal = None

    if deterministic is None or trajectories.size(1) > 1:
        ade, fde = displacement_scores(
            trajectories, target, mask, valid_lengths, final_indices
        )
        multimodal = best_mode_errors(
            ade, fde, valid_lengths, probabilities, scene_joint
        )
    if deterministic is not None:
        ade, fde = displacement_scores(
            deterministic.unsqueeze(1), target, mask, valid_lengths, final_indices
        )

    return selected_forecast_scores(ade, fde, probabilities), multimodal
