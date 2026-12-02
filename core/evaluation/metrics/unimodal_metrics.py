#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


HIT_THRESHOLDS = (0.5, 1.0)


def displacement_errors(trajectories, target):
    """Return pointwise Euclidean errors ``[N,K,T]``.

    Args:
        trajectories (Tensor): Predicted positions ``[N,K,T,2]``.
        target (Tensor): Ground-truth positions ``[N,T,2]``.

    Returns:
        Tensor: Pointwise Euclidean errors ``[N,K,T]``.
    """
    return torch.linalg.vector_norm(
        trajectories[..., :2] - target.unsqueeze(1), dim=-1
    )


def final_valid_indices(mask):
    """Return the final valid timestep for every ``[N,T]`` mask row."""
    time_indices = torch.arange(mask.size(-1), device=mask.device)
    return torch.where(
        mask,
        time_indices.unsqueeze(0),
        torch.zeros_like(mask, dtype=torch.long),
    ).max(dim=-1).values


def average_displacement_error(errors, mask, valid_lengths):
    """Return per-track, per-mode ADE ``[N,K]`` from errors ``[N,K,T]``."""
    total_error = (errors * mask.unsqueeze(1)).sum(dim=-1)
    return total_error / valid_lengths.clamp_min(1).unsqueeze(-1)


def final_displacement_error(errors, final_indices):
    """Return per-track, per-mode FDE ``[N,K]`` from errors ``[N,K,T]``."""
    indices = final_indices.view(-1, 1, 1).expand(-1, errors.size(1), 1)
    return errors.gather(dim=-1, index=indices).squeeze(-1)


def displacement_scores(trajectories, target, mask, valid_lengths, final_indices):
    """Compute ADE and FDE from one set of pointwise distances."""
    errors = displacement_errors(trajectories, target)
    return (
        average_displacement_error(errors, mask, valid_lengths),
        final_displacement_error(errors, final_indices),
    )


def hit_indicators(final_errors, thresholds=HIT_THRESHOLDS):
    """Mark valid GT trajectories whose selected FDE meets each threshold."""
    return final_errors.unsqueeze(-1) <= final_errors.new_tensor(thresholds)


def selected_mode_indices(probabilities, num_tracks, device):
    """Return highest-probability mode indices, or mode zero when unranked."""
    if probabilities is None:
        return torch.zeros(num_tracks, dtype=torch.long, device=device)
    return probabilities.argmax(dim=-1)


def select_modes(values_by_mode, mode_indices):
    """Select one mode-aligned value per track from a tensor ``[N,K]``."""
    rows = torch.arange(values_by_mode.size(0), device=values_by_mode.device)
    return values_by_mode[rows, mode_indices]


def selected_forecast_scores(ade_by_mode, fde_by_mode, probabilities):
    """Return ADE, FDE, and hits for the selected mode of each forecast."""
    if ade_by_mode.size(1) == 1:
        ade = ade_by_mode[:, 0]
        fde = fde_by_mode[:, 0]
    else:
        modes = selected_mode_indices(
            probabilities, ade_by_mode.size(0), ade_by_mode.device
        )
        ade = select_modes(ade_by_mode, modes)
        fde = select_modes(fde_by_mode, modes)
    return ade, fde, hit_indicators(fde)
