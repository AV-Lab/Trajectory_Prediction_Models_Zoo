#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


PREDICTION_KEYS = {"trajectories", "probabilities", "covariances"}


def make_prediction(trajectories, probabilities=None, covariances=None):
    """Build the canonical public trajectory-prediction dictionary."""
    prediction = {
        "trajectories": trajectories,
        "probabilities": probabilities,
        "covariances": covariances,
    }
    if probabilities is None:
        num_modes = trajectories.size(-3)
        prediction["probabilities"] = torch.full(
            trajectories.shape[:-2],
            1.0 / num_modes,
            device=trajectories.device,
            dtype=trajectories.dtype,
        )
    validate_prediction(prediction)
    return prediction


def validate_prediction(prediction):
    """Validate the canonical public prediction contract and return it."""
    if not isinstance(prediction, dict):
        raise TypeError("Prediction must be a dictionary.")
    if set(prediction) != PREDICTION_KEYS:
        raise ValueError(
            "Prediction must contain exactly trajectories, probabilities, "
            "and covariances."
        )

    trajectories = prediction["trajectories"]
    probabilities = prediction["probabilities"]
    covariances = prediction["covariances"]
    if not isinstance(trajectories, torch.Tensor) or trajectories.dim() < 4:
        raise ValueError("trajectories must have shape [..., K, T, D].")
    if trajectories.size(-3) < 1 or trajectories.size(-2) < 1:
        raise ValueError("Prediction must contain at least one mode and timestep.")
    if not isinstance(probabilities, torch.Tensor):
        raise TypeError("probabilities must be a tensor.")
    if probabilities.shape != trajectories.shape[:-2]:
        raise ValueError("probabilities must have shape [..., K].")
    if probabilities.device != trajectories.device:
        raise ValueError("probabilities and trajectories must share a device.")
    if (probabilities < 0).any() or not torch.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite and nonnegative.")
    expected_sum = torch.ones_like(probabilities.sum(dim=-1))
    if not torch.allclose(probabilities.sum(dim=-1), expected_sum):
        raise ValueError("probabilities must sum to one across modes.")

    if covariances is not None:
        if not isinstance(covariances, torch.Tensor):
            raise TypeError("covariances must be a tensor or None.")
        expected_shape = (*trajectories.shape, trajectories.size(-1))
        if covariances.shape != expected_shape:
            raise ValueError("covariances must have shape [..., K, T, D, D].")
        if covariances.device != trajectories.device:
            raise ValueError("covariances and trajectories must share a device.")
    return prediction


def prediction_from_single_mode_output(output):
    """Convert absolute point/Gaussian head output to the public contract."""
    if not isinstance(output, torch.Tensor) or output.size(-1) not in {2, 4, 5}:
        raise ValueError("Single-mode output must end in 2, 4, or 5 channels.")

    trajectories = output[..., :2].unsqueeze(-3)
    covariances = None
    if output.size(-1) == 4:
        variance = torch.exp(output[..., 2:4].clamp(min=-20.0, max=20.0))
        step_covariance = torch.diag_embed(variance)
        covariances = torch.cumsum(step_covariance, dim=-3).unsqueeze(-4)
    elif output.size(-1) == 5:
        scale_x = torch.exp(output[..., 2].clamp(min=-20.0, max=20.0))
        scale_y = torch.exp(output[..., 3].clamp(min=-20.0, max=20.0))
        correlation = torch.tanh(output[..., 4])
        step_covariance = torch.stack([
            scale_x.square(),
            correlation * scale_x * scale_y,
            correlation * scale_x * scale_y,
            scale_y.square(),
        ], dim=-1).reshape(*output.shape[:-1], 2, 2)
        covariances = torch.cumsum(step_covariance, dim=-3).unsqueeze(-4)

    return make_prediction(trajectories, covariances=covariances)
