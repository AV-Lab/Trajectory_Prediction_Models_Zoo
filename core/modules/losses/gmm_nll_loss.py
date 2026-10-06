#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from core.modules.losses.loss_utils import (
    bivariate_gaussian_log_prob,
    mask_from_output,
    target_from_output,
)


class GMMNLLLoss(nn.Module):
    """Trajectory-level Gaussian-mixture negative log likelihood."""

    def __init__(self, reduction):
        super().__init__()
        self.reduction = str(reduction)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured GMM likelihood parameters.

        Args:
            None.

        Returns:
            None.
        """
        return None

    def forward(self, prediction, output):
        if not isinstance(prediction, dict):
            raise ValueError("GMMNLLLoss expects a prediction dictionary.")
        required = {"mode_means", "mode_covariances", "mode_logits"}
        missing = sorted(required - set(prediction))
        if missing:
            raise ValueError(f"GMM prediction is missing keys: {missing}.")

        means = prediction["mode_means"]
        covariances = prediction["mode_covariances"]
        mode_logits = prediction["mode_logits"]
        target = target_from_output(output).to(
            device=means.device,
            dtype=means.dtype,
        )
        mask = mask_from_output(output)
        if mask is None:
            mask = torch.ones(
                target.shape[:-1],
                device=target.device,
                dtype=torch.bool,
            )
        else:
            mask = mask.to(device=target.device, dtype=torch.bool)

        if means.shape[:-3] != target.shape[:-2]:
            raise ValueError(
                "mode_means leading dimensions must match the target."
            )
        if means.shape[-2:] != target.shape[-2:]:
            raise ValueError(
                "mode_means and target must have matching [T,2] dimensions."
            )
        expected_covariance_shape = means.shape[:-1] + (2, 2)
        if covariances.shape != expected_covariance_shape:
            raise ValueError(
                "mode_covariances must have shape [...,K,T,2,2]."
            )
        if mode_logits.shape != means.shape[:-2]:
            raise ValueError("mode_logits must have shape [...,K].")
        if mask.shape != target.shape[:-1]:
            raise ValueError("mask must match target shape [...,T].")

        expanded_target = target.unsqueeze(-3)
        step_log_prob = bivariate_gaussian_log_prob(
            expanded_target,
            means,
            covariances,
        )
        step_log_prob = torch.where(
            mask.unsqueeze(-2),
            step_log_prob,
            torch.zeros_like(step_log_prob),
        )
        mode_log_prob = step_log_prob.sum(dim=-1)
        log_weights = torch.log_softmax(mode_logits, dim=-1)
        sample_nll = -torch.logsumexp(
            log_weights + mode_log_prob,
            dim=-1,
        )

        valid = mask.any(dim=-1)
        sample_nll = torch.where(
            valid,
            sample_nll,
            torch.zeros_like(sample_nll),
        )
        if self.reduction == "none":
            return sample_nll
        if self.reduction == "sum":
            return sample_nll.sum()
        if not valid.any():
            return sample_nll.sum() * 0.0
        return sample_nll.sum() / valid.sum().clamp_min(1)
