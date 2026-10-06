#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch
import torch.nn as nn

from core.modules.losses.loss_utils import (
    apply_masked_reduction,
    mask_from_output,
    target_from_output,
)


class NLLLoss(nn.Module):
    """Diagonal Gaussian negative log-likelihood computed in log space.

    Prediction channels are ``[mu_x, mu_y, log_var_x, log_var_y]``. Variance
    bounds are applied by the Gaussian prediction head.
    """

    def __init__(
        self,
        reduction,
        background_weight,
        background_std,
        density_floor,
    ):
        """Initialize the loss.

        Args:
            reduction: Masked reduction mode: ``mean``, ``sum``, or ``none``.
            background_weight: Optional weight of a broad Gaussian component.
            background_std: Standard deviation of the broad component.
            density_floor: Optional constant-density mixture weight.

        Returns:
            None.
        """
        super().__init__()
        self.reduction = str(reduction)
        self.background_weight = float(background_weight)
        self.background_std = float(background_std)
        self.density_floor = float(density_floor)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate the configured reduction mode."""
        if self.reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be mean, sum, or none.")
        if self.background_weight < 0.0:
            raise ValueError("background_weight must be non-negative.")
        if self.background_std <= 0.0:
            raise ValueError("background_std must be positive.")
        if self.density_floor < 0.0:
            raise ValueError("density_floor must be non-negative.")
        if self.background_weight + self.density_floor >= 1.0:
            raise ValueError(
                "background_weight + density_floor must be less than one."
            )

    def forward(self, pred, output):
        """Calculate masked diagonal Gaussian NLL.

        Args:
            pred: Parameters shaped ``[..., 4]`` as
                ``[mu_x, mu_y, log_var_x, log_var_y]``.
            output: Target tensor ``[..., 2]`` or output dictionary containing
                ``target`` and an optional boolean ``mask``.

        Returns:
            Reduced loss scalar, or an unreduced tensor when configured with
            ``reduction="none"``.
        """
        target = target_from_output(output)
        mask = mask_from_output(output)
        mean = pred[..., :2]
        log_variance = pred[..., 2:]
        squared_error = (target - mean).square()
        predicted_nll = 0.5 * (
            log_variance.sum(dim=-1)
            + (squared_error * torch.exp(-log_variance)).sum(dim=-1)
            + 2.0 * math.log(2.0 * math.pi)
        )
        if self.background_weight == 0.0 and self.density_floor == 0.0:
            loss = predicted_nll
        else:
            background_variance = self.background_std ** 2
            background_nll = 0.5 * (
                2.0 * math.log(background_variance)
                + squared_error.sum(dim=-1) / background_variance
                + 2.0 * math.log(2.0 * math.pi)
            )
            predicted_weight = 1.0 - (
                self.background_weight + self.density_floor
            )
            components = [predicted_nll.new_full((), math.log(predicted_weight)) - predicted_nll]
            if self.background_weight > 0.0:
                components.append(
                    background_nll.new_full((), math.log(self.background_weight))
                    - background_nll
                )
            if self.density_floor > 0.0:
                components.append(
                    predicted_nll.new_full((), math.log(self.density_floor))
                    .expand_as(predicted_nll)
                )
            loss = -torch.logsumexp(torch.stack(components, dim=0), dim=0)
        return apply_masked_reduction(loss, mask=mask, reduction=self.reduction)
