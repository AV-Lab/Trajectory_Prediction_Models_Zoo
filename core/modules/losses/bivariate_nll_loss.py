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


class BivariateNLLLoss(nn.Module):
    """Bivariate Gaussian negative log-likelihood computed in log space.

    Prediction channels are ``[mu_x, mu_y, log_var_x, log_var_y, rho]``.
    Variance and correlation bounds are applied by the bivariate prediction
    head.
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
        """Calculate masked bivariate Gaussian NLL.

        Args:
            pred: Parameters shaped ``[..., 5]`` as
                ``[mu_x, mu_y, log_var_x, log_var_y, rho]``.
            output: Target tensor ``[..., 2]`` or output dictionary containing
                ``target`` and an optional boolean ``mask``.

        Returns:
            Reduced loss scalar, or an unreduced tensor when configured with
            ``reduction="none"``.
        """
        target = target_from_output(output)
        mask = mask_from_output(output)

        difference_x = target[..., 0] - pred[..., 0]
        difference_y = target[..., 1] - pred[..., 1]
        log_variance_x = pred[..., 2]
        log_variance_y = pred[..., 3]
        correlation = pred[..., 4]
        correlation_term = 1.0 - correlation.square()

        normalized_error = (
            difference_x.square() * torch.exp(-log_variance_x)
            + difference_y.square() * torch.exp(-log_variance_y)
            - 2.0
            * correlation
            * difference_x
            * difference_y
            * torch.exp(-0.5 * (log_variance_x + log_variance_y))
        ) / correlation_term

        predicted_nll = 0.5 * (
            log_variance_x
            + log_variance_y
            + torch.log1p(-correlation.square())
            + normalized_error
            + 2.0 * math.log(2.0 * math.pi)
        )
        if self.background_weight == 0.0 and self.density_floor == 0.0:
            loss = predicted_nll
        else:
            background_variance = self.background_std ** 2
            background_nll = 0.5 * (
                2.0 * math.log(background_variance)
                + (
                    difference_x.square() + difference_y.square()
                ) / background_variance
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
