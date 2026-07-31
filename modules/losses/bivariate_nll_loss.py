#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn

from modules.losses.loss_utils import apply_masked_reduction, mask_from_output, target_from_output


class BivariateNLLLoss(nn.Module):
    """Robust bivariate Gaussian negative log-likelihood.

    The predicted Gaussian is mixed with a broad Gaussian sharing the same
    mean, following the TrajNet++ loss. Prediction channels remain
    ``[mu_x, mu_y, log_sx, log_sy, rho_raw]`` so existing heads and models keep
    their current tensor contract.
    """

    def __init__(
        self,
        eps,
        reduction,
        background_weight,
        background_std,
        density_floor,
        min_log_std,
        max_log_std,
    ):
        """Initialize the robust likelihood.

        Args:
            eps: Minimum positive density and correlation denominator.
            reduction: Masked reduction mode: ``mean``, ``sum``, or ``none``.
            background_weight: Weight assigned to the broad Gaussian.
            background_std: Broad Gaussian standard deviation in target units.
            density_floor: Additive density floor used before the logarithm.
            min_log_std: Minimum predicted log-standard-deviation.
            max_log_std: Maximum predicted log-standard-deviation.

        Returns:
            None.
        """
        super().__init__()
        self.eps = float(eps)
        self.reduction = str(reduction)
        self.background_weight = float(background_weight)
        self.background_std = float(background_std)
        self.density_floor = float(density_floor)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        self._validate_parameters()

    def _validate_parameters(self):
        """Validate the configured likelihood parameters.

        Args:
            None.

        Returns:
            None.

        Raises:
            ValueError: If any parameter is outside its valid range.
        """
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")
        if self.background_std <= 0.0:
            raise ValueError("background_std must be positive.")
        if self.background_weight < 0.0:
            raise ValueError("background_weight must be non-negative.")
        if self.density_floor < 0.0:
            raise ValueError("density_floor must be non-negative.")
        if self.background_weight + self.density_floor >= 1.0:
            raise ValueError(
                "background_weight + density_floor must be less than one."
            )
        if self.min_log_std > self.max_log_std:
            raise ValueError("min_log_std must not exceed max_log_std.")

    def _gaussian_density(
        self,
        target,
        mean_x,
        mean_y,
        std_x,
        std_y,
        correlation,
    ):
        """Evaluate a bivariate Gaussian density.

        Args:
            target: Target coordinates shaped ``[..., 2]``.
            mean_x: Gaussian x means shaped ``[...]``.
            mean_y: Gaussian y means shaped ``[...]``.
            std_x: Positive x standard deviations shaped ``[...]``.
            std_y: Positive y standard deviations shaped ``[...]``.
            correlation: Correlation coefficients shaped ``[...]``.

        Returns:
            Probability densities shaped ``[...]``.
        """
        difference_x = (target[..., 0] - mean_x) / std_x
        difference_y = (target[..., 1] - mean_y) / std_y
        correlation_term = (1.0 - correlation.square()).clamp_min(
            self.eps
        )
        exponent = (
            difference_x.square()
            + difference_y.square()
            - 2.0 * correlation * difference_x * difference_y
        ) / (2.0 * correlation_term)
        denominator = (
            2.0
            * math.pi
            * std_x
            * std_y
            * torch.sqrt(correlation_term)
        )
        return torch.exp(-exponent) / denominator

    def forward(self, pred, output):
        """Calculate masked robust bivariate NLL.

        Args:
            pred: Parameters shaped ``[..., 5]`` as
                ``[mu_x, mu_y, log_sx, log_sy, rho_raw]``.
            output: Target tensor ``[..., 2]`` or output dictionary containing
                ``target`` and an optional boolean ``mask``.

        Returns:
            Reduced loss scalar, or an unreduced tensor when configured with
            ``reduction="none"``.
        """
        target = target_from_output(output)
        mask = mask_from_output(output)

        mu_x = pred[..., 0]
        mu_y = pred[..., 1]
        log_sx = pred[..., 2].clamp(
            self.min_log_std,
            self.max_log_std,
        )
        log_sy = pred[..., 3].clamp(
            self.min_log_std,
            self.max_log_std,
        )
        rho = torch.tanh(pred[..., 4]).clamp(
            min=-1.0 + self.eps,
            max=1.0 - self.eps,
        )
        sx = torch.exp(log_sx)
        sy = torch.exp(log_sy)

        predicted_density = self._gaussian_density(
            target,
            mu_x,
            mu_y,
            sx,
            sy,
            rho,
        )
        background_scale = torch.full_like(sx, self.background_std)
        background_density = self._gaussian_density(
            target,
            mu_x,
            mu_y,
            background_scale,
            background_scale,
            torch.zeros_like(rho),
        )
        predicted_weight = (
            1.0 - self.density_floor - self.background_weight
        )
        density = (
            self.density_floor
            + self.background_weight * background_density
            + predicted_weight * predicted_density
        )
        loss = -torch.log(density.clamp_min(self.eps))

        return apply_masked_reduction(loss, mask=mask, reduction=self.reduction)
