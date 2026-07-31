#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn

from modules.losses.loss_utils import apply_masked_reduction, mask_from_output, target_from_output


class NLLLoss(nn.Module):
    """Robust diagonal Gaussian negative log-likelihood.

    The predicted diagonal Gaussian is mixed with a broad diagonal Gaussian
    sharing the same mean. Prediction channels remain
    ``[mu_x, mu_y, log_var_x, log_var_y]``.
    """

    def __init__(
        self,
        eps,
        reduction,
        background_weight,
        background_std,
        density_floor,
        min_log_var,
        max_log_var,
    ):
        """Initialize the robust likelihood.

        Args:
            eps: Minimum positive density used before the logarithm.
            reduction: Masked reduction mode: ``mean``, ``sum``, or ``none``.
            background_weight: Weight assigned to the broad Gaussian.
            background_std: Broad Gaussian standard deviation in target units.
            density_floor: Additive density floor used before the logarithm.
            min_log_var: Minimum predicted log-variance.
            max_log_var: Maximum predicted log-variance.

        Returns:
            None.
        """
        super().__init__()
        self.eps = float(eps)
        self.reduction = str(reduction)
        self.background_weight = float(background_weight)
        self.background_std = float(background_std)
        self.density_floor = float(density_floor)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)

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
        if self.min_log_var > self.max_log_var:
            raise ValueError("min_log_var must not exceed max_log_var.")

    def _gaussian_density(self, target, mean, variance):
        """Evaluate a diagonal bivariate Gaussian density.

        Args:
            target: Target coordinates shaped ``[..., 2]``.
            mean: Gaussian means shaped ``[..., 2]``.
            variance: Positive diagonal variances shaped ``[..., 2]``.

        Returns:
            Probability densities shaped ``[...]``.
        """
        difference = target - mean
        exponent = -0.5 * (difference.square() / variance).sum(dim=-1)
        denominator = (
            2.0
            * math.pi
            * torch.sqrt(variance[..., 0] * variance[..., 1])
        )
        return torch.exp(exponent) / denominator

    def forward(self, pred, output):
        """Calculate masked robust diagonal Gaussian NLL.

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

        mu = pred[..., :2]
        log_var = pred[..., 2:].clamp(
            self.min_log_var,
            self.max_log_var,
        )
        variance = torch.exp(log_var)
        predicted_density = self._gaussian_density(
            target,
            mu,
            variance,
        )
        background_variance = torch.full_like(
            variance,
            self.background_std ** 2,
        )
        background_density = self._gaussian_density(
            target,
            mu,
            background_variance,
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
