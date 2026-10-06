#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gpytorch
import torch.nn as nn


class MLL(nn.Module):
    """Negative marginal log likelihood."""

    def __init__(self, jitter):
        """Initialize the loss.

        Args:
            jitter (float): Positive diagonal stabilization used during
                Cholesky factorization.

        Returns:
            None.
        """
        super().__init__()
        self.jitter = float(jitter)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate loss parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.jitter <= 0.0:
            raise ValueError("jitter must be positive.")

    def forward(self, prediction, output):
        """Compute normalized negative marginal log likelihood.

        Args:
            prediction (dict): GP latent distribution and likelihood.
            output (dict): Ground-truth trajectory under ``target``.

        Returns:
            torch.Tensor: Scalar loss averaged across trajectories and event
                dimensions.
        """
        target = output["target"]
        latent_distribution = prediction["latent_distribution"]
        likelihood = prediction["likelihood"]

        with gpytorch.settings.cholesky_jitter(self.jitter):
            observed_distribution = likelihood(latent_distribution)
            log_likelihood = observed_distribution.log_prob(target)

        event_size = latent_distribution.event_shape.numel()
        return -(log_likelihood / event_size).mean()
