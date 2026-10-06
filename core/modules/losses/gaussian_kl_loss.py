#!/usr/bin/env python3

import torch
import torch.nn as nn


class GaussianKLDivergenceLoss(nn.Module):
    """KL(q(z|x,y) || p(z|x)) for diagonal Gaussian distributions."""

    def __init__(self, free_bits, reduction):
        super().__init__()
        self.free_bits = float(free_bits)
        self.reduction = str(reduction)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured KL-divergence parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.free_bits < 0.0:
            raise ValueError("free_bits must be non-negative.")

    def forward(self, latent, output):
        del output
        posterior_mean = latent["posterior_mean"]
        posterior_log_variance = latent["posterior_log_variance"]
        prior_mean = latent["prior_mean"]
        prior_log_variance = latent["prior_log_variance"]
        if posterior_mean is None:
            raise ValueError("KL divergence requires posterior parameters.")
        variance_ratio = torch.exp(
            posterior_log_variance - prior_log_variance
        )
        squared_mean = (
            (posterior_mean - prior_mean).square()
            * torch.exp(-prior_log_variance)
        )
        kl = 0.5 * (
            prior_log_variance
            - posterior_log_variance
            + variance_ratio
            + squared_mean
            - 1.0
        )
        if self.free_bits > 0.0:
            kl = kl.clamp_min(self.free_bits)
        kl = kl.sum(dim=-1)
        if self.reduction == "mean":
            return kl.mean()
        if self.reduction == "sum":
            return kl.sum()
        if self.reduction == "none":
            return kl
        raise ValueError(f"Unknown reduction: {self.reduction!r}")
