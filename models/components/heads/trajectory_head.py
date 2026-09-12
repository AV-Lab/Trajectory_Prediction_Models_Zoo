#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseTrajectoryHead(nn.Module, ABC):
    """Map model decoder features to one trajectory output representation."""

    output_dim = None
    requires_single_mode = False

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = int(input_dim)
        self.configured_output_dim = (
            None if output_dim is None else int(output_dim)
        )
        declared_output_dim = type(self).output_dim
        if declared_output_dim is None:
            if self.configured_output_dim is None:
                raise ValueError(
                    f"{type(self).__name__} requires output_dim."
                )
            self.output_dim = self.configured_output_dim
        else:
            self.output_dim = int(declared_output_dim)
        self._validate_parameters()
        self.projection = nn.Linear(self.input_dim, self.output_dim)

    def _validate_parameters(self):
        """Validate configured head parameters.

        Args:
            None.

        Returns:
            None.
        """
        if (
            self.configured_output_dim is not None
            and self.configured_output_dim != self.output_dim
        ):
            raise ValueError(
                f"{type(self).__name__} expects output_dim={self.output_dim}, "
                f"got {self.configured_output_dim}."
            )

    def forward(self, features):
        return self.projection(features)

    @abstractmethod
    def position(self, output):
        """Return the position/displacement channels represented by output."""
        raise NotImplementedError

    def covariance(self, output):
        """Return per-step covariance matrices represented by ``output``.

        Deterministic heads inherit the default ``None`` result. Probabilistic
        heads override this method so trajectory models never need to inspect
        or interpret head-specific channel layouts.
        """
        del output
        return None


class _MeanPositionHead(BaseTrajectoryHead):
    """Head whose first two output channels represent the predicted mean."""

    def position(self, output):
        return output[..., :2]


class PointHead(BaseTrajectoryHead):
    """Predict one deterministic D-dimensional point per decoder feature."""

    def position(self, output):
        return output


class GaussianHead(_MeanPositionHead):
    """Predict 2D mean and diagonal log-variance parameters."""

    output_dim = 4
    requires_single_mode = True

    def __init__(self, input_dim, output_dim, min_log_var, max_log_var):
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        super().__init__(input_dim=input_dim, output_dim=output_dim)

    def _validate_parameters(self):
        """Validate output size and log-variance bounds."""
        super()._validate_parameters()
        if self.min_log_var > self.max_log_var:
            raise ValueError("min_log_var must not exceed max_log_var.")

    def forward(self, features):
        """Project means and return bounded diagonal log-variances."""
        output = super().forward(features)
        return torch.cat(
            [
                output[..., :2],
                output[..., 2:4].clamp(
                    min=self.min_log_var,
                    max=self.max_log_var,
                ),
            ],
            dim=-1,
        )

    def covariance(self, output):
        """Convert diagonal log-variances to covariance matrices."""
        return torch.diag_embed(torch.exp(output[..., 2:4]))


class BivariateGaussianHead(_MeanPositionHead):
    """Predict 2D mean, bounded log-variances, and correlation."""

    output_dim = 5
    requires_single_mode = True

    def __init__(
        self,
        input_dim,
        output_dim,
        min_log_var,
        max_log_var,
        rho_epsilon,
    ):
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.rho_epsilon = float(rho_epsilon)
        super().__init__(input_dim=input_dim, output_dim=output_dim)

    def _validate_parameters(self):
        """Validate output size and distribution-parameter bounds."""
        super()._validate_parameters()
        if self.min_log_var > self.max_log_var:
            raise ValueError("min_log_var must not exceed max_log_var.")
        if not 0.0 < self.rho_epsilon < 1.0:
            raise ValueError("rho_epsilon must lie strictly between zero and one.")

    def forward(self, features):
        """Project and constrain bivariate Gaussian parameters."""
        output = super().forward(features)
        return torch.cat(
            [
                output[..., :2],
                output[..., 2:4].clamp(
                    min=self.min_log_var,
                    max=self.max_log_var,
                ),
                torch.tanh(output[..., 4:5]) * (1.0 - self.rho_epsilon),
            ],
            dim=-1,
        )

    def covariance(self, output):
        """Convert log-variances and correlation to 2D covariances."""
        variance_x = torch.exp(output[..., 2])
        variance_y = torch.exp(output[..., 3])
        covariance_xy = output[..., 4] * torch.sqrt(
            variance_x * variance_y
        )
        return torch.stack(
            [variance_x, covariance_xy, covariance_xy, variance_y],
            dim=-1,
        ).reshape(*output.shape[:-1], 2, 2)


class GMMTrajectoryHead(nn.Module):
    """Predict a trajectory-level mixture of bivariate Gaussian sequences."""

    trajectory_level = True
    output_dim = 5

    def __init__(
        self,
        input_dim,
        pred_len,
        num_modes,
        min_log_var,
        max_log_var,
        rho_epsilon,
        covariance_epsilon,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.pred_len = int(pred_len)
        self.num_modes = int(num_modes)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.rho_epsilon = float(rho_epsilon)
        self.covariance_epsilon = float(covariance_epsilon)

        self._validate_parameters()

        self.parameter_projection = nn.Linear(
            self.input_dim,
            self.num_modes * self.pred_len * self.output_dim,
        )
        self.mode_projection = nn.Linear(self.input_dim, self.num_modes)

    def _validate_parameters(self):
        """Validate configured GMM-head parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim < 1:
            raise ValueError("input_dim must be positive.")
        if self.pred_len < 1:
            raise ValueError("pred_len must be positive.")
        if self.num_modes < 1:
            raise ValueError("num_modes must be positive.")
        if self.min_log_var > self.max_log_var:
            raise ValueError("min_log_var must not exceed max_log_var.")
        if not 0.0 < self.rho_epsilon < 1.0:
            raise ValueError("rho_epsilon must be between zero and one.")
        if self.covariance_epsilon <= 0.0:
            raise ValueError("covariance_epsilon must be positive.")

    def forward(self, features):
        if features.size(-1) != self.input_dim:
            raise ValueError(
                f"GMM head expected feature dimension {self.input_dim}, "
                f"got {features.size(-1)}."
            )

        leading_shape = features.shape[:-1]
        raw = self.parameter_projection(features).view(
            *leading_shape,
            self.num_modes,
            self.pred_len,
            self.output_dim,
        )
        means = raw[..., :2]
        log_variances = raw[..., 2:4].clamp(
            min=self.min_log_var,
            max=self.max_log_var,
        )
        variances = torch.exp(log_variances)
        correlation = torch.tanh(raw[..., 4]) * (1.0 - self.rho_epsilon)

        variance_x = variances[..., 0]
        variance_y = variances[..., 1]
        covariance_xy = correlation * torch.sqrt(variance_x * variance_y)
        covariances = torch.stack(
            [
                variance_x + self.covariance_epsilon,
                covariance_xy,
                covariance_xy,
                variance_y + self.covariance_epsilon,
            ],
            dim=-1,
        ).view(
            *leading_shape,
            self.num_modes,
            self.pred_len,
            2,
            2,
        )

        mode_logits = self.mode_projection(features)
        mode_probabilities = torch.softmax(mode_logits, dim=-1)

        return {
            "mode_means": means,
            "mode_covariances": covariances,
            "mode_logits": mode_logits,
            "mode_probabilities": mode_probabilities,
        }
