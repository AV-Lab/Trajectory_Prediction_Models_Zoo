#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch


class UKFCore:
    """Reusable batched Unscented Kalman Filter numerical operations.

    ``UKFCore`` is a stateless mathematical helper, not a trajectory model and
    not a ``torch.nn.Module``. It owns only the fixed unscented-transform
    configuration: state dimension, circular heading index, and sigma-point
    scaling parameters. Filter means and covariances are always supplied by
    the caller and returned explicitly, so one core can serve many independent
    filters and all modes of an interacting multiple model.

    Model semantics remain outside this class. Prediction accepts a transition
    callback that maps batched sigma points to propagated sigma points. The
    measurement update observes the first two state dimensions as position.
    Circular means and residuals are applied only to ``angle_index``. All
    operations preserve the input batch dimensions, PyTorch device, and dtype.

    Covariances are symmetrized after reconstruction. Sigma-point factorization
    uses minimal diagonal jitter with bounded retries, and innovation
    likelihoods use Cholesky solves rather than matrix inversion.
    """

    def __init__(
        self,
        state_dim,
        angle_index,
        alpha=1.0,
        beta=2.0,
        kappa=0.0,
        cholesky_jitter=1e-7,
        cholesky_attempts=6,
    ):
        self.state_dim = int(state_dim)
        self.angle_index = int(angle_index)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)
        self.cholesky_jitter = float(cholesky_jitter)
        self.cholesky_attempts = int(cholesky_attempts)

        self._validate_parameters()

        self.scaling = self.alpha ** 2 * (self.state_dim + self.kappa)
        lambda_value = self.scaling - self.state_dim
        self._mean_weights = [
            lambda_value / self.scaling,
            *([0.5 / self.scaling] * (2 * self.state_dim)),
        ]
        self._covariance_weights = list(self._mean_weights)
        self._covariance_weights[0] += 1.0 - self.alpha ** 2 + self.beta

    def _validate_parameters(self):
        """Validate configured unscented-transform parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.state_dim < 1:
            raise ValueError("state_dim must be positive.")
        if not 0 <= self.angle_index < self.state_dim:
            raise ValueError("angle_index must identify a state dimension.")
        if self.alpha <= 0.0 or self.beta < 0.0:
            raise ValueError("alpha must be positive and beta must be nonnegative.")
        if self.state_dim + self.kappa <= 0.0:
            raise ValueError("UKF scaling requires state_dim + kappa > 0.")
        if self.cholesky_jitter <= 0.0 or self.cholesky_attempts < 1:
            raise ValueError("Cholesky stabilization parameters must be positive.")

    def predict(self, mean, covariance, transition_fn, process_noise):
        """Apply one nonlinear UKF prediction step."""
        sigma_points = self.sigma_points(mean, covariance)
        propagated = transition_fn(sigma_points)
        predicted_mean = self.weighted_mean(propagated)
        residuals = self.state_residual(propagated, predicted_mean.unsqueeze(-2))
        weights = self.covariance_weights(mean)
        predicted_covariance = torch.einsum(
            "s,...si,...sj->...ij", weights, residuals, residuals
        ) + process_noise
        return predicted_mean, self.symmetrize(predicted_covariance)

    def update_position(
        self,
        mean,
        covariance,
        observation,
        measurement_noise,
        return_log_likelihood=False,
    ):
        """Correct from a 2D position and optionally return its log-likelihood."""
        sigma_points = self.sigma_points(mean, covariance)
        measurements = sigma_points[..., :2]
        mean_weights = self.mean_weights(mean)
        predicted_measurement = torch.einsum(
            "s,...sd->...d", mean_weights, measurements
        )

        state_residuals = self.state_residual(
            sigma_points, mean.unsqueeze(-2)
        )
        measurement_residuals = measurements - predicted_measurement.unsqueeze(-2)
        covariance_weights = self.covariance_weights(mean)
        innovation_covariance = torch.einsum(
            "s,...si,...sj->...ij",
            covariance_weights,
            measurement_residuals,
            measurement_residuals,
        ) + measurement_noise
        innovation_covariance = self.symmetrize(innovation_covariance)
        cross_covariance = torch.einsum(
            "s,...si,...sj->...ij",
            covariance_weights,
            state_residuals,
            measurement_residuals,
        )

        cholesky = self._cholesky(innovation_covariance)
        kalman_gain = torch.cholesky_solve(
            cross_covariance.transpose(-1, -2), cholesky
        ).transpose(-1, -2)
        innovation = observation - predicted_measurement
        corrected_mean = mean + (
            kalman_gain @ innovation.unsqueeze(-1)
        ).squeeze(-1)
        corrected_mean[..., self.angle_index] = self.wrap_angle(
            corrected_mean[..., self.angle_index]
        )
        corrected_covariance = covariance - (
            kalman_gain
            @ innovation_covariance
            @ kalman_gain.transpose(-1, -2)
        )
        corrected_covariance = self.symmetrize(corrected_covariance)

        if not return_log_likelihood:
            return corrected_mean, corrected_covariance

        solved = torch.cholesky_solve(innovation.unsqueeze(-1), cholesky)
        mahalanobis = (
            innovation.unsqueeze(-2) @ solved
        ).squeeze(-1).squeeze(-1)
        log_determinant = 2.0 * torch.log(
            torch.diagonal(cholesky, dim1=-2, dim2=-1)
        ).sum(dim=-1)
        log_likelihood = -0.5 * (
            2.0 * math.log(2.0 * math.pi) + log_determinant + mahalanobis
        )
        return corrected_mean, corrected_covariance, log_likelihood

    def sigma_points(self, mean, covariance):
        """Construct scaled symmetric sigma points around a batched state."""
        root = self._cholesky(self.scaling * self.symmetrize(covariance))
        offsets = root.transpose(-1, -2)
        return torch.cat([
            mean.unsqueeze(-2),
            mean.unsqueeze(-2) + offsets,
            mean.unsqueeze(-2) - offsets,
        ], dim=-2)

    def weighted_mean(self, sigma_points):
        """Reconstruct a state mean with circular treatment of heading."""
        weights = self.mean_weights(sigma_points)
        mean = torch.einsum("s,...sd->...d", weights, sigma_points)
        headings = sigma_points[..., self.angle_index]
        mean[..., self.angle_index] = torch.atan2(
            torch.einsum("s,...s->...", weights, torch.sin(headings)),
            torch.einsum("s,...s->...", weights, torch.cos(headings)),
        )
        return mean

    def state_residual(self, values, reference):
        """Subtract states while wrapping the heading residual."""
        residual = values - reference
        residual[..., self.angle_index] = self.wrap_angle(
            residual[..., self.angle_index]
        )
        return residual

    def mean_weights(self, reference):
        return reference.new_tensor(self._mean_weights)

    def covariance_weights(self, reference):
        return reference.new_tensor(self._covariance_weights)

    def _cholesky(self, covariance):
        identity = torch.eye(
            covariance.size(-1), device=covariance.device, dtype=covariance.dtype
        )
        jitter = covariance.new_tensor(self.cholesky_jitter)
        for _ in range(self.cholesky_attempts):
            root, info = torch.linalg.cholesky_ex(covariance + jitter * identity)
            if not info.any():
                return root
            jitter = jitter * 10.0
        raise RuntimeError("UKF covariance is not positive definite.")

    @staticmethod
    def wrap_angle(angle):
        return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi

    @staticmethod
    def symmetrize(covariance):
        return 0.5 * (covariance + covariance.transpose(-1, -2))
