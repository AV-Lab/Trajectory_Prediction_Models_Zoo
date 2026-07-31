#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch


class UncertaintyMetricsAccumulator:
    """Accumulate uncertainty statistics and calibration from covariance."""

    def __init__(self, confidence_levels=None, eps=1e-6):
        if confidence_levels is None:
            confidence_levels = [index / 10.0 for index in range(1, 10)]

        self.confidence_levels = [float(level) for level in confidence_levels]
        self.eps = float(eps)
        self._validate_parameters()
        self.thresholds = [
            -2.0 * math.log(1.0 - level)
            for level in self.confidence_levels
        ]
        self.stats = {}
        self.success_counts = [0 for _ in self.confidence_levels]
        self.calibration_count = 0
        self.mahalanobis_sum = 0.0

    def _validate_parameters(self):
        """Validate configured uncertainty-metric parameters.

        Args:
            None.

        Returns:
            None.
        """
        if not self.confidence_levels:
            raise ValueError("confidence_levels must not be empty.")
        if any(
            not 0.0 < level < 1.0
            for level in self.confidence_levels
        ):
            raise ValueError(
                "confidence_levels must lie strictly between zero and one."
            )
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")

    def update(self, prediction, target, mask=None):
        trajectories = prediction["trajectories"]
        covariances = prediction["covariances"]
        if covariances is None:
            return
        if trajectories.size(-3) != 1:
            return

        mean = trajectories.select(dim=-3, index=0)
        covariance = covariances.select(dim=-4, index=0)
        if mask is None:
            mask = torch.ones(
                mean.shape[:-1],
                dtype=torch.bool,
                device=mean.device,
            )
        else:
            mask = mask.to(device=mean.device, dtype=torch.bool)

        mean = mean[mask]
        covariance = covariance.to(device=mean.device, dtype=mean.dtype)[mask]
        target = target.to(device=mean.device, dtype=mean.dtype)[mask]
        if mean.numel() == 0:
            return

        difference = target[..., :2] - mean[..., :2]
        variance_x = covariance[:, 0, 0]
        variance_y = covariance[:, 1, 1]
        covariance_xy = covariance[:, 0, 1]
        self._update_stat("var_x", variance_x)
        self._update_stat("var_y", variance_y)
        self._update_stat("std_x", variance_x.clamp_min(0.0).sqrt())
        self._update_stat("std_y", variance_y.clamp_min(0.0).sqrt())
        self._update_stat("cov_xy", covariance_xy)

        identity = torch.eye(
            2, device=covariance.device, dtype=covariance.dtype
        ).unsqueeze(0)
        stabilized_covariance = covariance + self.eps * identity
        solved = torch.linalg.solve(
            stabilized_covariance, difference.unsqueeze(-1)
        ).squeeze(-1)
        mahalanobis = (difference * solved).sum(dim=-1)
        self._record_mahalanobis(mahalanobis)

    def compute(self):
        uncertainty = {
            name: {
                "mean": values["sum"] / values["count"],
                "min": values["min"],
                "max": values["max"],
            }
            for name, values in self.stats.items()
            if values["count"]
        }
        return {
            "uncertainty": uncertainty,
            "calibration": self._compute_calibration(),
        }

    def save_plot(self, output_path):
        calibration = self._compute_calibration()
        if calibration is None:
            return None

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(5.5, 5.0), constrained_layout=True)
        axis.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="ideal",
        )
        axis.plot(
            calibration["confidence"],
            calibration["coverage"],
            color="red",
            marker="o",
            linewidth=2.0,
            label="model",
        )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel("Expected confidence")
        axis.set_ylabel("Empirical coverage")
        axis.set_title("Gaussian Calibration")
        axis.grid(True, alpha=0.25)
        axis.legend()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        return str(output_path)

    def _record_mahalanobis(self, mahalanobis):
        mahalanobis = mahalanobis[torch.isfinite(mahalanobis)]
        if mahalanobis.numel() == 0:
            return
        self.calibration_count += int(mahalanobis.numel())
        self.mahalanobis_sum += mahalanobis.sum().item()
        for index, threshold in enumerate(self.thresholds):
            self.success_counts[index] += int((mahalanobis <= threshold).sum().item())

    def _compute_calibration(self):
        if self.calibration_count == 0:
            return None
        coverage = [
            count / self.calibration_count
            for count in self.success_counts
        ]
        mean_mahalanobis = self.mahalanobis_sum / self.calibration_count
        return {
            "kind": "gaussian",
            "num_points": self.calibration_count,
            "confidence": self.confidence_levels,
            "coverage": coverage,
            "thresholds": self.thresholds,
            "ece": sum(
                abs(actual - expected)
                for actual, expected in zip(coverage, self.confidence_levels)
            ) / len(self.confidence_levels),
            "mean_mahalanobis_squared": mean_mahalanobis,
            "mean_normalized_mahalanobis": mean_mahalanobis / 2.0,
        }

    def _update_stat(self, name, values):
        values = values.detach()
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            return
        stat = self.stats.setdefault(name, {
            "sum": 0.0,
            "count": 0,
            "min": float("inf"),
            "max": float("-inf"),
        })
        stat["sum"] += values.sum().item()
        stat["count"] += values.numel()
        stat["min"] = min(stat["min"], values.min().item())
        stat["max"] = max(stat["max"], values.max().item())
