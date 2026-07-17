#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch


class UncertaintyMetricsAccumulator:
    """Accumulate parameter statistics and calibration for Gaussian outputs."""

    DISTRIBUTIONS = {
        "point": None,
        "gaussian": "diagonal_gaussian",
        "bivariate_gaussian": "bivariate_gaussian",
    }
    OUTPUT_DIMS = {
        "diagonal_gaussian": 4,
        "bivariate_gaussian": 5,
    }

    def __init__(self, head_name, confidence_levels=None, eps=1e-6):
        if head_name not in self.DISTRIBUTIONS:
            valid = ", ".join(sorted(self.DISTRIBUTIONS))
            raise ValueError(f"Unsupported uncertainty head {head_name!r}. Expected: {valid}.")
        if confidence_levels is None:
            confidence_levels = [index / 10.0 for index in range(1, 10)]

        self.distribution = self.DISTRIBUTIONS[head_name]
        self.confidence_levels = [float(level) for level in confidence_levels]
        self.thresholds = [
            -2.0 * math.log(1.0 - level)
            for level in self.confidence_levels
        ]
        self.eps = float(eps)
        self.stats = {}
        self.success_counts = [0 for _ in self.confidence_levels]
        self.calibration_count = 0
        self.mahalanobis_sum = 0.0

    def update(self, raw_output, target, mask=None):
        if self.distribution is None:
            return
        if isinstance(raw_output, dict):
            raise TypeError("Gaussian uncertainty metrics expect tensor model output.")

        expected_dim = self.OUTPUT_DIMS[self.distribution]
        if raw_output.size(-1) != expected_dim:
            raise ValueError(
                f"{self.distribution} output must have {expected_dim} channels, "
                f"got {raw_output.size(-1)}."
            )

        if mask is None:
            mask = torch.ones(
                raw_output.shape[:-1],
                dtype=torch.bool,
                device=raw_output.device,
            )
        else:
            mask = mask.to(device=raw_output.device, dtype=torch.bool)

        prediction = raw_output[mask]
        target = target.to(device=raw_output.device, dtype=raw_output.dtype)[mask]
        if prediction.numel() == 0:
            return

        difference = target[..., :2] - prediction[..., :2]
        if self.distribution == "diagonal_gaussian":
            log_var_x = prediction[:, 2]
            log_var_y = prediction[:, 3]
            self._update_stat("log_var_x", log_var_x)
            self._update_stat("log_var_y", log_var_y)
            self._update_stat("var_x", torch.exp(log_var_x))
            self._update_stat("var_y", torch.exp(log_var_y))
            mahalanobis = self._diagonal_mahalanobis(prediction, difference)
        else:
            log_sx = prediction[:, 2]
            log_sy = prediction[:, 3]
            rho = torch.tanh(prediction[:, 4])
            self._update_stat("log_sx", log_sx)
            self._update_stat("log_sy", log_sy)
            self._update_stat("sx", torch.exp(log_sx))
            self._update_stat("sy", torch.exp(log_sy))
            self._update_stat("rho", rho)
            mahalanobis = self._bivariate_mahalanobis(prediction, difference)

        mahalanobis = mahalanobis[torch.isfinite(mahalanobis)]
        if mahalanobis.numel() == 0:
            return
        self.calibration_count += int(mahalanobis.numel())
        self.mahalanobis_sum += mahalanobis.sum().item()
        for index, threshold in enumerate(self.thresholds):
            self.success_counts[index] += int((mahalanobis <= threshold).sum().item())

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

    def _compute_calibration(self):
        if self.calibration_count == 0:
            return None
        coverage = [
            count / self.calibration_count
            for count in self.success_counts
        ]
        mean_mahalanobis = self.mahalanobis_sum / self.calibration_count
        return {
            "kind": self.distribution,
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

    def _diagonal_mahalanobis(self, prediction, difference):
        log_variance = prediction[:, 2:4].clamp(min=-20.0, max=20.0)
        variance = torch.exp(log_variance).clamp_min(self.eps)
        return ((difference * difference) / variance).sum(dim=-1)

    def _bivariate_mahalanobis(self, prediction, difference):
        sx = torch.exp(prediction[:, 2].clamp(min=-20.0, max=20.0)).clamp_min(self.eps)
        sy = torch.exp(prediction[:, 3].clamp(min=-20.0, max=20.0)).clamp_min(self.eps)
        rho = torch.tanh(prediction[:, 4]).clamp(
            min=-1.0 + self.eps,
            max=1.0 - self.eps,
        )
        normalized_x = difference[:, 0] / sx
        normalized_y = difference[:, 1] / sy
        rho_term = (1.0 - rho * rho).clamp_min(self.eps)
        return (
            normalized_x * normalized_x
            - 2.0 * rho * normalized_x * normalized_y
            + normalized_y * normalized_y
        ) / rho_term
