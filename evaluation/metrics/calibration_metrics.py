#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch


class GaussianCalibrationAccumulator:
    """
    Streaming calibration for 2D Gaussian trajectory predictions.

    Uses squared Mahalanobis distance. For a calibrated 2D Gaussian,
    m2 = error.T @ inv(cov) @ error follows chi-square with 2 degrees
    of freedom, so P(m2 <= -2 log(1 - p)) should equal p.
    """

    def __init__(self, confidence_levels=None, eps=1e-6):
        if confidence_levels is None:
            confidence_levels = [i / 10.0 for i in range(1, 10)]

        self.confidence_levels = [float(p) for p in confidence_levels]
        self.thresholds = [-2.0 * math.log(1.0 - p) for p in self.confidence_levels]
        self.eps = eps
        self.success_counts = [0 for _ in self.confidence_levels]
        self.count = 0
        self.m2_sum = 0.0
        self.kind = None

    def update(self, raw_output, target, mask=None):
        if raw_output.size(-1) not in {4, 5}:
            return

        if mask is None:
            mask = torch.ones(raw_output.shape[:2], dtype=torch.bool, device=raw_output.device)
        else:
            mask = mask.to(device=raw_output.device, dtype=torch.bool)

        pred = raw_output[mask]
        gt = target.to(raw_output.device)[mask]

        if pred.numel() == 0:
            return

        mu = pred[:, :2]
        diff = gt[:, :2] - mu

        if raw_output.size(-1) == 4:
            m2 = self._diagonal_m2(pred, diff)
            kind = "diagonal_gaussian"
        else:
            m2 = self._bivariate_m2(pred, diff)
            kind = "bivariate_gaussian"

        m2 = m2[torch.isfinite(m2)]
        if m2.numel() == 0:
            return

        if self.kind is None:
            self.kind = kind

        self.count += int(m2.numel())
        self.m2_sum += m2.sum().item()

        for idx, threshold in enumerate(self.thresholds):
            self.success_counts[idx] += int((m2 <= threshold).sum().item())

    def _diagonal_m2(self, pred, diff):
        log_var = pred[:, 2:4].clamp(min=-20.0, max=20.0)
        var = torch.exp(log_var).clamp_min(self.eps)
        return ((diff * diff) / var).sum(dim=-1)

    def _bivariate_m2(self, pred, diff):
        log_sx = pred[:, 2].clamp(min=-20.0, max=20.0)
        log_sy = pred[:, 3].clamp(min=-20.0, max=20.0)
        rho = torch.tanh(pred[:, 4]).clamp(min=-1.0 + self.eps, max=1.0 - self.eps)

        sx = torch.exp(log_sx).clamp_min(self.eps)
        sy = torch.exp(log_sy).clamp_min(self.eps)

        norm_x = diff[:, 0] / sx
        norm_y = diff[:, 1] / sy
        rho_term = (1.0 - rho * rho).clamp_min(self.eps)

        return (norm_x * norm_x - 2.0 * rho * norm_x * norm_y + norm_y * norm_y) / rho_term

    def compute(self):
        if self.count == 0:
            return None

        coverage = [count / self.count for count in self.success_counts]
        ece = sum(
            abs(cov - conf)
            for cov, conf in zip(coverage, self.confidence_levels)
        ) / len(self.confidence_levels)

        mean_m2 = self.m2_sum / self.count

        return {
            "kind": self.kind,
            "num_points": self.count,
            "confidence": self.confidence_levels,
            "coverage": coverage,
            "thresholds": self.thresholds,
            "ece": ece,
            "mean_mahalanobis_squared": mean_m2,
            "mean_normalized_mahalanobis": mean_m2 / 2.0,
        }

    def save_plot(self, output_path):
        metrics = self.compute()
        if metrics is None:
            return None

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        confidence = metrics["confidence"]
        coverage = metrics["coverage"]

        fig, ax = plt.subplots(figsize=(5.5, 5.0), constrained_layout=True)
        ax.plot([0.0, 1.0], [0.0, 1.0], color="black", linestyle="--", linewidth=1.5, label="ideal")
        ax.plot(confidence, coverage, color="red", marker="o", linewidth=2.0, label="model")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Expected confidence")
        ax.set_ylabel("Empirical coverage")
        ax.set_title("Gaussian Calibration")
        ax.grid(True, alpha=0.25)
        ax.legend()

        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        return str(output_path)
