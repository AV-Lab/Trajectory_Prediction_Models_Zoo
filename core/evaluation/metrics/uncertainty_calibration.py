#!/usr/bin/env python3
import math

import numpy as np
import torch

HORIZONS = ("overall", "at_1s", "at_final")
MAHALANOBIS_QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.999, 1.0)
STANDARD_DEVIATION_QUANTILES = (0.0, 0.01, 0.05, 0.5, 0.9, 0.95, 0.99, 1.0)


def chi_square_thresholds(levels):
    """Return two-dimensional chi-square thresholds for confidence levels."""
    return torch.tensor([-2.0 * math.log(1.0 - x) for x in levels], dtype=torch.float64)


def squared_mahalanobis_error(mean, covariance, target, mask, eps):
    """Return squared Mahalanobis errors shaped ``[N,T]``."""
    difference = target[..., :2] - mean[..., :2]
    identity = torch.eye(2, device=mean.device, dtype=mean.dtype)
    solved = torch.linalg.solve(
        covariance[mask] + eps * identity, difference[mask].unsqueeze(-1)
    ).squeeze(-1)
    result = torch.zeros(mask.shape, device=mean.device, dtype=mean.dtype)
    result[mask] = (difference[mask] * solved).sum(-1)
    return result


def predictive_nll(trajectories, covariances, probabilities, target, mask, eps):
    """Return trajectory-level predictive NLL normalized by valid length.

    Unranked Monte Carlo modes are averaged with equal mass for density
    evaluation only. This does not turn those masses into reported mode
    confidences or make confidence-dependent metrics such as Brier available.
    """
    n, k = trajectories.shape[:2]
    if probabilities is None:
        probabilities = torch.full(
            (n, k),
            1.0 / k,
            device=trajectories.device,
            dtype=trajectories.dtype,
        )
    else:
        probabilities = probabilities.to(trajectories)
        probabilities = probabilities / probabilities.sum(1, keepdim=True)
    difference = target[:, None, :, :2] - trajectories[..., :2]
    identity = torch.eye(2, device=trajectories.device, dtype=trajectories.dtype)
    covariance = covariances + eps * identity
    sign, logdet = torch.linalg.slogdet(covariance)
    if torch.any(sign[mask[:, None, :].expand_as(sign)] <= 0):
        raise ValueError("Gaussian covariances must be positive definite.")
    solved = torch.linalg.solve(covariance, difference.unsqueeze(-1)).squeeze(-1)
    mahalanobis = (difference * solved).sum(-1)
    log_density = -0.5 * (2 * math.log(2 * math.pi) + logdet + mahalanobis)
    mode_log_likelihood = torch.where(mask[:, None, :], log_density, 0.0).sum(-1)
    log_likelihood = torch.logsumexp(
        probabilities.clamp_min(eps).log() + mode_log_likelihood, dim=1
    )
    lengths = mask.sum(-1)
    result = -log_likelihood / lengths.clamp_min(1)
    return torch.where(lengths > 0, result, torch.full_like(result, float("nan")))


def final_valid_values(values, mask):
    """Return final valid values and their track indices."""
    tracks = torch.nonzero(mask.any(-1), as_tuple=False).flatten()
    times = torch.arange(mask.size(1), device=mask.device)
    final = torch.where(mask, times[None], 0).max(-1).values
    return values[tracks, final[tracks]], tracks


def values_at_seconds(values, mask, seconds, fps):
    """Return valid values and track indices at a requested horizon."""
    if fps is None:
        return None
    index = int(round(seconds * fps)) - 1
    if index < 0 or index >= values.size(1):
        return None
    tracks = torch.nonzero(mask[:, index], as_tuple=False).flatten()
    return values[tracks, index], tracks


class UncertaintyMetricsAccumulator:
    """Accumulate predictive likelihood and Gaussian calibration metrics."""

    def __init__(self, confidence_levels=None, eps=1e-6, sample_fps=None):
        """Initialize metric settings and empty stores."""
        self.confidence_levels = tuple(confidence_levels or [i / 10 for i in range(1, 10)])
        self.eps = float(eps)
        self.sample_fps = None if sample_fps is None else float(sample_fps)
        self._validate_parameters()
        self.thresholds = chi_square_thresholds(self.confidence_levels)
        self.overall = self._empty_stats()
        self.category_stats, self.raw_class_stats = {}, {}
        self.primary_selection = None
        self.diagnostics = {
            "top1_mahalanobis_squared": [],
            "top1_standard_deviation": [],
            "best_mode_mahalanobis_squared": [],
            "best_mode_standard_deviation": [],
        }

    def update(self, prediction, target, mask=None, categories=None, raw_classes=None):
        """Accumulate one aligned prediction and ground-truth batch."""
        trajectories, covariances = prediction["trajectories"], prediction["covariances"]
        if covariances is None:
            return
        target, covariances = target.to(trajectories), covariances.to(trajectories)
        mask = self._mask(mask, trajectories[:, 0])
        self._validate_labels(categories, raw_classes, trajectories.size(0))
        if not mask.any():
            return
        probabilities = prediction.get("probabilities")
        nll = predictive_nll(
            trajectories, covariances, probabilities, target, mask, self.eps
        )
        if probabilities is None and trajectories.size(1) > 1:
            primary_indices = None
            selection = "unranked"
        elif probabilities is None:
            primary_indices = torch.zeros(
                trajectories.size(0),
                dtype=torch.long,
                device=trajectories.device,
            )
            selection = "single_mode"
        else:
            probabilities = probabilities.to(trajectories)
            if probabilities.shape != trajectories.shape[:2]:
                raise ValueError("Probabilities must match trajectory modes.")
            primary_indices = probabilities.argmax(dim=-1)
            selection = "top1"
        if self.primary_selection is None:
            self.primary_selection = selection
        elif self.primary_selection != selection:
            raise ValueError(
                "Calibration batches must use consistent mode-ranking semantics."
            )
        top1 = top1_selections = None
        if primary_indices is not None:
            tracks = torch.arange(
                trajectories.size(0), device=trajectories.device
            )
            primary_trajectories = trajectories[tracks, primary_indices]
            primary_covariances = covariances[tracks, primary_indices]
            top1 = squared_mahalanobis_error(
                primary_trajectories,
                primary_covariances,
                target,
                mask,
                self.eps,
            )
            top1_selections = self._selections(top1, top1, mask)
            self._store_diagnostics(
                "top1", top1, primary_covariances, mask
            )
        best_mode = best_selections = None
        if trajectories.size(1) > 1:
            best_mode, best_covariance = self._best_mode(
                trajectories, covariances, target, mask
            )
            best_selections = self._selections(best_mode, best_mode, mask)
            self._store_diagnostics(
                "best_mode", best_mode, best_covariance, mask
            )
        self._accumulate(self.overall, top1_selections, best_selections, nll)
        for storage, labels in ((self.category_stats, categories), (self.raw_class_stats, raw_classes)):
            self._accumulate_labels(
                storage, labels, top1, best_mode, mask, nll
            )

    def compute(self):
        """Return overall uncertainty metrics."""
        calibration = self._compute_stats(self.overall)
        if calibration is None:
            return {}
        calibration["diagnostics"] = self._compute_diagnostics()
        return {"calibration": calibration}

    def compute_by_category(self):
        """Return metrics grouped by canonical category."""
        return self._compute_groups(self.category_stats)

    def compute_by_raw_class(self):
        """Return metrics grouped by native class."""
        return self._compute_groups(self.raw_class_stats)

    def save_plot(self, output_path):
        """Save top-1 and optional best-mode reliability curves."""
        calibration = self._compute_stats(self.overall)
        if calibration is None:
            return None
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axis = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
        axis.plot([0, 1], [0, 1], "k--", label="ideal")
        if calibration["top1"] is not None:
            primary_label = {
                "top1": "top-1",
                "single_mode": "single mode",
            }[calibration["primary_selection"]]
            self._plot_curve(
                axis,
                calibration["top1"]["overall"],
                primary_label,
                "red",
                "-",
            )
        if calibration["best_mode"] is not None:
            self._plot_curve(axis, calibration["best_mode"]["overall"], "best mode", "blue", "--")
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Expected confidence",
                 ylabel="Empirical coverage", title="Gaussian Calibration")
        axis.grid(True, alpha=.25); axis.legend(); figure.savefig(output_path, dpi=200)
        plt.close(figure)
        return str(output_path)

    @staticmethod
    def _plot_curve(axis, values, label, color, linestyle):
        axis.plot(values["confidence"], values["coverage"], marker="o",
                  linewidth=2, label=label, color=color, linestyle=linestyle)

    def _best_mode(self, trajectories, covariances, target, mask):
        """Return Mahalanobis grids and covariances for the minimum-FDE mode."""
        times = torch.arange(mask.size(1), device=mask.device)
        final = torch.where(mask, times[None], 0).max(-1).values
        tracks = torch.arange(trajectories.size(0), device=trajectories.device)
        final_predictions = trajectories[tracks, :, final, :2]
        fde_modes = torch.linalg.vector_norm(
            final_predictions - target[tracks, final, :2,].unsqueeze(1), dim=-1
        ).argmin(1)
        mahalanobis = squared_mahalanobis_error(
            trajectories[tracks, fde_modes],
            covariances[tracks, fde_modes],
            target,
            mask,
            self.eps,
        )
        return mahalanobis, covariances[tracks, fde_modes]

    def _store_diagnostics(self, name, mahalanobis, covariance, mask):
        """Store valid Mahalanobis errors and covariance-axis scales."""
        eigenvalues = torch.linalg.eigvalsh(covariance[mask]).clamp_min(0.0)
        standard_deviations = eigenvalues.sqrt().reshape(-1)
        self.diagnostics[f"{name}_mahalanobis_squared"].append(
            mahalanobis[mask].detach().cpu().to(torch.float64)
        )
        self.diagnostics[f"{name}_standard_deviation"].append(
            standard_deviations.detach().cpu().to(torch.float64)
        )

    def _compute_diagnostics(self):
        """Return exact quantiles for Mahalanobis errors and Gaussian scales."""
        result = {}
        for name, chunks in self.diagnostics.items():
            if not chunks:
                result[name] = None
                continue
            values = torch.cat(chunks)
            quantiles = (
                STANDARD_DEVIATION_QUANTILES
                if name.endswith("standard_deviation")
                else MAHALANOBIS_QUANTILES
            )
            result[name] = {
                "quantiles": list(quantiles),
                # torch.quantile rejects flattened inputs larger than 2**24
                # elements in supported PyTorch versions. These tensors are
                # already detached CPU float64 data, so NumPy preserves exact
                # linear quantiles while supporting full-dataset diagnostics.
                "values": np.quantile(
                    values.numpy(),
                    quantiles,
                    method="linear",
                    overwrite_input=True,
                ).tolist(),
            }
        return result

    def _selections(self, ade_values, fde_values, mask):
        """Select overall, one-second, and final calibration values."""
        final, tracks = final_valid_values(fde_values, mask)
        return {"overall": (ade_values[mask], None),
                "at_1s": values_at_seconds(ade_values, mask, 1.0, self.sample_fps),
                "at_final": (final, tracks)}

    def _accumulate_labels(self, storage, labels, top1, best_mode, mask, nll):
        """Accumulate results independently for every available label."""
        if labels is None:
            return
        groups = {}
        for index, label in enumerate(labels):
            if label is not None:
                groups.setdefault(str(label), []).append(index)
        for label, indices in groups.items():
            selected = torch.zeros(mask.size(0), dtype=torch.bool, device=mask.device)
            selected[indices] = True
            group_mask = mask & selected[:, None]
            top1_selections = (
                None
                if top1 is None
                else self._selections(top1, top1, group_mask)
            )
            best_selections = None
            if best_mode is not None:
                best_selections = self._selections(
                    best_mode, best_mode, group_mask
                )
            self._accumulate(
                storage.setdefault(label, self._empty_stats()),
                top1_selections, best_selections, nll[selected]
            )

    def _accumulate(self, stats, top1, best, nll):
        """Add one batch to a statistics store."""
        if top1 is not None:
            self._accumulate_selections(stats["top1"], top1)
        if best is not None:
            self._accumulate_selections(stats["best_mode"], best)
            stats["multimodal"] = True
        nll = nll[torch.isfinite(nll)]
        if nll.numel():
            stats["nll_sum"] += nll.sum(dtype=torch.float64).cpu()
            stats["nll_count"] += nll.numel()

    def _accumulate_selections(self, stats, selections):
        for horizon, selection in selections.items():
            if selection is not None:
                values = selection[0]
                values = values[torch.isfinite(values)]
                if values.numel():
                    entry = stats[horizon]
                    entry["sum"] += values.sum(dtype=torch.float64).cpu()
                    thresholds = self.thresholds.to(values)
                    entry["success"] += (values[:, None] <= thresholds).sum(0).cpu()
                    entry["count"] += values.numel()

    def _compute_stats(self, stats):
        has_top1 = bool(stats["top1"]["overall"]["count"])
        has_best_mode = bool(stats["best_mode"]["overall"]["count"])
        if not has_top1 and not has_best_mode and not stats["nll_count"]:
            return None
        return {
            "predictive_nll": (stats["nll_sum"] / stats["nll_count"]).item(),
            "primary_selection": self.primary_selection,
            "top1": self._compute_horizons(stats["top1"]) if has_top1 else None,
            "best_mode": (
                self._compute_horizons(stats["best_mode"])
                if has_best_mode
                else None
            ),
        }

    def _compute_horizons(self, stats):
        return {name: self._compute_horizon(stats[name]) for name in HORIZONS}

    def _compute_horizon(self, stats):
        if not stats["count"]:
            return None
        confidence = torch.tensor(self.confidence_levels, dtype=torch.float64)
        coverage = stats["success"].double() / stats["count"]
        mean = stats["sum"] / stats["count"]
        return {"kind": "gaussian", "num_points": int(stats["count"]),
                "confidence": confidence.tolist(), "coverage": coverage.tolist(),
                "thresholds": self.thresholds.tolist(),
                "ece": torch.abs(coverage - confidence).mean().item(),
                "mean_mahalanobis_squared": mean.item(),
                "mean_normalized_mahalanobis": (mean / 2).item()}

    def _compute_groups(self, groups):
        return {label: {"calibration": self._compute_stats(stats)}
                for label, stats in sorted(groups.items())}

    def _empty_stats(self):
        def horizons():
            return {name: {"success": torch.zeros(len(self.confidence_levels), dtype=torch.long),
                           "sum": torch.tensor(0., dtype=torch.float64), "count": 0}
                    for name in HORIZONS}
        return {"top1": horizons(), "best_mode": horizons(),
                "nll_sum": torch.tensor(0., dtype=torch.float64),
                "nll_count": 0, "multimodal": False}

    def _validate_parameters(self):
        if not self.confidence_levels or any(not 0 < x < 1 for x in self.confidence_levels):
            raise ValueError("confidence_levels must lie strictly between zero and one.")
        if self.eps <= 0 or (self.sample_fps is not None and self.sample_fps <= 0):
            raise ValueError("eps and sample_fps must be positive.")

    @staticmethod
    def _validate_labels(categories, raw_classes, count):
        if categories is not None and len(categories) != count:
            raise ValueError("categories must align with prediction tracks.")
        if raw_classes is not None and len(raw_classes) != count:
            raise ValueError("raw_classes must align with prediction tracks.")

    @staticmethod
    def _mask(mask, mean):
        if mask is None:
            return torch.ones(mean.shape[:-1], dtype=torch.bool, device=mean.device)
        return mask.to(device=mean.device, dtype=torch.bool)
