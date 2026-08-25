#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch


def chi_square_thresholds(confidence_levels):
    """Return 2D chi-square thresholds for requested confidence levels.

    Args:
        confidence_levels (Sequence[float]): Probabilities strictly in ``(0,1)``.

    Returns:
        Tensor: Squared-Mahalanobis thresholds shaped ``[C]``.
    """
    return torch.tensor(
        [-2.0 * math.log(1.0 - level) for level in confidence_levels],
        dtype=torch.float64,
    )


def squared_mahalanobis_error(mean, covariance, target, mask, eps):
    """Compute squared Mahalanobis error only at valid future points.

    Args:
        mean (Tensor): Predicted positions shaped ``[N,T,2]``.
        covariance (Tensor): Position covariances shaped ``[N,T,2,2]``.
        target (Tensor): Ground-truth positions shaped ``[N,T,2]``.
        mask (Tensor): Boolean validity mask shaped ``[N,T]``.
        eps (float): Diagonal covariance stabilization value.

    Returns:
        Tensor: Squared Mahalanobis errors shaped ``[N,T]``. Masked entries
            contain zero and must remain excluded by ``mask``.
    """
    difference = target[..., :2] - mean[..., :2]
    valid_difference = difference[mask]
    valid_covariance = covariance[mask]
    identity = torch.eye(
        2,
        device=valid_covariance.device,
        dtype=valid_covariance.dtype,
    )
    solved = torch.linalg.solve(
        valid_covariance + eps * identity,
        valid_difference.unsqueeze(-1),
    ).squeeze(-1)
    valid_values = (valid_difference * solved).sum(dim=-1)
    values = torch.zeros(mask.shape, device=mean.device, dtype=mean.dtype)
    values[mask] = valid_values
    return values


def empirical_coverage(mahalanobis_squared, thresholds):
    """Count values contained by every chi-square confidence region.

    Args:
        mahalanobis_squared (Tensor): Valid squared errors shaped ``[P]``.
        thresholds (Tensor): Chi-square thresholds shaped ``[C]``.

    Returns:
        Tensor: Success counts shaped ``[C]``.
    """
    return (
        mahalanobis_squared.unsqueeze(-1)
        <= thresholds.to(
            device=mahalanobis_squared.device,
            dtype=mahalanobis_squared.dtype,
        )
    ).sum(dim=0)


def expected_calibration_error(confidence, coverage):
    """Return the mean absolute difference between confidence and coverage.

    Args:
        confidence (Tensor): Expected confidence levels shaped ``[C]``.
        coverage (Tensor): Empirical coverage values shaped ``[C]``.

    Returns:
        Tensor: Scalar expected calibration error.
    """
    return torch.abs(coverage - confidence).mean()


def mean_normalized_squared_error(mahalanobis_sum, count, dimensions=2):
    """Return mean squared Mahalanobis error normalized by dimension.

    Args:
        mahalanobis_sum (Tensor): Sum of valid squared Mahalanobis errors.
        count (int): Number of accumulated valid errors.
        dimensions (int): Dimensionality of the Gaussian output space.

    Returns:
        Tensor: Scalar MSNE value.
    """
    return mahalanobis_sum / (count * dimensions)


def final_valid_values(values, mask):
    """Select values and track indices at every track's final valid timestep.

    Args:
        values (Tensor): Per-timestep values shaped ``[N,T]``.
        mask (Tensor): Boolean validity mask shaped ``[N,T]``.

    Returns:
        tuple[Tensor, Tensor]: Selected values and their source track indices.
    """
    valid_tracks = mask.any(dim=-1)
    tracks = torch.nonzero(valid_tracks, as_tuple=False).flatten()
    time_indices = torch.arange(mask.size(-1), device=mask.device)
    final_indices = torch.where(
        mask,
        time_indices.unsqueeze(0),
        torch.zeros_like(mask, dtype=torch.long),
    ).max(dim=-1).values
    return values[tracks, final_indices[tracks]], tracks


def values_at_seconds(values, mask, seconds, fps):
    """Select valid values and track indices at a requested horizon.

    Args:
        values (Tensor): Per-timestep values shaped ``[N,T]``.
        mask (Tensor): Boolean validity mask shaped ``[N,T]``.
        seconds (float): Future horizon in seconds.
        fps (float or None): Prediction sampling frequency.

    Returns:
        tuple[Tensor, Tensor] or None: Values and source track indices, or None
            when the requested horizon lies outside the prediction.
    """
    if fps is None:
        return None
    index = int(round(float(seconds) * fps)) - 1
    if index < 0 or index >= values.size(-1):
        return None
    tracks = torch.nonzero(mask[:, index], as_tuple=False).flatten()
    return values[tracks, index], tracks


class UncertaintyMetricsAccumulator:
    """Accumulate Gaussian calibration overall and by aligned agent labels."""

    def __init__(self, confidence_levels=None, eps=1e-6, sample_fps=None):
        """Initialize calibration settings and empty running statistics.

        Args:
            confidence_levels (Sequence[float] or None): Evaluated Gaussian
                confidence levels; defaults to 0.1 through 0.9.
            eps (float): Diagonal covariance stabilization value.
            sample_fps (float or None): Frequency used for the 1-second report.

        Returns:
            None.
        """
        if confidence_levels is None:
            confidence_levels = [index / 10.0 for index in range(1, 10)]
        self.confidence_levels = tuple(float(level) for level in confidence_levels)
        self.eps = float(eps)
        self.sample_fps = None if sample_fps is None else float(sample_fps)
        self._validate_parameters()
        self.thresholds = chi_square_thresholds(self.confidence_levels)
        self.overall = self._empty_stats()
        self.category_stats = {}
        self.raw_class_stats = {}

    def update(self, prediction, target, mask=None, categories=None, raw_classes=None):
        """Compute one batch of Gaussian calibration statistics.

        Args:
            prediction (dict): Unified prediction dictionary.
            target (Tensor): Ground-truth positions shaped ``[N,T,2]``.
            mask (Tensor or None): Valid future points shaped ``[N,T]``.
            categories (Sequence or None): Canonical category per track.
            raw_classes (Sequence or None): Optional native class per track.

        Returns:
            None.
        """
        trajectories = prediction["trajectories"]
        covariances = prediction["covariances"]
        if covariances is None or trajectories.size(-3) != 1:
            return

        mean = trajectories.select(dim=-3, index=0)
        covariance = covariances.select(dim=-4, index=0).to(
            device=mean.device, dtype=mean.dtype
        )
        target = target.to(device=mean.device, dtype=mean.dtype)
        mask = self._mask(mask, mean)
        self._validate_labels(categories, raw_classes, mean.size(0))
        if not mask.any():
            return

        mahalanobis = squared_mahalanobis_error(
            mean, covariance, target, mask, self.eps
        )
        selections = self._horizon_selections(mahalanobis, mask)
        self._accumulate_selections(self.overall, selections)
        self._accumulate_label_groups(
            self.category_stats, categories, selections, mahalanobis, mask
        )
        self._accumulate_label_groups(
            self.raw_class_stats, raw_classes, selections, mahalanobis, mask
        )

    def compute(self):
        """Return overall calibration statistics."""
        return {"calibration": self._compute_stats(self.overall)}

    def compute_by_category(self):
        """Return calibration grouped by canonical agent category."""
        return self._compute_groups(self.category_stats)

    def compute_by_raw_class(self):
        """Return calibration grouped by available native agent class."""
        return self._compute_groups(self.raw_class_stats)

    def save_plot(self, output_path):
        """Save the overall reliability curve and return its output path."""
        calibration = self._compute_stats(self.overall)
        if calibration is None:
            return None

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(5.5, 5.0), constrained_layout=True)
        axis.plot([0.0, 1.0], [0.0, 1.0], "k--", linewidth=1.5, label="ideal")
        axis.plot(
            calibration["overall"]["confidence"],
            calibration["overall"]["coverage"],
            color="red", marker="o", linewidth=2.0, label="model",
        )
        axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0),
                 xlabel="Expected confidence", ylabel="Empirical coverage",
                 title="Gaussian Calibration")
        axis.grid(True, alpha=0.25)
        axis.legend()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        return str(output_path)

    def _horizon_selections(self, mahalanobis, mask):
        """Return overall, one-second, and final Mahalanobis selections."""
        final_values, final_tracks = final_valid_values(mahalanobis, mask)
        at_one_second = values_at_seconds(
            mahalanobis, mask, 1.0, self.sample_fps
        )
        return {
            "overall": (mahalanobis[mask], None),
            "at_1s": at_one_second,
            "at_final": (final_values, final_tracks),
        }

    def _accumulate_label_groups(
        self, storage, labels, selections, mahalanobis, mask
    ):
        """Accumulate precomputed horizon values for each available label."""
        if labels is None:
            return
        grouped_tracks = {}
        for index, label in enumerate(labels):
            if label is not None:
                grouped_tracks.setdefault(str(label), []).append(index)

        for label, track_list in grouped_tracks.items():
            tracks = torch.tensor(track_list, dtype=torch.long, device=mask.device)
            track_mask = torch.zeros(mask.size(0), dtype=torch.bool, device=mask.device)
            track_mask[tracks] = True
            group_selections = {
                "overall": (mahalanobis[track_mask.unsqueeze(-1) & mask], None),
                "at_1s": self._select_group_horizon(selections["at_1s"], track_mask),
                "at_final": self._select_group_horizon(
                    selections["at_final"], track_mask
                ),
            }
            self._accumulate_selections(
                storage.setdefault(label, self._empty_stats()), group_selections
            )

    @staticmethod
    def _select_group_horizon(selection, track_mask):
        """Filter one optional horizon selection by source-track membership."""
        if selection is None:
            return None
        values, tracks = selection
        return values[track_mask[tracks]], tracks[track_mask[tracks]]

    def _accumulate_selections(self, stats, selections):
        """Add all available horizon selections to one statistics store."""
        for horizon, selection in selections.items():
            if selection is not None:
                self._accumulate_values(stats[horizon], selection[0])

    def _accumulate_values(self, stats, values):
        """Add finite Mahalanobis values to one horizon's statistics."""
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            return
        stats["sum"] += values.sum(dtype=torch.float64)
        stats["success_counts"] += empirical_coverage(values, self.thresholds)
        stats["count"] += int(values.numel())

    def _compute_groups(self, grouped_stats):
        """Convert each label group's state into the public result contract."""
        return {
            label: {"calibration": self._compute_stats(stats)}
            for label, stats in sorted(grouped_stats.items())
        }

    def _compute_stats(self, stats):
        """Convert one accumulated statistics store into calibration metrics."""
        if stats["overall"]["count"] == 0:
            return None
        mean_mahalanobis = stats["overall"]["sum"] / stats["overall"]["count"]
        return {
            "overall": self._compute_horizon(stats["overall"]),
            "at_1s": self._compute_horizon(stats["at_1s"]),
            "at_final": self._compute_horizon(stats["at_final"]),
            "mean_mahalanobis_squared": mean_mahalanobis.item(),
            "mean_normalized_mahalanobis": mean_normalized_squared_error(
                stats["overall"]["sum"],
                stats["overall"]["count"],
            ).item(),
        }

    def _compute_horizon(self, stats):
        """Convert one horizon's accumulated counts into coverage and ECE."""
        if stats["count"] == 0:
            return None
        confidence = torch.tensor(self.confidence_levels, dtype=torch.float64)
        coverage = stats["success_counts"].to(torch.float64) / stats["count"]
        mean_mahalanobis = stats["sum"] / stats["count"]
        return {
            "kind": "gaussian",
            "num_points": stats["count"],
            "confidence": confidence.tolist(),
            "coverage": coverage.tolist(),
            "thresholds": self.thresholds.tolist(),
            "ece": expected_calibration_error(confidence, coverage).item(),
            "mean_mahalanobis_squared": mean_mahalanobis.item(),
            "mean_normalized_mahalanobis": mean_normalized_squared_error(
                stats["sum"], stats["count"]
            ).item(),
        }

    def _validate_parameters(self):
        """Validate confidence, stabilization, and sampling parameters."""
        if not self.confidence_levels:
            raise ValueError("confidence_levels must not be empty.")
        if any(not 0.0 < level < 1.0 for level in self.confidence_levels):
            raise ValueError("confidence_levels must lie strictly between zero and one.")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")
        if self.sample_fps is not None and self.sample_fps <= 0.0:
            raise ValueError("sample_fps must be positive when provided.")

    @staticmethod
    def _validate_labels(categories, raw_classes, num_tracks):
        """Validate optional label counts against the track dimension."""
        if categories is not None and len(categories) != num_tracks:
            raise ValueError("categories must align with the prediction tracks.")
        if raw_classes is not None and len(raw_classes) != num_tracks:
            raise ValueError("raw_classes must align with the prediction tracks.")

    @staticmethod
    def _mask(mask, mean):
        """Return the supplied mask or an all-valid mask aligned with mean."""
        if mask is None:
            return torch.ones(mean.shape[:-1], dtype=torch.bool, device=mean.device)
        return mask.to(device=mean.device, dtype=torch.bool)

    def _empty_stats(self):
        """Return independent overall, one-second, and final statistics."""
        return {
            horizon: {
                "success_counts": torch.zeros(
                    len(self.confidence_levels), dtype=torch.long
                ),
                "sum": torch.tensor(0.0, dtype=torch.float64),
                "count": 0,
            }
            for horizon in ("overall", "at_1s", "at_final")
        }
