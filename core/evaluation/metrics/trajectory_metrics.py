#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


HIT_THRESHOLDS = (0.5, 0.75, 1.0, 2.0)


def displacement_errors(trajectories, target):
    """Return pointwise Euclidean errors ``[N,K,T]``.

    Args:
        trajectories (Tensor): Predicted positions ``[N,K,T,2]``.
        target (Tensor): Ground-truth positions ``[N,T,2]``.

    Returns:
        Tensor: Pointwise Euclidean errors ``[N,K,T]``.
    """
    return torch.linalg.vector_norm(
        trajectories[..., :2] - target.unsqueeze(1), dim=-1
    )


def final_valid_indices(mask):
    """Return the final valid timestep for every ``[N,T]`` mask row."""
    time_indices = torch.arange(mask.size(-1), device=mask.device)
    return torch.where(
        mask,
        time_indices.unsqueeze(0),
        torch.zeros_like(mask, dtype=torch.long),
    ).max(dim=-1).values


def average_displacement_error(errors, mask):
    """Return per-track, per-mode ADE ``[N,K]`` from errors ``[N,K,T]``."""
    lengths = mask.sum(dim=-1).clamp_min(1)
    return (errors * mask.unsqueeze(1)).sum(dim=-1) / lengths.unsqueeze(-1)


def final_displacement_error(errors, final_indices):
    """Return per-track, per-mode FDE ``[N,K]`` from errors ``[N,K,T]``."""
    indices = final_indices.view(-1, 1, 1).expand(-1, errors.size(1), 1)
    return errors.gather(dim=-1, index=indices).squeeze(-1)


def minimum_final_displacement_modes(fde_by_mode):
    """Return the minimum-FDE mode index for every track."""
    return fde_by_mode.argmin(dim=-1)


def hit_indicators(final_errors, thresholds=HIT_THRESHOLDS):
    """Mark valid GT trajectories whose selected FDE meets each threshold."""
    return final_errors.unsqueeze(-1) <= final_errors.new_tensor(thresholds)


def brier_displacement_error(errors_by_mode, probabilities, modes):
    """Return displacement error plus the selected mode's Brier penalty."""
    selected_errors = select_modes(errors_by_mode, modes)
    selected_probabilities = select_modes(probabilities, modes)
    return selected_errors + (1.0 - selected_probabilities).square()


def selected_mode_indices(probabilities, num_tracks, device):
    """Return highest-probability mode indices, or mode zero when unranked."""
    if probabilities is None:
        return torch.zeros(num_tracks, dtype=torch.long, device=device)
    return probabilities.argmax(dim=-1)


def select_modes(values_by_mode, mode_indices):
    """Select one mode-aligned value per track from a tensor ``[N,K]``."""
    rows = torch.arange(values_by_mode.size(0), device=values_by_mode.device)
    return values_by_mode[rows, mode_indices]


def group_indices(labels, device):
    """Return track-index tensors grouped by non-null canonical/native label."""
    groups = {}
    for index, label in enumerate(labels or []):
        if label is not None:
            groups.setdefault(str(label), []).append(index)
    return {
        label: torch.tensor(indices, dtype=torch.long, device=device)
        for label, indices in groups.items()
    }


class TrajectoryMetricsAccumulator:
    """Compute and accumulate deterministic and multimodal trajectory metrics."""

    def __init__(self, scene_joint=False):
        """Initialize overall, canonical-category, and raw-class statistics.

        Args:
            scene_joint (bool): Select one best mode jointly across every track
                supplied in an update call instead of independently per track.

        Returns:
            None.
        """
        self.scene_joint = bool(scene_joint)
        self.overall = self._empty_stats()
        self.category_stats = {}
        self.raw_class_stats = {}
        self.motion_stats = {}
        self.category_motion_stats = {}

    def update(self, prediction, target, mask=None, categories=None, raw_classes=None,
               motion_types=None):
        """Compute one batch once and add it to all requested aggregations.

        Args:
            prediction (dict): Unified prediction dictionary.
            target (Tensor): Ground-truth positions ``[N,T,2]``.
            mask (Tensor or None): Valid future points ``[N,T]``.
            categories (Sequence or None): Canonical category per track.
            raw_classes (Sequence or None): Optional native class per track.
            motion_types (Sequence or None): Optional GT motion label per track.

        Returns:
            None.
        """
        trajectories = prediction["trajectories"]
        probabilities = prediction["probabilities"]
        if trajectories.numel() == 0:
            return

        target, mask = self._prepare_target(target, mask, trajectories)
        self._validate_labels(categories, raw_classes, target.size(0), motion_types)
        valid = mask.any(dim=-1)
        if not valid.any():
            return

        target = target[valid]
        mask = mask[valid]
        trajectories = trajectories[valid]
        probabilities = self._valid_probabilities(probabilities, valid, trajectories)
        categories, raw_classes, motion_types = self._valid_labels(
            valid, categories, raw_classes, motion_types
        )

        errors = displacement_errors(trajectories, target)
        final_indices = final_valid_indices(mask)
        ade_by_mode = average_displacement_error(errors, mask)
        fde_by_mode = final_displacement_error(errors, final_indices)
        selected_ade, selected_fde = self._selected_errors(
            prediction, target, mask, valid, probabilities,
            ade_by_mode, fde_by_mode, final_indices,
        )
        metrics = self._batch_metrics(
            selected_ade, selected_fde, ade_by_mode, fde_by_mode,
            mask.sum(dim=-1), probabilities,
        )

        category_groups = group_indices(categories, selected_ade.device)
        self._accumulate(self.overall, metrics)
        self._accumulate_groups(
            self.category_stats,
            category_groups,
            metrics,
        )
        self._accumulate_groups(
            self.raw_class_stats,
            group_indices(raw_classes, selected_ade.device),
            metrics,
        )
        self._accumulate_groups(
            self.motion_stats, group_indices(motion_types, selected_ade.device), metrics,
        )
        if motion_types is not None:
            for category, indices in category_groups.items():
                storage = self.category_motion_stats.setdefault(category, {})
                labels = [motion_types[index] for index in indices.tolist()]
                groups = {
                    label: indices[local_indices]
                    for label, local_indices in group_indices(labels, selected_ade.device).items()
                }
                self._accumulate_groups(storage, groups, metrics)

    def compute(self):
        """Return overall accumulated trajectory metrics."""
        return self._compute_stats(self.overall)

    def compute_by_category(self):
        """Return metrics grouped by canonical agent category."""
        groups = self._compute_groups(self.category_stats)
        for category, storage in self.category_motion_stats.items():
            groups[category]["by_motion_type"] = self._compute_groups(storage)
        return groups

    def compute_by_motion_type(self):
        """Return metrics grouped by ground-truth motion pattern."""
        return self._compute_groups(self.motion_stats)

    def compute_by_raw_class(self):
        """Return metrics grouped by available native agent class."""
        return self._compute_groups(self.raw_class_stats)

    def _batch_metrics(
        self, selected_ade, selected_fde, ade_by_mode, fde_by_mode,
        valid_lengths, probabilities,
    ):
        """Build all per-track metrics from shared ADE and FDE tensors."""
        metrics = {
            "ade": selected_ade,
            "fde": selected_fde,
            "hits": hit_indicators(selected_fde),
            "min_ade": None,
            "min_fde": None,
            "brier_min_ade": None,
            "brier_min_fde": None,
            "valid_lengths": valid_lengths,
            "scene_mode": None,
        }
        if ade_by_mode.size(-1) > 1:
            if self.scene_joint:
                metrics["min_ade"] = ade_by_mode * valid_lengths.unsqueeze(-1)
                metrics["min_fde"] = fde_by_mode
                metrics["scene_mode"] = fde_by_mode.sum(0).argmin()
            else:
                modes = minimum_final_displacement_modes(fde_by_mode)
                metrics["min_ade"] = select_modes(ade_by_mode, modes)
                metrics["min_fde"] = select_modes(fde_by_mode, modes)
        if ade_by_mode.size(-1) > 1 and probabilities is not None:
            modes = (
                metrics["scene_mode"].expand(ade_by_mode.size(0))
                if self.scene_joint
                else minimum_final_displacement_modes(fde_by_mode)
            )
            metrics["brier_min_ade"] = brier_displacement_error(
                ade_by_mode, probabilities, modes
            )
            metrics["brier_min_fde"] = brier_displacement_error(
                fde_by_mode, probabilities, modes
            )
        return metrics

    def _accumulate_groups(self, storage, grouped_indices, metrics):
        """Accumulate precomputed metrics for each aligned label group."""
        for label, indices in grouped_indices.items():
            self._accumulate(
                storage.setdefault(label, self._empty_stats()), metrics, indices
            )

    def _accumulate(self, stats, metrics, indices=None):
        """Add overall or indexed per-track metrics to one statistics store."""
        if indices is None:
            indices = torch.arange(metrics["ade"].size(0), device=metrics["ade"].device)
        count = int(indices.numel())
        stats["ade_sum"] += metrics["ade"][indices].sum(dtype=torch.float64)
        stats["fde_sum"] += metrics["fde"][indices].sum(dtype=torch.float64)
        stats["hit_counts"] += metrics["hits"][indices].sum(dim=0)
        stats["num_tracks"] += count

        if metrics["min_ade"] is not None:
            if self.scene_joint:
                stats["min_ade_sum"] += metrics["min_ade"][
                    indices, metrics["scene_mode"]
                ].sum(dtype=torch.float64)
                stats["min_fde_sum"] += metrics["min_fde"][
                    indices, metrics["scene_mode"]
                ].sum(dtype=torch.float64)
                stats["num_multimodal_points"] += int(
                    metrics["valid_lengths"][indices].sum()
                )
            else:
                stats["min_ade_sum"] += metrics["min_ade"][indices].sum(
                    dtype=torch.float64
                )
                stats["min_fde_sum"] += metrics["min_fde"][indices].sum(
                    dtype=torch.float64
                )
            stats["num_multimodal_tracks"] += count

        if metrics["brier_min_ade"] is not None:
            stats["brier_min_ade_sum"] += metrics["brier_min_ade"][indices].sum(
                dtype=torch.float64
            )
            stats["brier_min_fde_sum"] += metrics["brier_min_fde"][indices].sum(
                dtype=torch.float64
            )
            stats["num_brier_tracks"] += count

    def _compute_groups(self, grouped_stats):
        """Convert every label group's accumulated state into metrics."""
        return {
            label: self._compute_stats(stats)
            for label, stats in sorted(grouped_stats.items())
        }

    def _compute_stats(self, stats):
        """Convert one statistics store into the public result dictionary."""
        num_tracks = stats["num_tracks"]
        values = {
            "ade": None, "fde": None, "min_ade": None, "min_fde": None,
            "brier_min_ade": None, "brier_min_fde": None,
            "hit_rate": None, "num_tracks": num_tracks,
            "num_multimodal_tracks": stats["num_multimodal_tracks"],
            "num_brier_tracks": stats["num_brier_tracks"],
        }
        if num_tracks:
            values["ade"] = self._value(stats["ade_sum"] / num_tracks)
            values["fde"] = self._value(stats["fde_sum"] / num_tracks)
            values["hit_rate"] = {
                f"{threshold:g}m": self._value(
                    # One hit per qualifying valid GT trajectory, divided by
                    # the total number of valid GT trajectories.
                    stats["hit_counts"][index].to(torch.float64) / num_tracks
                )
                for index, threshold in enumerate(HIT_THRESHOLDS)
            }
        if stats["num_multimodal_tracks"]:
            denominator = (
                stats["num_multimodal_points"] if self.scene_joint
                else stats["num_multimodal_tracks"]
            )
            values["min_ade"] = self._value(stats["min_ade_sum"] / denominator)
            values["min_fde"] = self._value(
                stats["min_fde_sum"] / stats["num_multimodal_tracks"]
            )
        if stats["num_brier_tracks"]:
            values["brier_min_ade"] = self._value(
                stats["brier_min_ade_sum"] / stats["num_brier_tracks"]
            )
            values["brier_min_fde"] = self._value(
                stats["brier_min_fde_sum"] / stats["num_brier_tracks"]
            )
        return values

    def _selected_errors(
        self, prediction, target, mask, valid, probabilities,
        ade_by_mode, fde_by_mode, final_indices,
    ):
        """Return ADE and FDE for the model's deterministic prediction."""
        deterministic = prediction.get("pred_traj")
        if deterministic is None:
            modes = selected_mode_indices(
                probabilities, ade_by_mode.size(0), ade_by_mode.device
            )
            return select_modes(ade_by_mode, modes), select_modes(fde_by_mode, modes)

        deterministic = deterministic.to(device=target.device, dtype=target.dtype)
        if deterministic.shape[0] != valid.size(0):
            raise ValueError("pred_traj must align with the target tracks.")
        deterministic = deterministic[valid]
        if deterministic.shape != target.shape:
            raise ValueError("pred_traj must have the same shape as the target.")
        errors = displacement_errors(deterministic.unsqueeze(1), target)
        return (
            average_displacement_error(errors, mask).squeeze(1),
            final_displacement_error(errors, final_indices).squeeze(1),
        )

    @staticmethod
    def _prepare_target(target, mask, trajectories):
        """Align target dtype/device and construct its optional mask."""
        if target.size(-1) != 2:
            raise ValueError("Trajectory metrics currently support 2D positions only.")
        target = target.to(device=trajectories.device, dtype=trajectories.dtype)
        if mask is None:
            mask = torch.ones(target.shape[:-1], dtype=torch.bool, device=target.device)
        else:
            mask = mask.to(device=target.device, dtype=torch.bool)
        return target, mask

    @staticmethod
    def _validate_labels(categories, raw_classes, num_tracks, motion_types=None):
        """Validate optional label counts against the track dimension."""
        for name, labels in (("categories", categories), ("raw_classes", raw_classes),
                             ("motion_types", motion_types)):
            if labels is not None and len(labels) != num_tracks:
                raise ValueError(f"{name} must align with the prediction tracks.")

    @staticmethod
    def _valid_labels(valid, categories, raw_classes, motion_types=None):
        """Select labels belonging to tracks with future ground truth."""
        indices = torch.nonzero(valid, as_tuple=False).flatten().tolist()
        return tuple(
            None if labels is None else [labels[index] for index in indices]
            for labels in (categories, raw_classes, motion_types)
        )

    @staticmethod
    def _valid_probabilities(probabilities, valid, trajectories):
        """Select and validate probabilities for tracks with ground truth."""
        if probabilities is None:
            return None
        probabilities = probabilities[valid].to(
            device=trajectories.device, dtype=trajectories.dtype
        )
        if probabilities.shape != trajectories.shape[:2]:
            raise ValueError("Probabilities must match the trajectory modes.")
        return probabilities

    @staticmethod
    def _empty_stats():
        """Return an independent empty running-statistics dictionary."""
        zero = lambda: torch.tensor(0.0, dtype=torch.float64)
        return {
            "ade_sum": zero(), "fde_sum": zero(),
            "min_ade_sum": zero(), "min_fde_sum": zero(),
            "brier_min_ade_sum": zero(), "brier_min_fde_sum": zero(),
            "hit_counts": torch.zeros(len(HIT_THRESHOLDS), dtype=torch.long),
            "num_tracks": 0, "num_multimodal_tracks": 0,
            "num_multimodal_points": 0, "num_brier_tracks": 0,
        }

    @staticmethod
    def _value(value):
        """Convert one final scalar tensor into a JSON-compatible number."""
        return value.item() if torch.is_tensor(value) else float(value)
