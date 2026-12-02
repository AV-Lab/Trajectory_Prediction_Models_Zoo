#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from ..metrics.multimodal_metrics import trajectory_batch_metrics
from ..metrics.unimodal_metrics import HIT_THRESHOLDS


class _UnimodalAccumulator:
    """Accumulate ADE, FDE, and hit rate for one selected forecast per track."""

    def __init__(self):
        self.ade_sum = torch.tensor(0.0, dtype=torch.float64)
        self.fde_sum = torch.tensor(0.0, dtype=torch.float64)
        self.hit_counts = torch.zeros(len(HIT_THRESHOLDS), dtype=torch.long)
        self.num_tracks = 0

    def update(self, ade, fde, hits):
        self.ade_sum += ade.sum(dtype=torch.float64)
        self.fde_sum += fde.sum(dtype=torch.float64)
        self.hit_counts += hits.sum(dim=0)
        self.num_tracks += ade.numel()

    def compute(self):
        if not self.num_tracks:
            return {"ade": None, "fde": None, "hit_rate": None, "num_tracks": 0}
        return {
            "ade": (self.ade_sum / self.num_tracks).item(),
            "fde": (self.fde_sum / self.num_tracks).item(),
            "hit_rate": {
                f"{threshold:g}m": (count.double() / self.num_tracks).item()
                for threshold, count in zip(HIT_THRESHOLDS, self.hit_counts)
            },
            "num_tracks": self.num_tracks,
        }


class _MultimodalAccumulator:
    """Accumulate minimum-mode and Brier errors."""

    def __init__(self):
        self.min_ade_sum = torch.tensor(0.0, dtype=torch.float64)
        self.min_fde_sum = torch.tensor(0.0, dtype=torch.float64)
        self.brier_min_ade_sum = torch.tensor(0.0, dtype=torch.float64)
        self.brier_min_fde_sum = torch.tensor(0.0, dtype=torch.float64)
        self.num_tracks = 0
        self.min_ade_count = 0
        self.num_brier_tracks = 0

    def update(self, errors, indices):
        self.min_ade_sum += errors["min_ade"][indices].sum(dtype=torch.float64)
        self.min_fde_sum += errors["min_fde"][indices].sum(dtype=torch.float64)
        count = indices.numel()
        self.num_tracks += count
        lengths = errors["valid_lengths"]
        self.min_ade_count += count if lengths is None else int(lengths[indices].sum())
        if errors["brier_min_ade"] is not None:
            self.brier_min_ade_sum += errors["brier_min_ade"][indices].sum(dtype=torch.float64)
            self.brier_min_fde_sum += errors["brier_min_fde"][indices].sum(dtype=torch.float64)
            self.num_brier_tracks += count

    def compute(self):
        results = {
            "min_ade": None,
            "min_fde": None,
            "brier_min_ade": None,
            "brier_min_fde": None,
            "num_multimodal_tracks": self.num_tracks,
            "num_brier_tracks": self.num_brier_tracks,
        }
        if self.num_tracks:
            results["min_ade"] = (self.min_ade_sum / self.min_ade_count).item()
            results["min_fde"] = (self.min_fde_sum / self.num_tracks).item()
        if self.num_brier_tracks:
            results["brier_min_ade"] = (self.brier_min_ade_sum / self.num_brier_tracks).item()
            results["brier_min_fde"] = (self.brier_min_fde_sum / self.num_brier_tracks).item()
        return results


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
    """Aggregate both metric sets over the same tracks and label groups."""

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

        deterministic = self._valid_deterministic(prediction.get("pred_traj"), target, valid)
        unimodal, multimodal = trajectory_batch_metrics(
            trajectories, probabilities, deterministic, target, mask, self.scene_joint
        )
        device = trajectories.device
        indices = torch.arange(target.size(0), device=device)

        category_groups = group_indices(categories, device)
        self._accumulate(self.overall, unimodal, multimodal, indices)
        self._accumulate_groups(
            self.category_stats,
            category_groups,
            unimodal, multimodal,
        )
        self._accumulate_groups(
            self.raw_class_stats,
            group_indices(raw_classes, device),
            unimodal, multimodal,
        )
        self._accumulate_groups(
            self.motion_stats, group_indices(motion_types, device),
            unimodal, multimodal,
        )
        if motion_types is not None:
            for category, indices in category_groups.items():
                storage = self.category_motion_stats.setdefault(category, {})
                labels = [motion_types[index] for index in indices.tolist()]
                groups = {
                    label: indices[local_indices]
                    for label, local_indices in group_indices(labels, device).items()
                }
                self._accumulate_groups(storage, groups, unimodal, multimodal)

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

    def _accumulate_groups(self, storage, grouped_indices, unimodal, multimodal):
        for label, indices in grouped_indices.items():
            if label not in storage:
                storage[label] = self._empty_stats()
            self._accumulate(storage[label], unimodal, multimodal, indices)

    @staticmethod
    def _accumulate(stats, unimodal, multimodal, indices):
        single, multiple = stats
        ade, fde, hits = unimodal
        single.update(ade[indices], fde[indices], hits[indices])
        if multimodal is not None:
            multiple.update(multimodal, indices)

    def _compute_groups(self, grouped_stats):
        """Convert every label group's accumulated state into metrics."""
        return {
            label: self._compute_stats(stats)
            for label, stats in sorted(grouped_stats.items())
        }

    @staticmethod
    def _compute_stats(stats):
        single, multiple = stats
        return {**single.compute(), **multiple.compute()}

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
    def _valid_deterministic(deterministic, target, valid):
        """Align an explicitly returned forecast with the valid targets."""
        if deterministic is None:
            return None
        if deterministic.shape[0] != valid.size(0):
            raise ValueError("pred_traj must align with the target tracks.")
        deterministic = deterministic.to(target)[valid]
        if deterministic.shape != target.shape:
            raise ValueError("pred_traj must have the same shape as the target.")
        return deterministic

    @staticmethod
    def _empty_stats():
        return _UnimodalAccumulator(), _MultimodalAccumulator()
