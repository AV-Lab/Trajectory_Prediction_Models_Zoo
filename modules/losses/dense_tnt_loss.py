#!/usr/bin/env python3
"""Two-stage DenseTNT objective."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseTNTLoss(nn.Module):
    """Compute backbone or learned goal-set-predictor supervision."""

    def __init__(
        self,
        dense_goal_weight,
        lane_weight,
        completion_weight,
        set_regression_weight,
        head_classification_weight,
    ):
        """Initialize weights for all DenseTNT loss terms."""
        super().__init__()
        self.dense_goal_weight = float(dense_goal_weight)
        self.lane_weight = float(lane_weight)
        self.completion_weight = float(completion_weight)
        self.set_regression_weight = float(set_regression_weight)
        self.head_classification_weight = float(head_classification_weight)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate nonnegative objective weights."""
        values = (
            self.dense_goal_weight,
            self.lane_weight,
            self.completion_weight,
            self.set_regression_weight,
            self.head_classification_weight,
        )
        if any(value < 0.0 for value in values):
            raise ValueError("DenseTNT loss weights must be non-negative.")

    @staticmethod
    def _final_targets(target, mask):
        """Return each track's last valid future position and validity."""
        lengths = mask.long().sum(dim=-1)
        valid = lengths > 0
        indices = (lengths.clamp_min(1) - 1)[..., None, None].expand(
            *lengths.shape, 1, 2
        )
        return target.gather(-2, indices).squeeze(-2), valid

    @staticmethod
    def _goal_nll(candidates, candidate_mask, log_probabilities, endpoint, valid):
        """Classify the candidate closest to each valid endpoint."""
        distances = torch.linalg.vector_norm(
            candidates - endpoint.unsqueeze(-2), dim=-1
        ).masked_fill(~candidate_mask, float("inf"))
        labels = distances.argmin(dim=-1)
        selected = log_probabilities.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        active = valid & candidate_mask.any(dim=-1)
        if not active.any():
            return selected.sum() * 0.0
        return -selected[active].mean()

    def _backbone_loss(self, prediction, output):
        """Compute official lane, dense-goal, and completion losses."""
        target = output["target"].to(prediction["trajectory"].device)
        mask = output["mask"].to(dtype=torch.bool, device=target.device)
        endpoint, valid = self._final_targets(target, mask)
        goal = prediction["goal"]
        padded_target_mask = prediction["padded_target_mask"]
        endpoint = endpoint[padded_target_mask]
        valid = valid[padded_target_mask]
        lane_labels = output["lane_target_indices"].to(
            device=target.device, dtype=torch.long
        )[padded_target_mask]
        lane_active = valid & (lane_labels >= 0) & goal["lane_mask"].any(dim=-1)
        lane_selected = goal["lane_log_probabilities"].gather(
            -1, lane_labels.clamp_min(0).unsqueeze(-1)
        ).squeeze(-1)
        lane = (
            -lane_selected[lane_active].mean()
            if lane_active.any() else lane_selected.sum() * 0.0
        )
        dense = self._goal_nll(
            goal["dense_candidates"], goal["dense_mask"],
            goal["dense_log_probabilities"], endpoint, valid,
        )
        trajectory = prediction["trajectory"].squeeze(-3)[padded_target_mask]
        compact_target = target[padded_target_mask]
        compact_mask = mask[padded_target_mask]
        difference = F.smooth_l1_loss(
            trajectory, compact_target, reduction="none"
        ) * compact_mask.unsqueeze(-1).to(dtype=trajectory.dtype)
        if valid.any():
            completion = difference.mean(dim=(-2, -1))[valid].mean()
        else:
            completion = difference.sum() * 0.0
        return (
            self.dense_goal_weight * dense
            + self.lane_weight * lane
            + self.completion_weight * completion
        )

    def _selector_loss(self, prediction):
        """Compute best-head regression and head classification losses."""
        predicted_sets = prediction["predicted_goal_sets"]
        target_sets = prediction["selector_target_sets"].detach()
        target_heads = prediction["selector_target_heads"].long()
        valid = prediction["target_mask"].to(dtype=torch.bool)
        gather = target_heads[..., None, None, None].expand(
            *target_heads.shape, 1, predicted_sets.size(-2), 2
        )
        chosen = predicted_sets.gather(-3, gather).squeeze(-3)
        if valid.any():
            regression = F.l1_loss(chosen[valid], target_sets[valid])
            classification = F.cross_entropy(
                prediction["head_logits"][valid], target_heads[valid]
            )
        else:
            regression = chosen.sum() * 0.0
            classification = prediction["head_logits"].sum() * 0.0
        return (
            self.set_regression_weight * regression
            + self.head_classification_weight * classification
        )

    def forward(self, prediction, output):
        """Dispatch to the loss matching the active training stage."""
        if "selector_target_sets" in prediction:
            return self._selector_loss(prediction)
        return self._backbone_loss(prediction, output)
