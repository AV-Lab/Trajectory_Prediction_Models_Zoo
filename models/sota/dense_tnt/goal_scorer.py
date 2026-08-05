#!/usr/bin/env python3
"""Official DenseTNT lane and sparse-to-dense goal scoring stages."""

import torch
import torch.nn as nn

from .layers import (
    DenseTNTAttention,
    DenseTNTDecoderResCat,
    DenseTNTPointSubGraph,
)


def _masked_log_softmax(logits, mask):
    """Normalize logits across valid entries and zero padded positions."""
    mask = mask.to(dtype=torch.bool)
    safe_mask = mask.clone()
    empty = ~safe_mask.any(dim=-1)
    if empty.any():
        safe_mask[empty, 0] = True
    safe_logits = logits.masked_fill(~safe_mask, -10000.0)
    values = torch.log_softmax(safe_logits, dim=-1)
    return torch.where(mask, values, torch.zeros_like(values))


class DenseGoalScorer(nn.Module):
    """Score lanes, sparse goals, and densely sampled endpoint candidates.

    Lane scoring is a first-stage auxiliary task. Lanes retaining the configured
    cumulative probability mass become a second attention source for every goal;
    they never remove candidates from other lanes.
    """

    def __init__(
        self,
        hidden_dim,
        coarse_top_k,
        dense_radius_m,
        dense_spacing_m,
        max_dense_candidates,
        lane_retention_probability,
    ):
        """Initialize the official point, attention, and decoder structure.

        Args:
            hidden_dim: Scene, lane, and goal feature dimension.
            coarse_top_k: Sparse goals used as dense-grid centers.
            dense_radius_m: Half-width of each dense neighborhood.
            dense_spacing_m: Distance between dense candidates.
            max_dense_candidates: Padded dense-candidate batching limit.
            lane_retention_probability: Cumulative lane mass to retain.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.coarse_top_k = int(coarse_top_k)
        self.dense_radius_m = float(dense_radius_m)
        self.dense_spacing_m = float(dense_spacing_m)
        self.max_dense_candidates = int(max_dense_candidates)
        self.lane_retention_probability = float(lane_retention_probability)
        self._validate_parameters()

        self.goal_subgraph = DenseTNTPointSubGraph(self.hidden_dim)
        self.lane_scoring_attention = DenseTNTAttention(self.hidden_dim)
        self.goal_attention = DenseTNTAttention(self.hidden_dim)
        self.goal_decoder = DenseTNTDecoderResCat(
            input_dim=self.hidden_dim * 4,
            hidden_dim=self.hidden_dim,
            output_dim=1,
        )
        self.lane_decoder = DenseTNTDecoderResCat(
            input_dim=self.hidden_dim * 3,
            hidden_dim=self.hidden_dim,
            output_dim=1,
        )

    def _validate_parameters(self):
        """Validate dimensions, sampling limits, and retained probability mass."""
        if self.hidden_dim <= 0 or self.hidden_dim % 2:
            raise ValueError("hidden_dim must be positive and even.")
        if self.coarse_top_k <= 0 or self.max_dense_candidates <= 0:
            raise ValueError("candidate limits must be positive.")
        if self.dense_radius_m < 0.0 or self.dense_spacing_m <= 0.0:
            raise ValueError("dense sampling radius/spacing are invalid.")
        if not 0.0 < self.lane_retention_probability <= 1.0:
            raise ValueError("lane_retention_probability must be in (0, 1].")

    def _score_lanes(
        self, map_tokens, lane_mask, scene_tokens, scene_mask, target_tokens
    ):
        """Score lanes and return the dynamic cumulative-mass selection.

        Args:
            map_tokens: Pre-global map-polyline features ``[B,L,H]``.
            lane_mask: Valid lane mask ``[B,L]``.
            scene_tokens: Pre-global scene features ``[B,P,H]``.
            scene_mask: Valid scene-token mask ``[B,P]``.
            target_tokens: Post-global target features ``[B,H]``.

        Returns:
            Tuple of lane log probabilities and selected-lane mask ``[B,L]``.
        """
        attended = self.lane_scoring_attention(
            map_tokens, scene_tokens, scene_mask
        )
        target = target_tokens.unsqueeze(-2).expand_as(map_tokens)
        logits = self.lane_decoder(
            torch.cat([target, map_tokens, attended], dim=-1)
        ).squeeze(-1)
        log_probabilities = _masked_log_softmax(logits, lane_mask)
        selected = torch.zeros_like(lane_mask, dtype=torch.bool)
        for row in range(lane_mask.size(0)):
            valid = torch.nonzero(lane_mask[row], as_tuple=False).squeeze(-1)
            if valid.numel() == 0:
                continue
            ordered = valid[torch.argsort(log_probabilities[row, valid], descending=True)]
            cumulative = torch.cumsum(log_probabilities[row, ordered].exp(), dim=0)
            count = int((cumulative <= self.lane_retention_probability).sum().item())
            count = min(count + 1, int(ordered.numel()))
            selected[row, ordered[:count]] = True
        return log_probabilities, selected

    def _score_candidates(
        self,
        candidates,
        candidate_mask,
        scene_tokens,
        scene_mask,
        target_tokens,
        map_tokens,
        selected_lane_mask,
    ):
        """Return official target-conditioned scores for padded candidate goals.

        Args:
            candidates: Goal coordinates ``[B,G,2]``.
            candidate_mask: Valid-goal mask ``[B,G]``.
            scene_tokens: Pre-global scene features ``[B,P,H]``.
            scene_mask: Valid scene-token mask ``[B,P]``.
            target_tokens: Post-global target features ``[B,H]``.
            map_tokens: Pre-global map features ``[B,L,H]``.
            selected_lane_mask: Retained-lane attention mask ``[B,L]``.

        Returns:
            Normalized candidate log probabilities ``[B,G]``.
        """
        goal_features = self.goal_subgraph(candidates, target_tokens)
        scene_context = self.goal_attention(
            goal_features, scene_tokens, scene_mask
        )
        lane_context = self.goal_attention(
            goal_features, map_tokens, selected_lane_mask
        )
        target = target_tokens.unsqueeze(-2).expand_as(goal_features)
        logits = self.goal_decoder(torch.cat([
            target, goal_features, scene_context, lane_context
        ], dim=-1)).squeeze(-1)
        return _masked_log_softmax(logits, candidate_mask)

    def _densify(self, candidates, candidate_mask, coarse_log_probabilities):
        """Generate the official local grid around top sparse candidates.

        Dense neighborhoods are inserted in descending sparse-score order and
        sparse candidates are appended afterward. Duplicate removal preserves
        this priority, unlike ``torch.unique``, which sorts coordinates.

        Args:
            candidates: Sparse candidates ``[...,G,2]``.
            candidate_mask: Sparse validity mask ``[...,G]``.
            coarse_log_probabilities: Sparse log probabilities ``[...,G]``.

        Returns:
            Padded dense candidates and their validity mask.
        """
        leading_shape = candidates.shape[:-2]
        sparse_count = candidates.size(-2)
        flat_candidates = candidates.reshape(-1, sparse_count, 2)
        flat_mask = candidate_mask.reshape(-1, sparse_count)
        flat_scores = coarse_log_probabilities.reshape(-1, sparse_count)
        dense = candidates.new_zeros(
            flat_candidates.size(0), self.max_dense_candidates, 2
        )
        dense_mask = torch.zeros(
            flat_candidates.size(0), self.max_dense_candidates,
            dtype=torch.bool, device=candidates.device,
        )
        offsets = torch.arange(
            -self.dense_radius_m,
            self.dense_radius_m + self.dense_spacing_m * 0.5,
            self.dense_spacing_m,
            device=candidates.device,
            dtype=candidates.dtype,
        )
        x, y = torch.meshgrid(offsets, offsets, indexing="ij")
        grid = torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)

        for row in range(flat_candidates.size(0)):
            valid = torch.nonzero(flat_mask[row], as_tuple=False).squeeze(-1)
            if valid.numel() == 0:
                continue
            keep = min(self.coarse_top_k, int(valid.numel()))
            top = valid[torch.topk(flat_scores[row, valid], keep).indices]
            centers = (
                torch.round(flat_candidates[row, top] / self.dense_spacing_m)
                * self.dense_spacing_m
            )
            proposed = (
                centers.unsqueeze(1) + grid.unsqueeze(0)
            ).reshape(-1, 2)
            quantized = torch.round(proposed / self.dense_spacing_m).long()
            unique_quantized, inverse = torch.unique(
                quantized, dim=0, return_inverse=True
            )
            first = torch.full(
                (unique_quantized.size(0),), proposed.size(0),
                dtype=torch.long, device=proposed.device,
            )
            first.scatter_reduce_(
                0,
                inverse,
                torch.arange(proposed.size(0), device=proposed.device),
                reduce="amin",
                include_self=True,
            )
            first = torch.sort(first).values
            points = torch.cat([
                proposed[first], flat_candidates[row, valid]
            ], dim=0)[: self.max_dense_candidates]
            dense[row, : points.size(0)] = points
            dense_mask[row, : points.size(0)] = True
        return (
            dense.reshape(*leading_shape, self.max_dense_candidates, 2),
            dense_mask.reshape(*leading_shape, self.max_dense_candidates),
        )

    def forward(
        self,
        sparse_candidates,
        sparse_mask,
        scene_tokens,
        scene_mask,
        target_tokens,
        map_tokens,
        lane_mask,
        goal_lane_indices,
    ):
        """Estimate sparse and dense endpoint distributions.

        Args:
            sparse_candidates: Target-local lane points ``[B,G,2]``.
            sparse_mask: Candidate validity mask ``[B,G]``.
            scene_tokens: Pre-global scene features ``[B,P,H]``.
            scene_mask: Valid scene-token mask ``[B,P]``.
            target_tokens: Post-global target feature ``[B,H]``.
            map_tokens: Pre-global map features ``[B,L,H]``.
            lane_mask: Valid lane mask ``[B,L]``.
            goal_lane_indices: Source-lane index for each sparse goal ``[B,G]``.

        Returns:
            Candidate tensors, masks, and normalized lane/goal log scores.
        """
        lane_log_probabilities, selected_lanes = self._score_lanes(
            map_tokens, lane_mask, scene_tokens, scene_mask, target_tokens
        )
        coarse = self._score_candidates(
            sparse_candidates, sparse_mask, scene_tokens, scene_mask,
            target_tokens, map_tokens, selected_lanes,
        )
        dense_candidates, dense_mask = self._densify(
            sparse_candidates, sparse_mask, coarse
        )
        dense = self._score_candidates(
            dense_candidates, dense_mask, scene_tokens, scene_mask,
            target_tokens, map_tokens, selected_lanes,
        )
        return {
            "sparse_candidates": sparse_candidates,
            "sparse_mask": sparse_mask,
            "sparse_log_probabilities": coarse,
            "lane_log_probabilities": lane_log_probabilities,
            "lane_mask": lane_mask,
            "selected_lane_mask": selected_lanes,
            "goal_lane_indices": goal_lane_indices,
            "dense_candidates": dense_candidates,
            "dense_mask": dense_mask,
            "dense_log_probabilities": dense,
        }
