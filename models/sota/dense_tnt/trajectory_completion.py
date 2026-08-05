#!/usr/bin/env python3
"""Official DenseTNT goal-conditioned trajectory completion decoder."""

import torch
import torch.nn as nn

from .layers import DenseTNTAttention, DenseTNTDecoderResCat, DenseTNTMLP


class TrajectoryCompletion(nn.Module):
    """Complete one direct trajectory for every selected endpoint."""

    def __init__(self, hidden_dim, pred_len):
        """Initialize the three-layer goal encoder and residual decoder.

        Args:
            hidden_dim: Scene and goal feature dimension.
            pred_len: Number of future trajectory positions.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.pred_len = int(pred_len)
        self._validate_parameters()
        self.goal_embedding = nn.Sequential(
            DenseTNTMLP(2, self.hidden_dim),
            DenseTNTMLP(self.hidden_dim, self.hidden_dim),
            DenseTNTMLP(self.hidden_dim, self.hidden_dim),
        )
        self.scene_attention = DenseTNTAttention(self.hidden_dim)
        self.decoder = DenseTNTDecoderResCat(
            input_dim=self.hidden_dim * 3,
            hidden_dim=self.hidden_dim,
            output_dim=self.pred_len * 2,
        )

    def _validate_parameters(self):
        """Validate completion dimensions."""
        if self.hidden_dim <= 0 or self.pred_len <= 0:
            raise ValueError("hidden_dim and pred_len must be positive.")

    def forward(
        self, goals, scene_tokens, scene_mask, target_tokens, enforce_endpoint
    ):
        """Decode trajectories for all supplied goals in parallel.

        Args:
            goals: Target-local endpoints ``[B,K,2]``.
            scene_tokens: Pre-global scene features ``[B,P,H]``.
            scene_mask: Valid scene-token mask ``[B,P]``.
            target_tokens: Post-global target features ``[B,H]``.
            enforce_endpoint: Whether the final decoded position is replaced by
                its conditioning goal during inference.

        Returns:
            Point trajectories shaped ``[B,K,pred_len,2]``.
        """
        goal_features = self.goal_embedding(goals)
        scene_context = self.scene_attention(
            goal_features, scene_tokens.detach(), scene_mask
        )
        target = target_tokens.detach().unsqueeze(-2).expand_as(goal_features)
        trajectories = self.decoder(torch.cat([
            target, goal_features, scene_context
        ], dim=-1)).reshape(*goals.shape[:-1], self.pred_len, 2)
        if enforce_endpoint:
            trajectories = trajectories.clone()
            trajectories[..., -1, :] = goals
        return trajectories
