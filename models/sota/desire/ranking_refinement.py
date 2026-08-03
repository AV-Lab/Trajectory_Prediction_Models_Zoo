#!/usr/bin/env python3
"""IOC-style candidate ranking and refinement for DESIRE."""

import torch
import torch.nn as nn

from .scene_context_fusion import DESIRESceneContextFusion


class DESIRERankingRefinement(nn.Module):
    """Score complete candidates and regress full-horizon corrections.

    A shared Scene Context Fusion module supplies every Decoder2 GRU step.
    Rewards are projected from every hidden state and summed over time, while
    a distinct projection maps the final hidden state to one correction vector
    for the complete trajectory.
    """

    def __init__(
        self,
        hidden_dim,
        velocity_embedding_dim,
        map_dim,
        use_interaction,
        radial_boundaries,
        angular_bins,
        interaction_chunk_size,
        pred_len,
        input_dim,
    ):
        """Initialize SCF, Decoder2, reward, and refinement projections.

        Args:
            hidden_dim: Past-encoding and Decoder2 hidden width.
            velocity_embedding_dim: SCF velocity feature width.
            map_dim: Static raster feature width; zero disables scene context.
            use_interaction: Whether to use log-polar interaction pooling.
            radial_boundaries: Outer radii of log-polar pooling rings.
            angular_bins: Number of log-polar angular sectors.
            interaction_chunk_size: Target candidates processed together.
            pred_len: Number of future trajectory points.
            input_dim: Coordinate dimension, required to be two.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self._validate_parameters()
        self.context_fusion = DESIRESceneContextFusion(
            hidden_dim=self.hidden_dim,
            velocity_embedding_dim=velocity_embedding_dim,
            map_dim=map_dim,
            use_interaction=use_interaction,
            radial_boundaries=radial_boundaries,
            angular_bins=angular_bins,
            interaction_chunk_size=interaction_chunk_size,
        )
        self.decoder = nn.GRUCell(
            self.context_fusion.output_dim,
            self.hidden_dim,
        )
        self.reward_projection = nn.Linear(self.hidden_dim, 1)
        self.refinement_projection = nn.Linear(
            self.hidden_dim,
            self.pred_len * self.input_dim,
        )

    def _validate_parameters(self):
        """Validate ranker dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.hidden_dim <= 0 or self.pred_len <= 0:
            raise ValueError("DESIRE ranker dimensions must be positive.")
        if self.input_dim != 2:
            raise ValueError("DESIRE supports two-dimensional trajectories.")

    def forward(
        self,
        candidates,
        past_encoding,
        last_position,
        agent_mask,
        map_features=None,
        map_frame=None,
    ):
        """Score candidates and predict one correction per future point.

        Args:
            candidates: Relative candidate positions ``[B,N,K,T,2]``.
            past_encoding: Encoder1 features ``[B,N,H]``.
            last_position: World trajectory anchors ``[B,N,2]``.
            agent_mask: Valid agents ``[B,N]``.
            map_features: Optional encoded global raster ``[B,C,H,W]``.
            map_frame: Optional world-to-raster transformation dictionary.

        Returns:
            Dictionary with ``scores [B,N,K]`` and relative-coordinate
            ``refinements [B,N,K,T,2]``.
        """
        if candidates.dim() != 5 or candidates.shape[-2:] != (
            self.pred_len,
            self.input_dim,
        ):
            raise ValueError(
                "DESIRE candidates need shape [B,N,K,pred_len,2]."
            )
        if past_encoding.shape != (
            *candidates.shape[:2],
            self.hidden_dim,
        ):
            raise ValueError("DESIRE past encoding has the wrong shape.")
        if last_position.shape != (*candidates.shape[:2], self.input_dim):
            raise ValueError("DESIRE last_position has the wrong shape.")
        if agent_mask.shape != candidates.shape[:2]:
            raise ValueError("DESIRE agent_mask has the wrong shape.")

        batch_size, num_agents, num_samples = candidates.shape[:3]
        hidden = past_encoding.unsqueeze(2).expand(
            -1, -1, num_samples, -1
        ).contiguous()
        world = candidates + last_position.unsqueeze(2).unsqueeze(3)
        previous = last_position.unsqueeze(2).expand(
            -1, -1, num_samples, -1
        )
        valid = agent_mask.to(dtype=torch.bool).unsqueeze(-1).expand(
            -1, -1, num_samples
        ).reshape(-1, 1)
        rewards = []
        for step in range(self.pred_len):
            current = world[..., step, :]
            context = self.context_fusion(
                positions=current,
                previous_positions=previous,
                hidden=hidden,
                agent_mask=agent_mask,
                map_features=map_features,
                map_frame=map_frame,
            )
            flat_hidden = hidden.reshape(-1, self.hidden_dim)
            updated = self.decoder(
                context.reshape(-1, self.context_fusion.output_dim),
                flat_hidden,
            )
            flat_hidden = torch.where(valid, updated, flat_hidden)
            hidden = flat_hidden.view(
                batch_size, num_agents, num_samples, self.hidden_dim
            )
            reward = self.reward_projection(hidden).squeeze(-1)
            reward = torch.where(
                agent_mask.unsqueeze(-1), reward, torch.zeros_like(reward)
            )
            rewards.append(reward)
            previous = current

        scores = torch.stack(rewards, dim=-1).sum(dim=-1)
        refinements = self.refinement_projection(hidden).view(
            batch_size,
            num_agents,
            num_samples,
            self.pred_len,
            self.input_dim,
        )
        refinements = refinements * agent_mask.to(
            dtype=refinements.dtype
        ).view(batch_size, num_agents, 1, 1, 1)
        return {"scores": scores, "refinements": refinements}
