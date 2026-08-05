#!/usr/bin/env python3
"""Temporal complete-graph construction for MTP-GO."""

import torch
import torch.nn as nn


class MTPGOGraphPreprocessor(nn.Module):
    """Build observed temporal graphs and a leakage-free decoder graph.

    MTP-GO uses a complete agent graph at every observation timestep. Agents
    without a valid state at a timestep are excluded from that graph. The
    decoder graph is the complete graph over agents present at the final
    observation and is frozen for the entire prediction horizon.
    """

    def __init__(self, include_self_edges):
        """Initialize graph construction.

        Args:
            include_self_edges: Whether valid nodes connect to themselves.

        Returns:
            None.
        """
        super().__init__()
        self.include_self_edges = bool(include_self_edges)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate graph parameters.

        Args:
            None.

        Returns:
            None.
        """
        return None

    def forward(self, positions, observation_mask, agent_mask):
        """Construct dense graph masks and pairwise distances.

        Args:
            positions: Shared-frame positions shaped ``[B,N,T,2]``.
            observation_mask: Valid observation mask shaped ``[B,N,T]``.
            agent_mask: Agents present at prediction time shaped ``[B,N]``.

        Returns:
            Dictionary containing observed adjacency ``[B,T,N,N]``, observed
            distances ``[B,T,N,N]``, frozen decoder adjacency ``[B,N,N]``,
            and node masks. Adjacency axes are receiver then source.
        """
        if positions.dim() != 4 or positions.size(-1) < 2:
            raise ValueError("positions must have shape [B,N,T,D], D >= 2.")
        if observation_mask.shape != positions.shape[:-1]:
            raise ValueError("observation_mask must match positions [B,N,T].")
        if agent_mask.shape != positions.shape[:2]:
            raise ValueError("agent_mask must match positions [B,N].")

        positions = positions[..., :2]
        finite = torch.isfinite(positions).all(dim=-1)
        node_mask = observation_mask.to(torch.bool) & finite
        node_mask = node_mask & agent_mask.to(torch.bool).unsqueeze(-1)
        temporal_nodes = node_mask.permute(0, 2, 1)
        adjacency = temporal_nodes.unsqueeze(-1) & temporal_nodes.unsqueeze(-2)
        if not self.include_self_edges:
            identity = torch.eye(
                positions.size(1),
                dtype=torch.bool,
                device=positions.device,
            )
            adjacency = adjacency & ~identity.view(1, 1, *identity.shape)

        temporal_positions = positions.permute(0, 2, 1, 3)
        distances = torch.cdist(temporal_positions, temporal_positions)
        distances = torch.where(adjacency, distances, torch.zeros_like(distances))

        decoder_nodes = agent_mask.to(torch.bool) & node_mask[..., -1]
        decoder_adjacency = (
            decoder_nodes.unsqueeze(-1) & decoder_nodes.unsqueeze(-2)
        )
        if not self.include_self_edges:
            identity = torch.eye(
                positions.size(1),
                dtype=torch.bool,
                device=positions.device,
            )
            decoder_adjacency = decoder_adjacency & ~identity.unsqueeze(0)
        return {
            "observation_adjacency": adjacency,
            "observation_distances": distances,
            "observation_node_mask": temporal_nodes,
            "decoder_adjacency": decoder_adjacency,
            "decoder_node_mask": decoder_nodes,
        }
