#!/usr/bin/env python3
"""Dense spatial-agent graph construction for GRIP++."""

import torch
import torch.nn as nn


class GRIPGraphPreprocessor(nn.Module):
    """Construct GRIP++'s binary direct-neighbour graph for one scene.

    The graph contains one node per agent. It is computed from the agents'
    final observed absolute positions and is later shared across every
    observed timestamp by the GRIP++ graph encoder. Invalid agents retain
    their indices but have no edges.

    Args:
        radius: Maximum distance for a direct undirected connection.

    Input:
        positions: Agent positions shaped ``[N,D]``, with ``D >= 2``.
        agent_mask: Valid-agent mask shaped ``[N]``.

    Returns:
        Dictionary containing ``spatial_adjacency [N,N]`` and
        ``node_mask [N]``.
    """

    def __init__(self, radius):
        """Initialize the spatial-neighbour threshold.

        Args:
            radius: Maximum direct-neighbour distance.

        Returns:
            None.
        """
        super().__init__()
        self.radius = float(radius)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate the configured graph radius.

        Args:
            None.

        Returns:
            None.
        """
        if self.radius <= 0.0:
            raise ValueError("radius must be positive.")

    def forward(self, positions, agent_mask):
        """Build the direct spatial adjacency for one scene.

        Args:
            positions: Agent positions shaped ``[N,D]``, ``D >= 2``.
            agent_mask: Valid-agent mask shaped ``[N]``.

        Returns:
            Dictionary with binary ``spatial_adjacency [N,N]`` and Boolean
            ``node_mask [N]``. The adjacency excludes self-connections.
        """
        if positions.dim() != 2 or positions.size(-1) < 2:
            raise ValueError("positions must have shape [N,D] with D >= 2.")
        if agent_mask.dim() != 1 or agent_mask.shape != positions.shape[:1]:
            raise ValueError("agent_mask must have shape [N].")

        positions_2d = positions[:, :2]
        finite = torch.isfinite(positions_2d).all(dim=-1)
        node_mask = (
            agent_mask.to(device=positions.device, dtype=torch.bool) & finite
        )
        distances = torch.cdist(positions_2d, positions_2d)
        valid_pairs = node_mask[:, None] & node_mask[None, :]
        not_self = ~torch.eye(
            positions.size(0),
            device=positions.device,
            dtype=torch.bool,
        )
        spatial_adjacency = (
            (distances < self.radius) & valid_pairs & not_self
        ).to(dtype=positions.dtype)
        return {
            "spatial_adjacency": spatial_adjacency,
            "node_mask": node_mask,
        }
