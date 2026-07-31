#!/usr/bin/env python3
"""Generic geometric topology construction for one agent scene."""

import torch
import torch.nn as nn


class TopologicalGraphPreprocessor(nn.Module):
    """Construct a sparse agent-interaction graph without encoding its nodes.

    The input agent indexing is preserved. Invalid agents remain represented
    by ``node_mask`` but never participate in an edge. Every edge is directed
    from ``edge_index[0]`` to the receiving agent in ``edge_index[1]``.
    """

    def __init__(self, topology, radius, max_neighbors):
        """Initialize scene-topology construction.

        Args:
            topology: Connection rule: ``fully_connected``, ``radius``, or
                ``knn``.
            radius: Maximum connection distance for ``radius`` topology.
            max_neighbors: Number of incoming neighbours retained by ``knn``.

        Returns:
            None.
        """
        super().__init__()
        self.topology = str(topology)
        self.radius = float(radius)
        self.max_neighbors = int(max_neighbors)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured topology parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.radius <= 0.0:
            raise ValueError("radius must be positive.")
        if self.max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive.")

    @staticmethod
    def _empty_graph(positions, node_mask):
        """Create an empty topology on the same device as the input.

        Args:
            positions: Position tensor used for device and dtype selection.
            node_mask: Valid-node mask shaped ``[N]``.

        Returns:
            Dictionary containing empty edge tensors and ``node_mask``.
        """
        return {
            "edge_index": torch.empty(
                2,
                0,
                dtype=torch.long,
                device=positions.device,
            ),
            "edge_attributes": positions.new_empty(0, 3),
            "edge_mask": torch.empty(
                0,
                dtype=torch.bool,
                device=positions.device,
            ),
            "node_mask": node_mask,
        }

    def forward(self, positions, agent_mask):
        """Construct one scene's sparse geometric interaction topology.

        Args:
            positions: Current agent positions shaped ``[N,D]``, ``D >= 2``.
            agent_mask: Valid-agent mask shaped ``[N]``.

        Returns:
            Dictionary with ``edge_index [2,E]``, relative-position and
            distance ``edge_attributes [E,3]``, ``edge_mask [E]``, and
            ``node_mask [N]``. Self edges are excluded.
        """
        if positions.dim() != 2 or positions.size(-1) < 2:
            raise ValueError(
                "positions must have shape [N,D] with D >= 2."
            )
        if agent_mask.dim() != 1 or agent_mask.shape != positions.shape[:1]:
            raise ValueError("agent_mask must have shape [N].")

        positions_2d = positions[:, :2]
        finite = torch.isfinite(positions_2d).all(dim=-1)
        node_mask = (
            agent_mask.to(device=positions.device, dtype=torch.bool) & finite
        )
        valid_indices = node_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid_indices.numel() < 2:
            return self._empty_graph(positions_2d, node_mask)

        valid_positions = positions_2d[valid_indices]
        distances = torch.cdist(valid_positions, valid_positions)
        candidate = ~torch.eye(
            valid_indices.numel(),
            dtype=torch.bool,
            device=positions.device,
        )

        if self.topology == "radius":
            candidate = candidate & (distances <= self.radius)
        elif self.topology == "knn":
            neighbor_count = min(
                self.max_neighbors,
                valid_indices.numel() - 1,
            )
            masked_distances = distances.masked_fill(
                ~candidate,
                float("inf"),
            )
            nearest = torch.topk(
                masked_distances,
                k=neighbor_count,
                dim=-1,
                largest=False,
            ).indices
            candidate = torch.zeros_like(candidate)
            candidate.scatter_(1, nearest, True)

        receiver_local, source_local = candidate.nonzero(as_tuple=True)
        source = valid_indices[source_local]
        receiver = valid_indices[receiver_local]
        edge_index = torch.stack([source, receiver], dim=0)
        relative = positions_2d[source] - positions_2d[receiver]
        edge_distance = torch.linalg.norm(relative, dim=-1, keepdim=True)
        edge_attributes = torch.cat([relative, edge_distance], dim=-1)
        return {
            "edge_index": edge_index,
            "edge_attributes": edge_attributes,
            "edge_mask": torch.ones(
                edge_index.size(1),
                dtype=torch.bool,
                device=positions.device,
            ),
            "node_mask": node_mask,
        }
