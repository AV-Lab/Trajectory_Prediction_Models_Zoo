#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pairwise_builder import PairwiseNeighborBuilder


class PairwiseFeaturePreprocessor(nn.Module):
    """
    Build nearest-neighbor pairwise interaction features.

    Consumes:
        positions: [N, D] where D >= 2
        agent_mask: [N]
        displacements: optional [N, D] where D >= 2

    Produces:
        {
            "features": [N, K, 2 or 4],
            "neighbor_mask": [N, K],
            "agent_mask": [N],
            "positions": [N, 2],
        }
    """

    def __init__(
        self,
        max_neighbors,
        radius,
        normalize_positions,
        include_displacements,
        displacement_mode,
        normalize_displacements,
        eps,
    ):
        """Initialize pairwise feature construction.

        Args:
            max_neighbors: Maximum retained neighbors per target.
            radius: Maximum neighbor distance in input coordinates.
            normalize_positions: Divide relative positions by ``radius``.
            include_displacements: Append displacement features when true.
            displacement_mode: Use relative or raw neighbor displacement.
            normalize_displacements: Unit-normalize displacement features.
            eps: Numerical epsilon used by displacement normalization.

        Returns:
            None.
        """
        super().__init__()

        self.builder = PairwiseNeighborBuilder(
            max_neighbors=max_neighbors,
            radius=radius,
        )
        self.max_neighbors = int(max_neighbors)
        self.radius = float(radius)
        self.normalize_positions = bool(normalize_positions)
        self.include_displacements = bool(include_displacements)
        self.displacement_mode = displacement_mode
        self.normalize_displacements = bool(normalize_displacements)
        self.eps = float(eps)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured pairwise-feature parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")

    @property
    def feature_dim(self):
        """Return the number of features per selected neighbor."""
        return 4 if self.include_displacements else 2

    def _displacement_features(self, neighbors):
        """Return configured displacement features for selected neighbors.

        Args:
            neighbors: Pairwise neighbor assignments with displacement tensors.

        Returns:
            Displacement features shaped ``[N, K, 2]``.
        """
        if self.displacement_mode == "neighbor":
            values = neighbors.neighbor_displacements
        else:
            values = neighbors.relative_displacements

        if values is None:
            raise ValueError(
                "PairwiseFeaturePreprocessor requires displacements when "
                "include_displacements=True."
            )

        if self.normalize_displacements:
            values = F.normalize(values, p=2, dim=-1, eps=self.eps)

        return values

    def forward(self, positions, agent_mask, displacements=None, hidden_states=None):
        """Build normalized pairwise features for one scene.

        Args:
            positions: Agent positions shaped ``[N, D]`` with ``D >= 2``.
            agent_mask: Valid-agent mask shaped ``[N]``.
            displacements: Optional agent displacements shaped ``[N, D]``.
            hidden_states: Unused compatibility input.

        Returns:
            Dictionary containing pairwise features ``[N, K, F]``, neighbor
            and agent masks, and sanitized two-dimensional positions.
        """
        if self.include_displacements and displacements is None:
            raise ValueError(
                "PairwiseFeaturePreprocessor requires displacements unless "
                "include_displacements=False."
            )

        neighbors = self.builder(
            positions=positions,
            agent_mask=agent_mask,
            displacements=displacements if self.include_displacements else None,
        )

        relative_positions = neighbors.relative_positions
        if self.normalize_positions:
            relative_positions = relative_positions / self.radius

        features = [relative_positions]
        if self.include_displacements:
            features.append(self._displacement_features(neighbors))
        features = torch.cat(features, dim=-1)

        neighbor_mask = neighbors.neighbor_mask.unsqueeze(-1).to(dtype=features.dtype)
        features = features * neighbor_mask

        return {
            "features": features,
            "neighbor_mask": neighbors.neighbor_mask,
            "agent_mask": neighbors.agent_mask,
            "positions": positions[:, :2],
        }
