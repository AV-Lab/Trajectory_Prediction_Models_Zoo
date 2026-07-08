#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pairwise_builder import PairwiseNeighborBuilder


class PairwiseNeighborPreprocessor(nn.Module):
    """
    Build nearest-neighbor pairwise interaction features.

    Consumes:
        positions: [B, N, 2]
        agent_mask: [B, N]
        displacements: optional [B, N, 2]

    Produces:
        {
            "features": [B, N, K, 2 or 4],
            "neighbor_mask": [B, N, K],
            "agent_mask": [B, N],
            "positions": [B, N, 2],
        }
    """

    VALID_DISPLACEMENT_MODES = {"relative", "neighbor"}

    def __init__(
        self,
        max_neighbors=4,
        include_displacements=True,
        displacement_mode="relative",
        normalize_displacements=False,
        eps=1e-8,
    ):
        super().__init__()

        if displacement_mode not in self.VALID_DISPLACEMENT_MODES:
            valid = ", ".join(sorted(self.VALID_DISPLACEMENT_MODES))
            raise ValueError(f"displacement_mode must be one of: {valid}.")

        self.builder = PairwiseNeighborBuilder(max_neighbors=max_neighbors)
        self.max_neighbors = int(max_neighbors)
        self.include_displacements = bool(include_displacements)
        self.displacement_mode = displacement_mode
        self.normalize_displacements = bool(normalize_displacements)
        self.eps = float(eps)

    @property
    def feature_dim(self):
        return 4 if self.include_displacements else 2

    def _displacement_features(self, neighbors):
        if self.displacement_mode == "neighbor":
            values = neighbors.neighbor_displacements
        else:
            values = neighbors.relative_displacements

        if values is None:
            raise ValueError(
                "PairwiseNeighborPreprocessor requires displacements when include_displacements=True."
            )

        if self.normalize_displacements:
            values = F.normalize(values, p=2, dim=-1, eps=self.eps)

        return values

    def forward(self, positions, agent_mask, displacements=None, hidden_states=None):
        if self.include_displacements and displacements is None:
            raise ValueError(
                "PairwiseNeighborPreprocessor requires displacements unless include_displacements=False."
            )

        neighbors = self.builder(
            positions=positions,
            agent_mask=agent_mask,
            displacements=displacements if self.include_displacements else None,
        )

        features = [neighbors.relative_positions]
        if self.include_displacements:
            features.append(self._displacement_features(neighbors))
        features = torch.cat(features, dim=-1)

        neighbor_mask = neighbors.neighbor_mask.unsqueeze(-1).to(dtype=features.dtype)
        features = features * neighbor_mask

        return {
            "features": features,
            "neighbor_mask": neighbors.neighbor_mask,
            "agent_mask": agent_mask.to(device=positions.device, dtype=torch.bool),
            "positions": positions,
        }
