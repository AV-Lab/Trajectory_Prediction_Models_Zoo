#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .base import InteractionEncoder


class NearestNeighborPooling(InteractionEncoder):
    """
    Encode prepared nearest-neighbor pairwise interaction features.
    """

    def __init__(
        self,
        max_neighbors=4,
        embedding_dim=32,
        hidden_dim=None,
        dropout=0.0,
        include_displacements=True,
    ):
        super().__init__()

        self.max_neighbors = int(max_neighbors)
        if self.max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive.")
        self.embedding_dim = int(embedding_dim)
        self.include_displacements = bool(include_displacements)

        self.feature_dim = 4 if self.include_displacements else 2
        if hidden_dim is None:
            neighbor_embedding_dim = max(1, self.embedding_dim // self.max_neighbors)
        else:
            neighbor_embedding_dim = int(hidden_dim)
        self.neighbor_embedding_dim = neighbor_embedding_dim

        layers = [
            nn.Linear(self.feature_dim, self.neighbor_embedding_dim),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.neighbor_embedding = nn.Sequential(*layers)

        flat_dim = self.max_neighbors * self.neighbor_embedding_dim
        if flat_dim == self.embedding_dim:
            self.output_projection = nn.Identity()
        else:
            self.output_projection = nn.Sequential(
                nn.Linear(flat_dim, self.embedding_dim),
                nn.ReLU(),
            )

    def forward(self, interaction_features):
        features = interaction_features["features"]
        neighbor_mask = interaction_features["neighbor_mask"].unsqueeze(-1).to(dtype=features.dtype)
        agent_mask = interaction_features["agent_mask"]
        positions = interaction_features["positions"]

        expected = (self.max_neighbors, self.feature_dim)
        if features.dim() != 4 or features.shape[-2:] != expected:
            raise ValueError(
                f"pairwise features must have shape [B, N, {self.max_neighbors}, {self.feature_dim}]."
            )

        features = features * neighbor_mask

        batch_size, num_agents = positions.shape[:2]
        embedded = self.neighbor_embedding(features)
        embedded = embedded * neighbor_mask

        flat = embedded.reshape(batch_size * num_agents, -1)
        output = self.output_projection(flat).view(batch_size, num_agents, self.embedding_dim)

        target_mask = (
            agent_mask.to(device=positions.device, dtype=torch.bool)
            & torch.isfinite(positions).all(dim=-1)
        )
        return output * target_mask.to(dtype=output.dtype).unsqueeze(-1)
