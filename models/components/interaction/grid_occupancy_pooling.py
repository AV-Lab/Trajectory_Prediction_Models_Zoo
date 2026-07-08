#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .base import InteractionEncoder


def _make_mlp(input_dim, embedding_dim, hidden_dim=None, dropout=0.0):
    if hidden_dim is None:
        return nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.ReLU(),
        )

    layers = [
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
    ]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.extend([
        nn.Linear(hidden_dim, embedding_dim),
        nn.ReLU(),
    ])
    return nn.Sequential(*layers)


class OccupancyPooling(InteractionEncoder):
    """
    Encode prepared binary occupancy-grid interaction features.
    """

    def __init__(
        self,
        grid_size=4,
        embedding_dim=32,
        hidden_dim=None,
        dropout=0.0,
    ):
        super().__init__()

        self.grid_size = int(grid_size)
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive.")
        self.num_cells = self.grid_size * self.grid_size
        self.embedding_dim = int(embedding_dim)
        self.mlp = _make_mlp(
            input_dim=self.num_cells,
            embedding_dim=self.embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, features):
        grid = features["grid"]
        agent_mask = features["agent_mask"]
        if grid.dim() != 3 or grid.size(-1) != self.num_cells:
            raise ValueError(f"occupancy grid must have shape [B, N, {self.num_cells}].")

        batch_size, num_agents = grid.shape[:2]
        flat_grid = grid.reshape(batch_size * num_agents, self.num_cells)
        embedding = self.mlp(flat_grid).view(batch_size, num_agents, self.embedding_dim)
        target_mask = agent_mask.to(device=grid.device, dtype=embedding.dtype).unsqueeze(-1)
        return embedding * target_mask
