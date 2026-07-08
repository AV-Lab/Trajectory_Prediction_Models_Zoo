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


class SocialPooling(InteractionEncoder):
    """
    Encode prepared hidden-state social-grid features.
    """

    def __init__(
        self,
        grid_size=4,
        hidden_state_dim=64,
        embedding_dim=32,
        hidden_dim=None,
        dropout=0.0,
    ):
        super().__init__()

        self.grid_size = int(grid_size)
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive.")
        self.num_cells = self.grid_size * self.grid_size
        self.hidden_state_dim = int(hidden_state_dim)
        self.embedding_dim = int(embedding_dim)
        self.mlp = _make_mlp(
            input_dim=self.num_cells * self.hidden_state_dim,
            embedding_dim=self.embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, features):
        grid = features["grid"]
        agent_mask = features["agent_mask"]
        expected_shape = (self.num_cells, self.hidden_state_dim)
        if grid.dim() != 4 or grid.shape[-2:] != expected_shape:
            raise ValueError(f"social grid must have shape [B, N, {self.num_cells}, {self.hidden_state_dim}].")

        batch_size, num_agents = grid.shape[:2]
        flat_grid = grid.reshape(batch_size * num_agents, -1)
        embedding = self.mlp(flat_grid).view(batch_size, num_agents, self.embedding_dim)
        target_mask = agent_mask.to(device=grid.device, dtype=embedding.dtype).unsqueeze(-1)
        return embedding * target_mask
