#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch.nn as nn

from .base import InteractionEncoder


def _make_mlp(
    input_dim,
    embedding_dim,
    hidden_dim,
    dropout,
):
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


class GridEncoder(InteractionEncoder):
    """Encode fixed-size numeric interaction grids with an MLP."""

    def __init__(
        self,
        grid_size,
        cell_feature_dim,
        embedding_dim,
        hidden_dim,
        dropout,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.num_cells = self.grid_size * self.grid_size
        self.cell_feature_dim = int(cell_feature_dim)
        self.embedding_dim = int(embedding_dim)
        self.input_dim = self.num_cells * self.cell_feature_dim
        self.hidden_dim = (
            None if hidden_dim is None else int(hidden_dim)
        )
        self.dropout = float(dropout)
        self._validate_parameters()
        self.mlp = _make_mlp(
            input_dim=self.input_dim,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        )

    def _validate_parameters(self):
        """Validate configured grid-encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive.")
        if self.cell_feature_dim <= 0:
            raise ValueError("cell_feature_dim must be positive.")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if self.hidden_dim is not None and self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive when provided.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def _validate_grid(self, grid):
        expected_tail = (
            (self.num_cells,)
            if self.cell_feature_dim == 1
            else (self.num_cells, self.cell_feature_dim)
        )
        if grid.dim() < 3 or grid.shape[2:] != expected_tail:
            dimensions = ", ".join(str(value) for value in expected_tail)
            raise ValueError(
                "interaction grid must have shape "
                f"[B, N, {dimensions}]."
            )

    def forward(self, features):
        grid = features["grid"]
        agent_mask = features["agent_mask"]
        self._validate_grid(grid)

        batch_size, num_agents = grid.shape[:2]
        flat_grid = grid.reshape(
            batch_size * num_agents,
            self.input_dim,
        )
        embedding = self.mlp(flat_grid).view(
            batch_size,
            num_agents,
            self.embedding_dim,
        )
        target_mask = agent_mask.to(
            device=grid.device,
            dtype=embedding.dtype,
        ).unsqueeze(-1)
        return embedding * target_mask
