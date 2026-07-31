#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .base import InteractionEncoder


class SocialPooling(InteractionEncoder):
    """Embed each flattened SocialLSTM hidden-state grid.

    The encoder implements the paper's social-tensor embedding: concatenate
    all cell states, apply one learned projection, and apply ReLU. Spatial
    assignment and hidden-state summation remain in the preprocessor.
    """

    def __init__(
        self,
        grid_size,
        hidden_state_dim,
        embedding_dim,
    ):
        """Initialize the social-tensor projection.

        Args:
            grid_size: Number of cells along each grid axis.
            hidden_state_dim: Number of hidden features stored per cell.
            embedding_dim: Size of the resulting social feature per agent.

        Returns:
            None.
        """
        super().__init__()

        self.grid_size = int(grid_size)
        self.num_cells = self.grid_size * self.grid_size
        self.hidden_state_dim = int(hidden_state_dim)
        self.embedding_dim = int(embedding_dim)
        self._validate_parameters()
        self.embedding = nn.Sequential(
            nn.Linear(
                self.num_cells * self.hidden_state_dim,
                self.embedding_dim,
            ),
            nn.ReLU(),
        )

    def _validate_parameters(self):
        """Validate configured social-pooling parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive.")

    def forward(self, features):
        """Encode batched social grids.

        Args:
            features: Dictionary containing ``grid`` shaped
                ``[B, N, grid_size * grid_size, hidden_state_dim]`` and
                ``agent_mask`` shaped ``[B, N]``.

        Returns:
            Masked social embeddings shaped ``[B, N, embedding_dim]``.
        """
        grid = features["grid"]
        agent_mask = features["agent_mask"]
        expected_shape = (self.num_cells, self.hidden_state_dim)
        if grid.dim() != 4 or grid.shape[-2:] != expected_shape:
            raise ValueError(
                "social grid must have shape "
                f"[B, N, {self.num_cells}, {self.hidden_state_dim}]."
            )

        batch_size, num_agents = grid.shape[:2]
        flat_grid = grid.reshape(batch_size * num_agents, -1)
        embedding = self.embedding(flat_grid).view(
            batch_size,
            num_agents,
            self.embedding_dim,
        )
        target_mask = agent_mask.to(
            device=grid.device,
            dtype=embedding.dtype,
        ).unsqueeze(-1)
        return embedding * target_mask
