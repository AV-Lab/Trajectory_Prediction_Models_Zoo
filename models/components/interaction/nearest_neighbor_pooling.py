#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .base import InteractionEncoder


class NearestNeighborPooling(InteractionEncoder):
    """
    Encode and max-pool an unordered set of pairwise neighbor features.
    """

    def __init__(
        self,
        embedding_dim,
        hidden_dim,
        dropout,
        include_displacements,
    ):
        """Initialize the shared neighbor encoder.

        Args:
            embedding_dim: Dimension of the pooled per-agent representation.
            hidden_dim: Optional hidden width before neighbor embeddings.
            dropout: Dropout probability after hidden activation.
            include_displacements: Whether input features include displacement.

        Returns:
            None.
        """
        super().__init__()

        self.embedding_dim = int(embedding_dim)
        self.include_displacements = bool(include_displacements)
        self.hidden_dim = (
            None if hidden_dim is None else int(hidden_dim)
        )
        self.dropout = float(dropout)
        self._validate_parameters()

        self.feature_dim = 4 if self.include_displacements else 2
        layers = []
        if self.hidden_dim is not None:
            layers.extend([
                nn.Linear(self.feature_dim, self.hidden_dim),
                nn.ReLU(),
            ])
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            layers.extend([
                nn.Linear(self.hidden_dim, self.embedding_dim),
                nn.ReLU(),
            ])
        else:
            layers.extend([
                nn.Linear(self.feature_dim, self.embedding_dim),
                nn.ReLU(),
            ])
        self.neighbor_embedding = nn.Sequential(*layers)

    def _validate_parameters(self):
        """Validate configured neighbor-pooling parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if self.hidden_dim is not None and self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive when provided.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def forward(self, interaction_features):
        """Embed neighbors independently and perform masked max pooling.

        Args:
            interaction_features: Dictionary containing ``features`` shaped
                ``[B, N, K, F]``, ``neighbor_mask`` shaped ``[B, N, K]``,
                ``agent_mask`` shaped ``[B, N]``, and positions ``[B, N, 2]``.

        Returns:
            Permutation-invariant per-agent embeddings ``[B, N, embedding_dim]``.
        """
        features = interaction_features["features"]
        neighbor_mask = interaction_features["neighbor_mask"].to(
            device=features.device,
            dtype=torch.bool,
        )
        agent_mask = interaction_features["agent_mask"]
        positions = interaction_features["positions"]

        if features.dim() != 4 or features.size(-1) != self.feature_dim:
            raise ValueError(
                "pairwise features must have shape "
                f"[B, N, K, {self.feature_dim}]."
            )
        if neighbor_mask.shape != features.shape[:-1]:
            raise ValueError(
                "neighbor_mask must match pairwise features.shape[:-1]."
            )

        embedded = self.neighbor_embedding(features)
        masked = embedded.masked_fill(
            ~neighbor_mask.unsqueeze(-1),
            torch.finfo(embedded.dtype).min,
        )
        pooled = masked.max(dim=-2).values
        has_neighbor = neighbor_mask.any(dim=-1)
        pooled = torch.where(
            has_neighbor.unsqueeze(-1),
            pooled,
            torch.zeros_like(pooled),
        )

        target_mask = (
            agent_mask.to(device=positions.device, dtype=torch.bool)
            & torch.isfinite(positions).all(dim=-1)
        )
        return pooled * target_mask.to(dtype=pooled.dtype).unsqueeze(-1)
