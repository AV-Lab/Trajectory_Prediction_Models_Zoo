#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn


def _masked_max(values, mask, dim):
    """Max-pool valid values and return zero when a group is empty."""
    mask = mask.to(device=values.device, dtype=torch.bool)
    value_dim = dim if dim >= 0 else values.dim() + dim
    masked = values.masked_fill(
        ~mask.unsqueeze(-1),
        torch.finfo(values.dtype).min,
    )
    pooled = masked.max(dim=value_dim).values
    # The mask has no trailing feature axis, so the vector axis keeps the same
    # absolute index that it has in ``values``.
    has_value = mask.any(dim=value_dim).unsqueeze(-1)
    return torch.where(has_value, pooled, torch.zeros_like(pooled))


class LocalSubgraphLayer(nn.Module):
    """One VectorNet local layer: node MLP, masked max, and concatenation."""

    def __init__(self, input_dim, output_dim, dropout=0.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.dropout = float(dropout)
        self._validate_parameters()

        encoded_dim = self.output_dim // 2
        layers = [
            nn.Linear(self.input_dim, encoded_dim),
            nn.LayerNorm(encoded_dim),
            nn.ReLU(),
        ]
        if self.dropout > 0.0:
            layers.append(nn.Dropout(self.dropout))
        self.node_mlp = nn.Sequential(*layers)

    def _validate_parameters(self):
        """Validate configured local-layer parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.output_dim <= 0 or self.output_dim % 2 != 0:
            raise ValueError("output_dim must be a positive even number.")

    def forward(self, node_features, vector_mask):
        encoded = self.node_mlp(node_features)
        pooled = _masked_max(encoded, vector_mask, dim=-2)
        pooled = pooled.unsqueeze(-2).expand_as(encoded)
        output = torch.cat([encoded, pooled], dim=-1)
        return output * vector_mask.unsqueeze(-1).to(dtype=output.dtype)


class LocalSubgraph(nn.Module):
    """
    Encode every polyline independently into one fixed-dimensional token.

    Inputs may have arbitrary leading dimensions followed by ``[K, F]``.
    ``vector_mask`` has the matching leading dimensions followed by ``[K]``.
    """

    def __init__(
        self,
        input_dim,
        output_dim=128,
        num_layers=3,
        dropout=0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()

        layers = []
        current_dim = self.input_dim
        for _ in range(self.num_layers):
            layers.append(
                LocalSubgraphLayer(
                    input_dim=current_dim,
                    output_dim=self.output_dim,
                    dropout=self.dropout,
                )
            )
            current_dim = self.output_dim
        self.layers = nn.ModuleList(layers)

    def _validate_parameters(self):
        """Validate configured local-subgraph parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

    def forward(self, node_features, vector_mask):
        if node_features.dim() < 3 or node_features.size(-1) != self.input_dim:
            raise ValueError(
                f"node_features must have shape [..., K, {self.input_dim}]."
            )
        if vector_mask.shape != node_features.shape[:-1]:
            raise ValueError(
                "vector_mask must match node_features.shape[:-1]."
            )

        vector_mask = vector_mask.to(
            device=node_features.device,
            dtype=torch.bool,
        )
        finite_vectors = torch.isfinite(node_features).all(dim=-1)
        vector_mask = vector_mask & finite_vectors
        features = torch.where(
            vector_mask.unsqueeze(-1),
            node_features,
            torch.zeros_like(node_features),
        )

        for layer in self.layers:
            features = layer(features, vector_mask)

        tokens = _masked_max(features, vector_mask, dim=-2)
        return torch.nan_to_num(tokens), vector_mask
