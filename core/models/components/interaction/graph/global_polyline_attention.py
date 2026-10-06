#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch
import torch.nn as nn


class GlobalPolylineAttentionLayer(nn.Module):
    """Apply masked self-attention across scene-polyline embeddings."""

    def __init__(self, hidden_dim):
        """Initialize one fully connected attention layer.

        Args:
            hidden_dim: Input and output width of every polyline token.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self._validate_parameters()
        self.query = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.key = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.value = nn.Linear(self.hidden_dim, self.hidden_dim)

    def _validate_parameters(self):
        """Validate configured attention-layer parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")

    def forward(self, tokens, token_mask):
        """Exchange information among valid scene-polyline tokens.

        Args:
            tokens: Polyline embeddings shaped ``[...,P,D]``.
            token_mask: Valid-token mask shaped ``[...,P]``.

        Returns:
            Contextual polyline embeddings with the same shape as ``tokens``.
        """
        token_mask = token_mask.to(device=tokens.device, dtype=torch.bool)
        query = self.query(tokens)
        key = self.key(tokens)
        value = self.value(tokens)
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / math.sqrt(self.hidden_dim)
        scores = scores.masked_fill(
            ~token_mask.unsqueeze(-2),
            torch.finfo(scores.dtype).min,
        )
        weights = torch.softmax(scores, dim=-1)
        weights = weights * token_mask.unsqueeze(-2).to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        context = torch.matmul(weights, value)
        return context * token_mask.unsqueeze(-1).to(dtype=context.dtype)


class GlobalPolylineAttention(nn.Module):
    """Model interactions among agent and map polyline embeddings."""

    def __init__(self, hidden_dim=128, num_layers=1):
        """Initialize the stacked VectorNet global interaction.

        Args:
            hidden_dim: Input and output width of every polyline token.
            num_layers: Number of fully connected attention layers.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self._validate_parameters()
        self.layers = nn.ModuleList(
            GlobalPolylineAttentionLayer(self.hidden_dim)
            for _ in range(self.num_layers)
        )

    def _validate_parameters(self):
        """Validate configured graph parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

    def forward(self, tokens, token_mask):
        """Apply all global-interaction layers.

        Args:
            tokens: Agent and map polyline embeddings shaped ``[...,P,D]``.
            token_mask: Valid-polyline mask shaped ``[...,P]``.

        Returns:
            Contextual polyline embeddings with the same shape as ``tokens``.
        """
        if tokens.dim() < 3:
            raise ValueError("tokens must have shape [..., P, D].")
        if token_mask.shape != tokens.shape[:-1]:
            raise ValueError("token_mask must match tokens.shape[:-1].")
        output = tokens
        for layer in self.layers:
            output = layer(output, token_mask)
        return output
