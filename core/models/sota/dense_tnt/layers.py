#!/usr/bin/env python3
"""Neural layers used by the official DenseTNT decoding stages."""

import math

import torch
import torch.nn as nn


class DenseTNTMLP(nn.Module):
    """Apply the DenseTNT linear, layer-normalization, and ReLU block."""

    def __init__(self, input_dim, output_dim):
        """Initialize the block.

        Args:
            input_dim: Size of the last input dimension.
            output_dim: Size of the last output dimension.

        Returns:
            None.
        """
        super().__init__()
        self.linear = nn.Linear(int(input_dim), int(output_dim))
        self.layer_norm = nn.LayerNorm(int(output_dim))

    def forward(self, inputs):
        """Encode ``inputs`` while preserving all leading dimensions.

        Args:
            inputs: Tensor whose last dimension equals ``input_dim``.

        Returns:
            Tensor with the same leading dimensions and ``output_dim`` last.
        """
        return torch.relu(self.layer_norm(self.linear(inputs)))


class DenseTNTAttention(nn.Module):
    """Single-head scaled dot-product attention used by DenseTNT."""

    def __init__(self, input_dim, output_dim=None, key_bias=True):
        """Initialize query, key, and value projections.

        Args:
            input_dim: Query/key/value input feature size.
            output_dim: Projected attention size; defaults to ``input_dim``.
            key_bias: Whether the key projection includes a learned bias.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim or input_dim)
        self.query = nn.Linear(self.input_dim, self.output_dim)
        self.key = nn.Linear(
            self.input_dim, self.output_dim, bias=bool(key_bias)
        )
        self.value = nn.Linear(self.input_dim, self.output_dim)

    def forward(self, queries, keys, key_mask=None):
        """Attend from queries to valid key/value tokens.

        Args:
            queries: Query tokens shaped ``[B,Q,H]``.
            keys: Key/value tokens shaped ``[B,K,H]``.
            key_mask: Optional valid-key mask shaped ``[B,K]``.

        Returns:
            Attended query features shaped ``[B,Q,output_dim]``.
        """
        query = self.query(queries)
        key = self.key(keys)
        value = self.value(keys)
        scores = torch.matmul(query / math.sqrt(self.output_dim), key.transpose(-1, -2))
        if key_mask is not None:
            valid = key_mask.to(dtype=torch.bool)
            safe_valid = valid.clone()
            empty = ~safe_valid.any(dim=-1)
            if empty.any():
                safe_valid[empty, 0] = True
            scores = scores.masked_fill(~safe_valid.unsqueeze(-2), -10000.0)
            value = value * valid.unsqueeze(-1).to(dtype=value.dtype)
        return torch.matmul(torch.softmax(scores, dim=-1), value)


class DenseTNTGlobalGraphRes(nn.Module):
    """Concatenate two half-width self-attention graphs as in DenseTNT."""

    def __init__(self, hidden_dim):
        """Initialize the two independent attention branches.

        Args:
            hidden_dim: Input and concatenated output feature size.

        Returns:
            None.
        """
        super().__init__()
        hidden_dim = int(hidden_dim)
        if hidden_dim % 2:
            raise ValueError("DenseTNTGlobalGraphRes requires an even hidden_dim.")
        self.first = DenseTNTAttention(
            hidden_dim, hidden_dim // 2
        )
        self.second = DenseTNTAttention(
            hidden_dim, hidden_dim // 2
        )

    def forward(self, inputs, mask=None):
        """Contextualize a padded token collection.

        Args:
            inputs: Tokens shaped ``[B,L,H]``.
            mask: Optional valid-token mask shaped ``[B,L]``.

        Returns:
            Contextual tokens shaped ``[B,L,H]``.
        """
        return torch.cat([
            self.first(inputs, inputs, mask),
            self.second(inputs, inputs, mask),
        ], dim=-1)


class DenseTNTPointSubGraph(nn.Module):
    """Encode candidate goals while conditioning each layer on the target."""

    def __init__(self, hidden_dim):
        """Initialize the official three-layer point subgraph.

        Args:
            hidden_dim: Target and output feature dimension.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim % 2:
            raise ValueError("DenseTNTPointSubGraph requires an even hidden_dim.")
        half = self.hidden_dim // 2
        self.layers = nn.ModuleList([
            DenseTNTMLP(2, half),
            DenseTNTMLP(self.hidden_dim, half),
            DenseTNTMLP(self.hidden_dim, self.hidden_dim),
        ])

    def forward(self, points, target):
        """Encode target-local points.

        Args:
            points: Candidate coordinates shaped ``[B,G,2]``.
            target: Target features shaped ``[B,H]``.

        Returns:
            Goal features shaped ``[B,G,H]``.
        """
        target_half = target[..., : self.hidden_dim // 2].unsqueeze(-2)
        target_half = target_half.expand(*points.shape[:-1], self.hidden_dim // 2)
        hidden = points
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden if index == 0 else torch.cat([hidden, target_half], dim=-1))
        return hidden


class DenseTNTDecoderResCat(nn.Module):
    """DenseTNT decoder with an MLP feature concatenated to its input skip."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        """Initialize the residual-concatenation decoder.

        Args:
            input_dim: Input feature dimension.
            hidden_dim: Hidden MLP dimension.
            output_dim: Final projection dimension.

        Returns:
            None.
        """
        super().__init__()
        self.mlp = DenseTNTMLP(int(input_dim), int(hidden_dim))
        self.output = nn.Linear(int(input_dim) + int(hidden_dim), int(output_dim))

    def forward(self, inputs):
        """Decode features while preserving the original input skip.

        Args:
            inputs: Tensor ending in ``input_dim`` features.

        Returns:
            Tensor ending in ``output_dim`` features.
        """
        return self.output(torch.cat([inputs, self.mlp(inputs)], dim=-1))
