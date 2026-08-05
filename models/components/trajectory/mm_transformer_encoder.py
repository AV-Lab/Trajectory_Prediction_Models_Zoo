"""Sequence-preserving trajectory encoder used by mmTransformer."""

import math

import torch
import torch.nn as nn


class MMTransformerTrajectoryEncoder(nn.Module):
    """Encode every valid history timestep without pooling the time dimension.

    The public mmTransformer inference model embeds each four-dimensional motion
    feature, scales it by the square root of the model width, adds sinusoidal
    temporal encoding, and applies a Transformer encoder shared by all agents.

    Args:
        input_dim: Number of motion features at each history step.
        embedding_dim: Transformer token width.
        num_attention_heads: Number of self-attention heads.
        feedforward_dim: Transformer feed-forward width.
        num_layers: Number of Transformer encoder layers.
        dropout: Dropout probability.

    Input:
        trajectory: Motion features with shape ``[B,N,T,F]``.
        trajectory_mask: Valid history steps with shape ``[B,N,T]``.

    Returns:
        Encoded history tokens with shape ``[B,N,T,D]``. Invalid tokens and
        completely invalid agent histories are returned as exact zeros.
    """

    def __init__(
        self,
        input_dim,
        embedding_dim,
        num_attention_heads,
        feedforward_dim,
        num_layers,
        dropout,
    ):
        """Initialize the official scaled embedding and temporal encoder."""
        super().__init__()
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.num_attention_heads = int(num_attention_heads)
        self.feedforward_dim = int(feedforward_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()

        self.input_embedding = nn.Linear(self.input_dim, self.embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=self.num_attention_heads,
            dim_feedforward=self.feedforward_dim,
            dropout=self.dropout,
            batch_first=True,
            norm_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=self.num_layers,
            enable_nested_tensor=False,
            norm=nn.LayerNorm(self.embedding_dim),
        )

    def _validate_parameters(self):
        """Validate dimensions, attention divisibility, and dropout."""
        if min(
            self.input_dim,
            self.embedding_dim,
            self.num_attention_heads,
            self.feedforward_dim,
            self.num_layers,
        ) <= 0:
            raise ValueError("mmTransformer trajectory encoder dimensions must be positive.")
        if self.embedding_dim % self.num_attention_heads:
            raise ValueError("embedding_dim must be divisible by num_attention_heads.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    @staticmethod
    def _temporal_encoding(length, width, device, dtype):
        """Return sinusoidal encodings with shape ``[1,T,D]``."""
        position = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, width, 2, device=device, dtype=dtype)
            * (-math.log(10000.0) / width)
        )
        encoding = torch.zeros(length, width, device=device, dtype=dtype)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency[: encoding[:, 1::2].size(1)])
        return encoding.unsqueeze(0)

    def forward(self, trajectory, trajectory_mask):
        """Return masked encoded timestep tokens for every agent history."""
        if not torch.is_tensor(trajectory) or trajectory.dim() != 4:
            raise ValueError("trajectory must have shape [B,N,T,F].")
        if trajectory.size(-1) != self.input_dim:
            raise ValueError("trajectory feature dimension does not match input_dim.")
        if not torch.is_tensor(trajectory_mask) or trajectory_mask.shape != trajectory.shape[:-1]:
            raise ValueError("trajectory_mask must have shape [B,N,T].")

        valid = trajectory_mask.to(device=trajectory.device, dtype=torch.bool)
        valid = valid & torch.isfinite(trajectory).all(dim=-1)
        safe = torch.where(valid.unsqueeze(-1), trajectory, torch.zeros_like(trajectory))
        batch_size, num_agents, steps, _ = safe.shape
        flat = safe.reshape(batch_size * num_agents, steps, self.input_dim)
        flat_valid = valid.reshape(batch_size * num_agents, steps)
        safe_valid = flat_valid.clone()
        empty = ~safe_valid.any(dim=-1)
        if empty.any():
            safe_valid[empty, 0] = True

        tokens = self.input_embedding(flat) * math.sqrt(self.embedding_dim)
        tokens = tokens + self._temporal_encoding(
            steps, self.embedding_dim, tokens.device, tokens.dtype
        )
        tokens = self.encoder(tokens, src_key_padding_mask=~safe_valid)
        tokens = tokens * flat_valid.unsqueeze(-1).to(tokens.dtype)
        return tokens.reshape(batch_size, num_agents, steps, self.embedding_dim)
