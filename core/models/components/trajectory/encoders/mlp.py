#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Masked fixed-history MLP encoder for per-agent trajectories."""

import torch

from .base import TrajectoryEncoder
from core.utils.neural import build_mlp


class MLPTrajectoryEncoder(TrajectoryEncoder):
    """Encode a fixed-length agent history with an MLP.

    The encoder preserves temporal order by flattening the full history. A
    validity channel is appended to every timestep before flattening, allowing
    the MLP to distinguish a genuine zero-valued observation from padding.
    Consequently, ``obs_len`` is part of this encoder's architecture.

    Args:
        obs_len: Required number of input timesteps.
        input_dim: Number of trajectory features in each timestep.
        hidden_dim: Width of every hidden MLP layer.
        embedding_dim: Number of features in the returned agent embedding.
        num_layers: Total number of linear layers, including the output layer.
        dropout: Dropout probability applied after each hidden activation.

    Input:
        trajectory: Tensor with shape ``[B, N, obs_len, F]``.
        trajectory_mask: Tensor with shape ``[B, N, obs_len]``.

    Returns:
        Tensor with shape ``[B, N, D]``. Agents without a valid timestep return
        zero.
    """

    def __init__(
        self,
        obs_len,
        input_dim,
        hidden_dim,
        embedding_dim,
        num_layers,
        dropout,
    ):
        """Initialize the fixed-history MLP.

        Args:
            obs_len: Required trajectory-history length.
            input_dim: Number of input features per timestep.
            hidden_dim: Width of hidden linear layers.
            embedding_dim: Size of the final agent embedding.
            num_layers: Total number of linear layers.
            dropout: Dropout probability in ``[0, 1)``.

        Returns:
            None.
        """
        super().__init__(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
        )
        self.obs_len = int(obs_len)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()

        flattened_dim = self.obs_len * (self.input_dim + 1)
        self.encoder = build_mlp(
            input_dim=flattened_dim,
            output_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )

    def _validate_parameters(self):
        """Validate the fixed-history MLP configuration.

        Args:
            None.

        Returns:
            None.

        Raises:
            ValueError: If a length, dimension, or layer count is not positive,
                or if dropout is outside ``[0, 1)``.
        """
        super()._validate_parameters()
        if self.obs_len <= 0:
            raise ValueError("obs_len must be positive.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def forward(self, trajectory, trajectory_mask):
        """Encode the masked fixed-length histories.

        Args:
            trajectory: Tensor with shape ``[B, N, obs_len, F]``.
            trajectory_mask: Tensor with shape ``[B, N, obs_len]``. Invalid and
                non-finite timesteps are replaced by zero and marked invalid in
                the appended validity channel.

        Returns:
            Tensor with shape ``[B, N, D]``. Completely invalid agents return
            exact zeros.

        Raises:
            ValueError: If the trajectory length does not equal ``obs_len``.
        """
        safe_trajectory, valid_mask = self._prepare_inputs(
            trajectory,
            trajectory_mask,
        )
        if safe_trajectory.size(2) != self.obs_len:
            raise ValueError(
                "trajectory history length must equal obs_len "
                f"({self.obs_len})."
            )

        mask_channel = valid_mask.to(
            dtype=safe_trajectory.dtype,
        ).unsqueeze(-1)
        features = torch.cat(
            [safe_trajectory, mask_channel],
            dim=-1,
        )
        batch_size, num_agents = features.shape[:2]
        encoded = self.encoder(
            features.reshape(batch_size * num_agents, -1)
        ).view(
            batch_size,
            num_agents,
            self.embedding_dim,
        )
        has_history = valid_mask.any(dim=-1, keepdim=True).to(
            dtype=encoded.dtype,
        )
        return encoded * has_history
