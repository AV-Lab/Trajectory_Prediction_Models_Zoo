#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Masked recurrent encoder for per-agent trajectory histories."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from .base import TrajectoryEncoder


class LSTMTrajectoryEncoder(TrajectoryEncoder):
    """Encode each agent history with a shared LSTM.

    Valid timesteps are compacted in chronological order before recurrent
    encoding, so left padding, right padding, and internal missing observations
    do not alter the encoded sequence. The same input projection and LSTM
    weights are shared by every agent in every scene.

    Args:
        input_dim: Number of features in each trajectory timestep.
        input_embedding_dim: Size of the learned per-timestep projection.
        embedding_dim: Hidden-state size and returned embedding dimension.
        num_layers: Number of stacked recurrent layers.
        dropout: Dropout probability applied between stacked LSTM layers and
            to the final valid-agent embeddings.
        input_activation: Activation after the timestep projection;
            ``relu`` or ``none``.

    Input:
        trajectory: Tensor with shape ``[B, N, T, F]``.
        trajectory_mask: Tensor with shape ``[B, N, T]``.

    Returns:
        Tensor with shape ``[B, N, D]``. Agents without a valid timestep return
        zero.
    """

    def __init__(
        self,
        input_dim,
        input_embedding_dim,
        embedding_dim,
        num_layers,
        dropout,
        input_activation,
    ):
        """Initialize the timestep projection and recurrent encoder.

        Args:
            input_dim: Number of input features per timestep.
            input_embedding_dim: Size of the projected timestep features.
            embedding_dim: Size of the final agent embedding.
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout probability in ``[0, 1)``.
            input_activation: Activation after the timestep projection.

        Returns:
            None.
        """
        super().__init__(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
        )
        self.input_embedding_dim = int(input_embedding_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.input_activation = str(input_activation)
        self._validate_parameters()

        self.step_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.input_embedding_dim),
            nn.ReLU() if self.input_activation == "relu" else nn.Identity(),
        )
        recurrent_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=self.input_embedding_dim,
            hidden_size=self.embedding_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.output_dropout = nn.Dropout(self.dropout)

    def _validate_parameters(self):
        """Validate the recurrent encoder configuration.

        Args:
            None.

        Returns:
            None.

        Raises:
            ValueError: If a dimension or layer count is not positive, or if
                dropout is outside ``[0, 1)``.
        """
        super()._validate_parameters()
        if self.input_embedding_dim <= 0:
            raise ValueError("input_embedding_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    @staticmethod
    def _compact_histories(trajectory, trajectory_mask, valid_indices):
        """Collect each valid agent's observed timesteps without padding gaps.

        Args:
            trajectory: Flattened trajectory tensor with shape ``[M, T, F]``.
            trajectory_mask: Flattened Boolean mask with shape ``[M, T]``.
            valid_indices: One-dimensional tensor containing indices of agents
                with at least one valid timestep.

        Returns:
            A pair ``(compact, lengths)``. ``compact`` has shape ``[V, T, F]``
            and stores valid timesteps left-aligned in chronological order.
            ``lengths`` has shape ``[V]`` and records their sequence lengths.
        """
        selected_mask = trajectory_mask.index_select(0, valid_indices)
        lengths = selected_mask.sum(dim=-1)
        compact = trajectory.new_zeros(
            valid_indices.numel(),
            trajectory.size(1),
            trajectory.size(2),
        )
        for destination_index, source_index in enumerate(valid_indices):
            source_mask = trajectory_mask[source_index]
            source_values = trajectory[source_index, source_mask]
            compact[
                destination_index,
                : source_values.size(0),
            ] = source_values
        return compact, lengths

    def forward(self, trajectory, trajectory_mask):
        """Encode valid history steps with the final LSTM hidden state.

        Args:
            trajectory: Tensor with shape ``[B, N, T, F]``.
            trajectory_mask: Tensor with shape ``[B, N, T]``. Invalid and
                non-finite timesteps are excluded from the recurrent sequence.

        Returns:
            Tensor with shape ``[B, N, D]``. Each vector is the last-layer LSTM
            hidden state for that agent. Completely invalid agents return zero.
        """
        safe_trajectory, valid_mask = self._prepare_inputs(
            trajectory,
            trajectory_mask,
        )
        batch_size, num_agents, sequence_length, _ = safe_trajectory.shape
        flat_trajectory = safe_trajectory.reshape(
            batch_size * num_agents,
            sequence_length,
            self.input_dim,
        )
        flat_mask = valid_mask.reshape(
            batch_size * num_agents,
            sequence_length,
        )
        has_history = flat_mask.any(dim=-1)
        valid_indices = has_history.nonzero(as_tuple=False).squeeze(-1)
        encoded = safe_trajectory.new_zeros(
            batch_size * num_agents,
            self.embedding_dim,
        )

        if valid_indices.numel() > 0:
            compact, lengths = self._compact_histories(
                flat_trajectory,
                flat_mask,
                valid_indices,
            )
            step_embedding = self.step_embedding(compact)
            packed = pack_padded_sequence(
                step_embedding,
                lengths.to(device="cpu"),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden_state, _) = self.encoder(packed)
            valid_embedding = self.output_dropout(hidden_state[-1])
            encoded = encoded.index_copy(
                0,
                valid_indices,
                valid_embedding,
            )

        return encoded.view(
            batch_size,
            num_agents,
            self.embedding_dim,
        )
