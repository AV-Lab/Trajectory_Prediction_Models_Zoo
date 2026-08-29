#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Masked recurrent trajectory discriminator shared by GAN models."""

import torch
import torch.nn as nn


def _build_classifier(input_dim, hidden_dim, batch_norm, dropout):
    """Build a real/fake logit classifier.

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden feature dimension.
        batch_norm: Whether to normalize hidden features.
        dropout: Hidden dropout probability.

    Returns:
        Sequential binary-logit classifier.
    """
    layers = [nn.Linear(int(input_dim), int(hidden_dim))]
    if batch_norm:
        layers.append(nn.BatchNorm1d(int(hidden_dim)))
    layers.append(nn.ReLU())
    if float(dropout) > 0.0:
        layers.append(nn.Dropout(float(dropout)))
    layers.append(nn.Linear(int(hidden_dim), 1))
    return nn.Sequential(*layers)


class SequenceEncoder(nn.Module):
    """Encode masked two-dimensional trajectory representations."""

    def __init__(self, hidden_dim):
        """Initialize the recurrent encoder.

        Args:
            hidden_dim: Recurrent hidden dimension.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self._validate_parameters()
        self.cell = nn.LSTMCell(2, self.hidden_dim)

    def _validate_parameters(self):
        """Validate encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")

    def forward(self, trajectory, step_mask):
        """Encode a padded sequence while ignoring invalid steps.

        Args:
            trajectory: Represented trajectory tensor ``[B,N,T,2]``.
            step_mask: Boolean tensor ``[B,N,T]``.

        Returns:
            Final hidden states ``[B,N,H]``.
        """
        batch_size, num_agents, steps = trajectory.shape[:3]
        hidden = trajectory.new_zeros(batch_size, num_agents, self.hidden_dim)
        cell = torch.zeros_like(hidden)
        for timestep in range(steps):
            next_hidden, next_cell = self.cell(
                trajectory[:, :, timestep].reshape(-1, 2),
                (
                    hidden.reshape(-1, self.hidden_dim),
                    cell.reshape(-1, self.hidden_dim),
                ),
            )
            next_hidden = next_hidden.view(batch_size, num_agents, self.hidden_dim)
            next_cell = next_cell.view(batch_size, num_agents, self.hidden_dim)
            update = step_mask[:, :, timestep].unsqueeze(-1)
            hidden = torch.where(update, next_hidden, hidden)
            cell = torch.where(update, next_cell, cell)
        return hidden


class TrajectoryDiscriminator(nn.Module):
    """Classify complete trajectories while excluding invalid agent slots."""

    def __init__(self, hidden_dim, mlp_dim, batch_norm, dropout):
        """Initialize recurrent sequence encoder and classifier.

        Args:
            hidden_dim: Recurrent hidden dimension.
            mlp_dim: Classifier hidden dimension.
            batch_norm: Whether to normalize classifier features.
            dropout: Classifier dropout probability.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.dropout = float(dropout)
        self._validate_parameters()
        self.encoder = SequenceEncoder(self.hidden_dim)
        self.classifier = _build_classifier(
            self.hidden_dim,
            self.mlp_dim,
            batch_norm,
            self.dropout,
        )

    def _validate_parameters(self):
        """Validate discriminator dimensions and dropout.

        Args:
            None.

        Returns:
            None.
        """
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.mlp_dim <= 0:
            raise ValueError("mlp_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def forward(self, trajectory, step_mask):
        """Produce per-agent real/fake logits.

        Args:
            trajectory: Complete represented trajectories ``[B,N,T,2]``.
            step_mask: Valid sequence steps ``[B,N,T]``.

        Returns:
            Logits ``[B,N]``.
        """
        hidden = self.encoder(trajectory, step_mask)
        valid = step_mask.any(dim=-1)
        logits = hidden.new_zeros(hidden.shape[:2])
        if valid.any():
            logits[valid] = self.classifier(hidden[valid]).squeeze(-1)
        return logits
