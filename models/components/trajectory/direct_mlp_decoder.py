#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Direct MLP decoder for complete future-trajectory feature sequences."""

import torch
import torch.nn as nn


class DirectMLPDecoder(nn.Module):
    """Decode every mode and future timestep in one MLP evaluation.

    The decoder operates only on latent features. It does not own a prediction
    head, construct confidence scores, or interpret coordinates. A model
    supplies one condition vector per item and applies its own prediction head
    to the returned per-mode, per-timestep features.

    Args:
        input_dim: Number of features in each condition vector.
        feature_dim: Number of decoder features produced per future timestep.
        pred_len: Number of future timesteps.
        num_modes: Number of future hypotheses produced per condition.
        hidden_dim: Number of features in each hidden MLP layer. When omitted,
            ``input_dim`` is used.
        num_layers: Total number of linear layers.
        dropout: Dropout probability after hidden ReLU activations.

    Input:
        condition: Tensor shaped ``[..., input_dim]``.

    Returns:
        Decoder features shaped
        ``[..., num_modes, pred_len, feature_dim]``.
    """

    def __init__(
        self,
        input_dim,
        feature_dim,
        pred_len,
        num_modes,
        hidden_dim,
        num_layers,
        dropout,
    ):
        """Initialize the direct feature projection.

        Args:
            input_dim: Number of input condition features.
            feature_dim: Number of output features per future timestep.
            pred_len: Number of future timesteps.
            num_modes: Number of trajectory modes.
            hidden_dim: Hidden-layer width, or ``input_dim`` when omitted.
            num_layers: Total number of linear layers.
            dropout: Hidden-layer dropout probability.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.feature_dim = int(feature_dim)
        self.pred_len = int(pred_len)
        self.num_modes = int(num_modes)
        self.hidden_dim = int(
            self.input_dim if hidden_dim is None else hidden_dim
        )
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()
        self.network = self._build_network()

    def _validate_parameters(self):
        """Validate configured dimensions and dropout.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.num_modes <= 0:
            raise ValueError("num_modes must be positive.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def _build_network(self):
        """Build the configured MLP projection.

        Args:
            None.

        Returns:
            A linear layer or sequential MLP ending at the flattened output.
        """
        output_dim = self.num_modes * self.pred_len * self.feature_dim
        if self.num_layers == 1:
            layers = [nn.Linear(self.input_dim, output_dim)]
        else:
            layers = []
            current_dim = self.input_dim
            for _ in range(self.num_layers - 1):
                layers.extend(
                    [nn.Linear(current_dim, self.hidden_dim), nn.ReLU()]
                )
                if self.dropout > 0.0:
                    layers.append(nn.Dropout(self.dropout))
                current_dim = self.hidden_dim
            layers.append(nn.Linear(current_dim, output_dim))
        return layers[0] if len(layers) == 1 else nn.Sequential(*layers)

    def forward(self, condition):
        """Decode complete future feature sequences.

        Args:
            condition: Tensor shaped ``[..., input_dim]``.

        Returns:
            Tensor shaped ``[..., num_modes, pred_len, feature_dim]``.

        Raises:
            TypeError: If ``condition`` is not a tensor.
            ValueError: If its rank or final feature dimension is invalid.
        """
        if not torch.is_tensor(condition):
            raise TypeError("condition must be a tensor.")
        if condition.dim() < 2:
            raise ValueError("condition must have shape [..., input_dim].")
        if condition.size(-1) != self.input_dim:
            raise ValueError(
                "condition feature dimension must equal input_dim "
                f"({self.input_dim})."
            )
        output = self.network(condition)
        return output.view(
            *condition.shape[:-1],
            self.num_modes,
            self.pred_len,
            self.feature_dim,
        )
