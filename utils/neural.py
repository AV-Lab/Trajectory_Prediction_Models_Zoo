#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared neural-network construction utilities."""

import torch.nn as nn


def build_mlp(
    input_dim,
    output_dim,
    hidden_dim=None,
    num_layers=2,
    dropout=0.0,
    final_activation=False,
):
    """Build a ReLU MLP with optional dropout and output activation.

    Args:
        input_dim: Number of input features.
        output_dim: Number of output features.
        hidden_dim: Hidden-layer width, or ``input_dim`` when omitted.
        num_layers: Total number of linear layers.
        dropout: Dropout probability after hidden activations.
        final_activation: Whether to apply ReLU after the output layer.

    Returns:
        A linear layer or sequential multilayer perceptron.
    """
    input_dim = int(input_dim)
    output_dim = int(output_dim)
    hidden_dim = int(input_dim if hidden_dim is None else hidden_dim)
    num_layers = int(num_layers)
    dropout = float(dropout)
    if input_dim <= 0 or output_dim <= 0 or hidden_dim <= 0:
        raise ValueError("MLP dimensions must be positive.")
    if num_layers <= 0:
        raise ValueError("num_layers must be positive.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1).")

    layers = []
    current_dim = input_dim
    for _ in range(num_layers - 1):
        layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    if final_activation:
        layers.append(nn.ReLU())
    return layers[0] if len(layers) == 1 else nn.Sequential(*layers)
