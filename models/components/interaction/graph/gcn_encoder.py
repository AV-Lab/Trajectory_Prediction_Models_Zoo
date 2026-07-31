#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Sparse residual graph-convolution encoder for agent interaction."""

import torch
import torch.nn as nn

from .sparse_graph_encoder import SparseGraphEncoder


class _GCNLayer(nn.Module):
    """Apply one normalized sparse graph-convolution layer."""

    def __init__(self, input_dim, output_dim, dropout, layer_norm):
        """Initialize one graph-convolution layer.

        Args:
            input_dim: Input node-feature dimension.
            output_dim: Output node-feature dimension.
            dropout: Output dropout probability.
            layer_norm: Whether to normalize output features.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.dropout_probability = float(dropout)
        self.use_layer_norm = bool(layer_norm)
        self._validate_parameters()
        self.projection = nn.Linear(self.input_dim, self.output_dim)
        self.residual = (
            nn.Identity()
            if self.input_dim == self.output_dim
            else nn.Linear(self.input_dim, self.output_dim, bias=False)
        )
        self.normalization = (
            nn.LayerNorm(self.output_dim)
            if self.use_layer_norm
            else nn.Identity()
        )
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(self.dropout_probability)

    def _validate_parameters(self):
        """Validate layer dimensions and dropout.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim <= 0 or self.output_dim <= 0:
            raise ValueError("GCN layer dimensions must be positive.")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, nodes, edge_index, node_mask):
        """Aggregate normalized source features into receiving nodes.

        Args:
            nodes: Flattened node features shaped ``[M,input_dim]``.
            edge_index: Directed source/receiver indices shaped ``[2,E]``.
            node_mask: Valid-node mask shaped ``[M]``.

        Returns:
            Updated node features shaped ``[M,output_dim]``.
        """
        source, receiver = edge_index
        degree = nodes.new_ones(nodes.size(0))
        if receiver.numel() > 0:
            degree.index_add_(
                0,
                receiver,
                torch.ones_like(receiver, dtype=nodes.dtype),
            )
        aggregated = nodes / degree.unsqueeze(-1)
        if receiver.numel() > 0:
            normalization = torch.rsqrt(
                degree[source] * degree[receiver]
            )
            messages = nodes[source] * normalization.unsqueeze(-1)
            aggregated = aggregated.index_add(0, receiver, messages)
        output = self.projection(aggregated)
        output = self.normalization(output)
        output = self.activation(output)
        output = self.dropout(output)
        output = output + self.residual(nodes)
        return torch.where(
            node_mask.unsqueeze(-1),
            output,
            torch.zeros_like(output),
        )


class GCNEncoder(SparseGraphEncoder):
    """Encode agent histories through residual normalized GCN layers.

    Args:
        input_dim: Input trajectory-embedding dimension.
        embedding_dim: Returned contextual node dimension.
        num_layers: Number of graph-convolution layers.
        dropout: Dropout probability after each layer activation.
        layer_norm: Whether each layer uses feature-wise layer normalization.

    Input:
        node_embeddings: Tensor shaped ``[B,N,input_dim]``.
        graph_features: Dictionary containing per-scene sparse graphs.
        agent_mask: Boolean tensor shaped ``[B,N]``.

    Returns:
        Contextual node embeddings shaped ``[B,N,embedding_dim]``.
    """

    def __init__(
        self,
        input_dim,
        embedding_dim,
        num_layers,
        dropout,
        layer_norm,
    ):
        """Initialize stacked GCN layers.

        Args:
            input_dim: Input node-feature dimension.
            embedding_dim: Output node-feature dimension.
            num_layers: Number of message-passing layers.
            dropout: Per-layer dropout probability.
            layer_norm: Whether to apply layer normalization.

        Returns:
            None.
        """
        super().__init__(input_dim=input_dim, embedding_dim=embedding_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.layer_norm = bool(layer_norm)
        self._validate_parameters()
        dimensions = [self.input_dim] + [self.embedding_dim] * self.num_layers
        self.layers = nn.ModuleList(
            _GCNLayer(
                input_dim=dimensions[index],
                output_dim=dimensions[index + 1],
                dropout=self.dropout,
                layer_norm=self.layer_norm,
            )
            for index in range(self.num_layers)
        )

    def _validate_parameters(self):
        """Validate GCN encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, node_embeddings, graph_features, agent_mask):
        """Apply GCN message passing to all scene agents.

        Args:
            node_embeddings: Tensor shaped ``[B,N,input_dim]``.
            graph_features: Dictionary containing one graph per scene.
            agent_mask: Boolean tensor shaped ``[B,N]``.

        Returns:
            Tensor shaped ``[B,N,embedding_dim]``.
        """
        (
            nodes,
            edge_index,
            _,
            node_mask,
            batch_size,
            num_agents,
        ) = self._prepare_graph_batch(
            node_embeddings,
            graph_features,
            agent_mask,
        )
        for layer in self.layers:
            nodes = layer(nodes, edge_index, node_mask)
        return nodes.view(batch_size, num_agents, self.embedding_dim)
