#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Sparse edge-aware graph-attention encoder for agent interaction."""

import torch
import torch.nn as nn

from .sparse_graph_encoder import SparseGraphEncoder


class _GATLayer(nn.Module):
    """Apply one multi-head sparse graph-attention layer."""

    def __init__(
        self,
        input_dim,
        output_dim,
        edge_dim,
        num_heads,
        dropout,
        negative_slope,
        layer_norm,
    ):
        """Initialize projections for one attention layer.

        Args:
            input_dim: Input node-feature dimension.
            output_dim: Output node-feature dimension.
            edge_dim: Number of geometric edge features.
            num_heads: Number of attention heads.
            dropout: Feature and attention dropout probability.
            negative_slope: Leaky-ReLU slope used for attention logits.
            layer_norm: Whether to normalize output features.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.edge_dim = int(edge_dim)
        self.num_heads = int(num_heads)
        self.dropout_probability = float(dropout)
        self.negative_slope = float(negative_slope)
        self.use_layer_norm = bool(layer_norm)
        self._validate_parameters()
        self.head_dim = self.output_dim // self.num_heads
        self.node_projection = nn.Linear(
            self.input_dim,
            self.output_dim,
            bias=False,
        )
        self.source_score = nn.Parameter(
            torch.empty(self.num_heads, self.head_dim)
        )
        self.receiver_score = nn.Parameter(
            torch.empty(self.num_heads, self.head_dim)
        )
        self.edge_score = nn.Linear(
            self.edge_dim,
            self.num_heads,
            bias=False,
        )
        self.output_projection = nn.Linear(self.output_dim, self.output_dim)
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
        self.feature_dropout = nn.Dropout(self.dropout_probability)
        self.attention_dropout = nn.Dropout(self.dropout_probability)
        self.reset_parameters()

    def _validate_parameters(self):
        """Validate attention dimensions and scalar parameters.

        Args:
            None.

        Returns:
            None.
        """
        for name in ("input_dim", "output_dim", "edge_dim", "num_heads"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.output_dim % self.num_heads != 0:
            raise ValueError("output_dim must be divisible by num_heads.")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.negative_slope <= 0.0:
            raise ValueError("negative_slope must be positive.")

    def reset_parameters(self):
        """Initialize learned attention vectors.

        Args:
            None.

        Returns:
            None.
        """
        nn.init.xavier_uniform_(self.source_score)
        nn.init.xavier_uniform_(self.receiver_score)

    @staticmethod
    def _segment_softmax(scores, receiver, num_nodes):
        """Normalize edge scores over each receiver independently.

        Args:
            scores: Attention logits shaped ``[E,H]``.
            receiver: Receiver indices shaped ``[E]``.
            num_nodes: Total flattened node count.

        Returns:
            Attention weights shaped ``[E,H]``.
        """
        indices = receiver.unsqueeze(-1).expand_as(scores)
        maxima = scores.new_full(
            (num_nodes, scores.size(1)),
            -torch.inf,
        )
        maxima.scatter_reduce_(
            0,
            indices,
            scores,
            reduce="amax",
            include_self=True,
        )
        exponentials = torch.exp(scores - maxima[receiver])
        denominators = scores.new_zeros(num_nodes, scores.size(1))
        denominators.index_add_(0, receiver, exponentials)
        return exponentials / denominators[receiver].clamp_min(1e-12)

    def forward(self, nodes, edge_index, edge_attributes, node_mask):
        """Attend over incoming geometric neighbours and self edges.

        Args:
            nodes: Flattened node features shaped ``[M,input_dim]``.
            edge_index: Directed source/receiver edges shaped ``[2,E]``.
            edge_attributes: Geometric attributes shaped ``[E,edge_dim]``.
            node_mask: Valid-node mask shaped ``[M]``.

        Returns:
            Updated node features shaped ``[M,output_dim]``.
        """
        valid_nodes = node_mask.nonzero(as_tuple=False).squeeze(-1)
        self_edges = torch.stack([valid_nodes, valid_nodes], dim=0)
        edge_index = torch.cat([edge_index, self_edges], dim=1)
        self_attributes = edge_attributes.new_zeros(
            valid_nodes.numel(),
            self.edge_dim,
        )
        edge_attributes = torch.cat(
            [edge_attributes, self_attributes],
            dim=0,
        )
        source, receiver = edge_index
        projected = self.node_projection(nodes).view(
            nodes.size(0),
            self.num_heads,
            self.head_dim,
        )
        logits = (
            (projected[source] * self.source_score).sum(dim=-1)
            + (projected[receiver] * self.receiver_score).sum(dim=-1)
            + self.edge_score(edge_attributes)
        )
        logits = torch.nn.functional.leaky_relu(
            logits,
            negative_slope=self.negative_slope,
        )
        weights = self._segment_softmax(logits, receiver, nodes.size(0))
        weights = self.attention_dropout(weights)
        messages = projected[source] * weights.unsqueeze(-1)
        context = projected.new_zeros(
            nodes.size(0),
            self.num_heads,
            self.head_dim,
        )
        context.index_add_(0, receiver, messages)
        output = self.output_projection(context.flatten(start_dim=1))
        output = self.normalization(output)
        output = self.activation(output)
        output = self.feature_dropout(output)
        output = output + self.residual(nodes)
        return torch.where(
            node_mask.unsqueeze(-1),
            output,
            torch.zeros_like(output),
        )


class GATEncoder(SparseGraphEncoder):
    """Encode agent histories with edge-aware multi-head graph attention.

    Args:
        input_dim: Input trajectory-embedding dimension.
        embedding_dim: Returned contextual node dimension.
        edge_dim: Number of geometric edge attributes.
        num_layers: Number of attention layers.
        num_heads: Number of attention heads per layer.
        dropout: Feature and attention dropout probability.
        negative_slope: Leaky-ReLU slope for attention logits.
        layer_norm: Whether each layer uses feature-wise layer normalization.

    Returns:
        Contextual node embeddings shaped ``[B,N,embedding_dim]``.
    """

    def __init__(
        self,
        input_dim,
        embedding_dim,
        edge_dim,
        num_layers,
        num_heads,
        dropout,
        negative_slope,
        layer_norm,
    ):
        """Initialize stacked sparse graph-attention layers.

        Args:
            input_dim: Input node-feature dimension.
            embedding_dim: Output node-feature dimension.
            edge_dim: Edge-attribute dimension.
            num_layers: Number of message-passing layers.
            num_heads: Number of attention heads.
            dropout: Per-layer dropout probability.
            negative_slope: Leaky-ReLU slope for logits.
            layer_norm: Whether to apply layer normalization.

        Returns:
            None.
        """
        super().__init__(input_dim=input_dim, embedding_dim=embedding_dim)
        self.edge_dim = int(edge_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.negative_slope = float(negative_slope)
        self.layer_norm = bool(layer_norm)
        self._validate_parameters()
        dimensions = [self.input_dim] + [self.embedding_dim] * self.num_layers
        self.layers = nn.ModuleList(
            _GATLayer(
                input_dim=dimensions[index],
                output_dim=dimensions[index + 1],
                edge_dim=self.edge_dim,
                num_heads=self.num_heads,
                dropout=self.dropout,
                negative_slope=self.negative_slope,
                layer_norm=self.layer_norm,
            )
            for index in range(self.num_layers)
        )

    def _validate_parameters(self):
        """Validate GAT encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        for name in ("edge_dim", "num_layers", "num_heads"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.negative_slope <= 0.0:
            raise ValueError("negative_slope must be positive.")

    def forward(self, node_embeddings, graph_features, agent_mask):
        """Apply edge-aware attention to all scene agents.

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
            edge_attributes,
            node_mask,
            batch_size,
            num_agents,
        ) = self._prepare_graph_batch(
            node_embeddings,
            graph_features,
            agent_mask,
        )
        for layer in self.layers:
            nodes = layer(
                nodes,
                edge_index,
                edge_attributes,
                node_mask,
            )
        return nodes.view(batch_size, num_agents, self.embedding_dim)
