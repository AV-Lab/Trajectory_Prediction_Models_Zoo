#!/usr/bin/env python3
"""Temporal-attention Graph-GRU decoder for MTP-GO."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_gru import GraphGRUCell, _masked_softmax


class MTPGODecoder(nn.Module):
    """Decode controls and process noise while preserving agent interaction."""

    def __init__(
        self,
        state_dim,
        hidden_dim,
        num_mixtures,
        observation_steps,
        num_graph_layers,
        graph_layer,
        num_heads,
        dropout,
        negative_slope,
    ):
        """Initialize temporal attention, decoder Graph-GRU, and output heads.

        Args:
            state_dim: Motion-state dimension.
            hidden_dim: Graph-GRU hidden dimension.
            num_mixtures: Number of mixture components.
            observation_steps: Number of encoded observation steps.
            num_graph_layers: Graph layers per GRU mapping.
            graph_layer: Graph layer family.
            num_heads: Attention heads in graph layers.
            dropout: Decoder output dropout probability.
            negative_slope: Leaky-ReLU slope.

        Returns:
            None.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_mixtures = int(num_mixtures)
        self.observation_steps = int(observation_steps)
        self.dropout_probability = float(dropout)
        self.negative_slope = float(negative_slope)
        self._validate_parameters()
        self.state_embedding = nn.Linear(
            self.state_dim * self.num_mixtures, self.hidden_dim
        )
        self.temporal_attention = nn.Linear(
            2 * self.hidden_dim, self.observation_steps + 1
        )
        self.attention_combiner = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.cell = GraphGRUCell(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            num_layers=int(num_graph_layers),
            layer_type=graph_layer,
            num_heads=int(num_heads),
            use_edge_features=False,
            negative_slope=self.negative_slope,
        )
        self.generator = nn.Linear(self.hidden_dim, 4 * self.hidden_dim)
        self.control_projection = nn.Linear(
            self.hidden_dim, 2 * self.num_mixtures
        )
        self.sigma_one = nn.Linear(self.hidden_dim, self.num_mixtures)
        self.sigma_two = nn.Linear(self.hidden_dim, self.num_mixtures)
        self.correlation = nn.Linear(self.hidden_dim, self.num_mixtures)
        self.dropout = nn.Dropout(self.dropout_probability)

    def _validate_parameters(self):
        """Validate decoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if min(
            self.state_dim,
            self.hidden_dim,
            self.num_mixtures,
            self.observation_steps,
        ) <= 0:
            raise ValueError("MTP-GO decoder dimensions must be positive.")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def _process_noise(self, first, second, third):
        """Build valid bivariate process-noise covariance matrices.

        Args:
            first: Features for the first standard deviation ``[B,N,H]``.
            second: Features for the second standard deviation ``[B,N,H]``.
            third: Features for correlation ``[B,N,H]``.

        Returns:
            Process-noise covariances shaped ``[B,N,K,2,2]``.
        """
        sigma_one = F.softplus(self.sigma_one(first))
        sigma_two = F.softplus(self.sigma_two(second))
        correlation = F.softsign(self.correlation(third))
        covariance = first.new_zeros(
            *sigma_one.shape, 2, 2
        )
        covariance[..., 0, 0] = sigma_one.square()
        covariance[..., 1, 1] = sigma_two.square()
        off_diagonal = sigma_one * sigma_two * correlation
        covariance[..., 0, 1] = off_diagonal
        covariance[..., 1, 0] = off_diagonal
        return covariance

    def forward(
        self,
        decoder_input,
        hidden,
        encoder_history,
        encoder_mask,
        decoder_adjacency,
        decoder_node_mask,
    ):
        """Run one recurrent decoding step.

        Args:
            decoder_input: Flattened previous mixture states ``[B,N,K*S]``.
            hidden: Previous decoder hidden state ``[B,N,H]``.
            encoder_history: Encoder states ``[B,N,T+1,H]``.
            encoder_mask: Valid attention positions ``[B,N,T+1]``.
            decoder_adjacency: Frozen graph mask ``[B,N,N]``.
            decoder_node_mask: Valid decoder agents ``[B,N]``.

        Returns:
            Tuple of controls ``[B,N,K,2]``, process noise
            ``[B,N,K,2,2]``, and updated hidden state ``[B,N,H]``.
        """
        embedded = self.dropout(self.state_embedding(decoder_input))
        attention_logits = self.temporal_attention(
            torch.cat([embedded, hidden], dim=-1)
        )
        attention = _masked_softmax(
            attention_logits,
            encoder_mask,
            dim=-1,
        )
        context = torch.sum(
            attention.unsqueeze(-1) * encoder_history,
            dim=-2,
        )
        combined = self.attention_combiner(
            torch.cat([embedded, context], dim=-1)
        )
        combined = F.leaky_relu(combined, negative_slope=self.negative_slope)
        hidden = self.cell(
            combined,
            hidden,
            decoder_adjacency,
            distances=None,
            node_mask=decoder_node_mask,
        )
        generated = F.elu(self.generator(F.elu(hidden)))
        generated = self.dropout(generated)
        first, second, third, controller = generated.chunk(4, dim=-1)
        controls = self.control_projection(controller).view(
            *hidden.shape[:2], self.num_mixtures, 2
        )
        process_noise = self._process_noise(first, second, third)
        return controls, process_noise, hidden
