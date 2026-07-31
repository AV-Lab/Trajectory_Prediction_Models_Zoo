#!/usr/bin/env python3
"""Trajectron++ typed edge encoders and additive edge attention."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..base import InteractionEncoder


class TypedGraphEncoder(InteractionEncoder):
    """Encode directed typed neighbour histories into per-agent context."""

    def __init__(
        self,
        state_dim,
        num_agent_types,
        edge_hidden_dim,
        history_hidden_dim,
        dropout,
    ):
        """Initialize one recurrent encoder per directed edge type.

        Args:
            state_dim: Per-timestep agent-state dimension.
            num_agent_types: Number of integer semantic agent types.
            edge_hidden_dim: Hidden width of each edge LSTM.
            history_hidden_dim: Hidden width of the target-history LSTM used
                as the edge-attention query.
            dropout: Dropout applied after edge aggregation.

        Returns:
            None.
        """
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_agent_types = int(num_agent_types)
        self.edge_hidden_dim = int(edge_hidden_dim)
        self.history_hidden_dim = int(history_hidden_dim)
        self.embedding_dim = self.edge_hidden_dim
        self.dropout = float(dropout)
        self.num_edge_types = self.num_agent_types**2
        self._validate_parameters()

        self.edge_encoders = nn.ModuleList(
            [
                nn.LSTM(
                    2 * self.state_dim,
                    self.edge_hidden_dim,
                    batch_first=True,
                )
                for _ in range(self.num_edge_types)
            ]
        )
        attention_dim = (
            self.edge_hidden_dim + self.history_hidden_dim
        ) // 2
        self.query = nn.Linear(
            self.history_hidden_dim,
            attention_dim,
            bias=False,
        )
        self.keys = nn.Linear(
            self.edge_hidden_dim,
            attention_dim,
            bias=False,
        )
        self.score = nn.Linear(attention_dim, 1, bias=False)
        self.edge_dropout = nn.Dropout(self.dropout)
        self.output_dropout = nn.Dropout(self.dropout)

    def _validate_parameters(self):
        """Validate encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        for name in (
            "state_dim",
            "num_agent_types",
            "edge_hidden_dim",
            "history_hidden_dim",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, interaction_features, node_history_encoded):
        """Encode all active edge types and attend over their influence.

        Args:
            interaction_features: Dictionary containing histories
                ``[B,N,T,state_dim]``, adjacency ``[B,N,N]``, edge types
                ``[B,N,N]``, and agent mask ``[B,N]``.
            node_history_encoded: Encoded target histories
                ``[B,N,history_hidden_dim]`` used as attention queries.

        Returns:
            Per-agent interaction context ``[B,N,embedding_dim]``.
        """
        histories = interaction_features["histories"]
        pair_histories = interaction_features["pair_histories"]
        adjacency = interaction_features["adjacency"].to(
            device=histories.device,
            dtype=torch.bool,
        )
        edge_scaling = interaction_features["edge_scaling"].to(
            device=histories.device,
            dtype=histories.dtype,
        )
        edge_types = interaction_features["edge_types"].to(
            device=histories.device,
            dtype=torch.long,
        )
        history_mask = interaction_features["history_mask"].to(
            device=histories.device,
            dtype=torch.bool,
        )
        agent_mask = interaction_features["agent_mask"].to(
            device=histories.device,
            dtype=torch.bool,
        )
        if histories.dim() != 4 or histories.size(-1) != self.state_dim:
            raise ValueError(
                "histories must have shape [B,N,T,state_dim]."
            )
        if adjacency.shape != (
            histories.size(0),
            histories.size(1),
            histories.size(1),
        ):
            raise ValueError("adjacency must have shape [B,N,N].")
        if edge_scaling.shape != adjacency.shape:
            raise ValueError("edge_scaling must have shape [B,N,N].")
        if history_mask.shape != histories.shape[:3]:
            raise ValueError("history_mask must have shape [B,N,T].")
        if pair_histories.shape != (
            histories.size(0),
            histories.size(1),
            histories.size(1),
            histories.size(2),
            self.state_dim,
        ):
            raise ValueError(
                "pair_histories must have shape [B,N,N,T,state_dim]."
            )
        if node_history_encoded.shape != (
            histories.size(0),
            histories.size(1),
            self.history_hidden_dim,
        ):
            raise ValueError(
                "node_history_encoded must have shape "
                "[B,N,history_hidden_dim]."
            )

        batch_size, num_agents, steps = histories.shape[:3]
        encoded_by_type = []
        active_by_type = []
        for edge_type, encoder in enumerate(self.edge_encoders):
            typed_edges = adjacency & (edge_types == edge_type)
            neighbor_sum = torch.einsum(
                "bij,bijtd->bitd",
                typed_edges.to(dtype=histories.dtype),
                pair_histories,
            )
            edge_input = torch.cat([histories, neighbor_sum], dim=-1)
            flat = edge_input.reshape(
                batch_size * num_agents,
                steps,
                2 * self.state_dim,
            )
            flat_mask = history_mask.reshape(
                batch_size * num_agents,
                steps,
            )
            lengths = flat_mask.sum(dim=-1)
            valid = lengths > 0
            encoded_flat = histories.new_zeros(
                batch_size * num_agents,
                self.edge_hidden_dim,
            )
            if valid.any():
                indices = valid.nonzero(as_tuple=False).squeeze(-1)
                compact = flat.new_zeros(
                    indices.numel(),
                    steps,
                    flat.size(-1),
                )
                for row, source in enumerate(indices):
                    values = flat[source][flat_mask[source]]
                    compact[row, : values.size(0)] = values
                packed = pack_padded_sequence(
                    compact,
                    lengths[indices].cpu(),
                    batch_first=True,
                    enforce_sorted=False,
                )
                _, (hidden, _) = encoder(packed)
                encoded_flat = encoded_flat.index_copy(
                    0,
                    indices,
                    hidden[-1],
                )
            encoded_type = encoded_flat.view(
                batch_size,
                num_agents,
                self.edge_hidden_dim,
            )
            encoded_type = self.edge_dropout(encoded_type)
            type_scale = (
                edge_scaling
                * typed_edges.to(dtype=edge_scaling.dtype)
            ).sum(dim=-1).clamp_max(1.0)
            encoded_by_type.append(
                encoded_type * type_scale.unsqueeze(-1)
            )
            active_by_type.append(typed_edges.any(dim=-1))

        encoded = torch.stack(encoded_by_type, dim=-2)
        active = torch.stack(active_by_type, dim=-1) & agent_mask.unsqueeze(-1)
        query = self.query(node_history_encoded).unsqueeze(-2)
        energy = torch.tanh(query + self.keys(encoded))
        logits = self.score(energy).squeeze(-1)
        logits = logits.masked_fill(
            ~active,
            torch.finfo(logits.dtype).min,
        )
        weights = torch.softmax(logits, dim=-1)
        weights = torch.where(active, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        context = (weights.unsqueeze(-1) * encoded).sum(dim=-2)
        context = self.output_dropout(context)
        return context * agent_mask.to(
            dtype=context.dtype,
        ).unsqueeze(-1)
