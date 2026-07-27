#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from data.datasets.categories import CANONICAL_CLASSES
from models.components.map.local_subgraph import LocalSubgraph


class AgentPolylineEncoder(nn.Module):
    """Encode every observed agent trajectory as one VectorNet polyline token."""

    def __init__(
        self,
        obs_len,
        embedding_dim=128,
        type_embedding_dim=16,
        time_embedding_dim=16,
        target_embedding_dim=4,
        num_agent_types=len(CANONICAL_CLASSES),
        num_local_layers=3,
        dropout=0.0,
    ):
        super().__init__()
        self.obs_len = int(obs_len)
        self.embedding_dim = int(embedding_dim)
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least two.")

        self.type_embedding = nn.Embedding(
            int(num_agent_types),
            int(type_embedding_dim),
        )
        self.time_embedding = nn.Embedding(
            self.obs_len - 1,
            int(time_embedding_dim),
        )
        self.target_embedding = nn.Embedding(2, int(target_embedding_dim))
        feature_dim = (
            4
            + int(type_embedding_dim)
            + int(time_embedding_dim)
            + int(target_embedding_dim)
        )
        self.local_subgraph = LocalSubgraph(
            input_dim=feature_dim,
            output_dim=self.embedding_dim,
            num_layers=num_local_layers,
            dropout=dropout,
        )

    def forward(
        self,
        agent_vectors,
        vector_mask,
        agent_types,
        target_indicator,
    ):
        """
        Args:
            agent_vectors: [B, N, A, T, 4].
            vector_mask: [B, N, A, T].
            agent_types: [B, N, A].
            target_indicator: [B, N, A].
        """
        if agent_vectors.dim() != 5 or agent_vectors.size(-1) != 4:
            raise ValueError("agent_vectors must have shape [B, N, A, T, 4].")
        if vector_mask.shape != agent_vectors.shape[:-1]:
            raise ValueError("vector_mask must have shape [B, N, A, T].")
        if agent_types.shape != agent_vectors.shape[:3]:
            raise ValueError("agent_types must have shape [B, N, A].")
        if target_indicator.shape != agent_vectors.shape[:3]:
            raise ValueError("target_indicator must have shape [B, N, A].")

        num_steps = agent_vectors.size(-2)
        if num_steps > self.obs_len - 1:
            raise ValueError("Agent vector sequence exceeds configured obs_len.")

        agent_types = agent_types.to(
            device=agent_vectors.device,
            dtype=torch.long,
        )
        target_indicator = target_indicator.to(
            device=agent_vectors.device,
            dtype=torch.long,
        )
        type_features = self.type_embedding(agent_types).unsqueeze(-2)
        type_features = type_features.expand(
            *agent_vectors.shape[:-1],
            type_features.size(-1),
        )
        target_features = self.target_embedding(target_indicator).unsqueeze(-2)
        target_features = target_features.expand(
            *agent_vectors.shape[:-1],
            target_features.size(-1),
        )
        time_ids = torch.arange(num_steps, device=agent_vectors.device)
        time_features = self.time_embedding(time_ids)
        time_features = time_features.view(
            *((1,) * (agent_vectors.dim() - 2)),
            num_steps,
            time_features.size(-1),
        ).expand(
            *agent_vectors.shape[:-1],
            time_features.size(-1),
        )
        node_features = torch.cat(
            [
                agent_vectors,
                type_features,
                time_features,
                target_features,
            ],
            dim=-1,
        )
        tokens, valid_vectors = self.local_subgraph(
            node_features,
            vector_mask,
        )
        agent_mask = valid_vectors.any(dim=-1)
        tokens = tokens * agent_mask.unsqueeze(-1).to(dtype=tokens.dtype)
        return tokens, agent_mask
