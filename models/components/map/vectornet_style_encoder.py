#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from modules.preprocessors.map.base import MAP_LAYER_KEYS

from .base import MapEncoder
from .local_subgraph import LocalSubgraph


class VectorNetStyleEncoder(MapEncoder):
    """
    Encode map polylines with the VectorNet local subgraph.

    The encoder returns one independent token per map polyline. It intentionally
    contains no map-level pooling, global interaction graph, attention, fusion,
    decoder, or node-reconstruction objective.
    """

    def __init__(
        self,
        input_dim=4,
        embedding_dim=128,
        type_embedding_dim=16,
        num_polyline_types=len(MAP_LAYER_KEYS),
        num_layers=3,
        dropout=0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.type_embedding_dim = int(type_embedding_dim)
        self.num_polyline_types = int(num_polyline_types)

        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if self.type_embedding_dim <= 0:
            raise ValueError("type_embedding_dim must be positive.")
        if self.num_polyline_types <= 0:
            raise ValueError("num_polyline_types must be positive.")

        self.type_embedding = nn.Embedding(
            self.num_polyline_types,
            self.type_embedding_dim,
        )
        self.local_subgraph = LocalSubgraph(
            input_dim=self.input_dim + self.type_embedding_dim,
            output_dim=self.embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(
        self,
        map_vectors,
        vector_mask,
        polyline_mask,
        polyline_types,
        map_positions=None,
    ):
        """
        Return ``(map_tokens, map_mask, map_positions)``.

        Expected shapes:
            map_vectors: [B, N, M, K, F]
            vector_mask: [B, N, M, K]
            polyline_mask: [B, N, M]
            polyline_types: [B, N, M]
            map_positions: optional [B, N, M, 2]
        """
        if map_vectors.dim() != 5 or map_vectors.size(-1) != self.input_dim:
            raise ValueError(
                f"map_vectors must have shape [B, N, M, K, {self.input_dim}]."
            )
        if vector_mask.shape != map_vectors.shape[:-1]:
            raise ValueError("vector_mask must have shape [B, N, M, K].")
        if polyline_mask.shape != map_vectors.shape[:3]:
            raise ValueError("polyline_mask must have shape [B, N, M].")
        if polyline_types.shape != map_vectors.shape[:3]:
            raise ValueError("polyline_types must have shape [B, N, M].")
        if map_positions is not None and (
            map_positions.shape != (*map_vectors.shape[:3], 2)
        ):
            raise ValueError("map_positions must have shape [B, N, M, 2].")

        vector_mask = vector_mask.to(
            device=map_vectors.device,
            dtype=torch.bool,
        )
        polyline_mask = polyline_mask.to(
            device=map_vectors.device,
            dtype=torch.bool,
        )
        polyline_types = polyline_types.to(
            device=map_vectors.device,
            dtype=torch.long,
        )
        if torch.any(polyline_types < 0) or torch.any(
            polyline_types >= self.num_polyline_types
        ):
            raise ValueError(
                "polyline_types contains an id outside the configured vocabulary."
            )

        finite_vectors = torch.isfinite(map_vectors).all(dim=-1)
        valid_vectors = vector_mask & finite_vectors
        map_mask = polyline_mask & valid_vectors.any(dim=-1)
        safe_vectors = torch.where(
            valid_vectors.unsqueeze(-1),
            map_vectors,
            torch.zeros_like(map_vectors),
        )

        type_features = self.type_embedding(polyline_types)
        type_features = type_features.unsqueeze(-2).expand(
            *map_vectors.shape[:-1],
            self.type_embedding_dim,
        )
        node_features = torch.cat([safe_vectors, type_features], dim=-1)
        map_tokens, valid_vectors = self.local_subgraph(
            node_features,
            valid_vectors,
        )
        map_mask = map_mask & valid_vectors.any(dim=-1)
        map_tokens = map_tokens * map_mask.unsqueeze(-1).to(
            dtype=map_tokens.dtype
        )

        if map_positions is None:
            midpoints = 0.5 * (
                safe_vectors[..., :2] + safe_vectors[..., 2:4]
            )
            weights = valid_vectors.unsqueeze(-1).to(dtype=midpoints.dtype)
            map_positions = (midpoints * weights).sum(dim=-2)
            map_positions = map_positions / weights.sum(dim=-2).clamp_min(1.0)
        else:
            map_positions = map_positions.to(
                device=map_vectors.device,
                dtype=map_vectors.dtype,
            )
        map_positions = torch.nan_to_num(map_positions)
        map_positions = map_positions * map_mask.unsqueeze(-1).to(
            dtype=map_positions.dtype
        )

        return torch.nan_to_num(map_tokens), map_mask, map_positions
