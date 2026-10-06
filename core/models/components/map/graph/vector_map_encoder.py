#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from ..base import MapEncoder
from .local_subgraph import LocalSubgraph


class VectorMapEncoder(MapEncoder):
    """
    Encode map and past-agent polylines with one shared local subgraph.

    Map and agent semantics use separate embedding tables, but their resulting
    node features pass through the exact same ``LocalSubgraph`` weights.
    """

    def __init__(
        self,
        input_dim,
        embedding_dim,
        type_embedding_dim,
        num_polyline_types,
        num_agent_types,
        vector_attribute_dim,
        num_layers,
        dropout,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.type_embedding_dim = int(type_embedding_dim)
        self.num_polyline_types = int(num_polyline_types)
        self.num_agent_types = int(num_agent_types)
        self.vector_attribute_dim = int(vector_attribute_dim)

        self._validate_parameters()

        self.map_type_embedding = nn.Embedding(
            self.num_polyline_types,
            self.type_embedding_dim,
        )
        self.agent_type_embedding = nn.Embedding(
            self.num_agent_types,
            self.type_embedding_dim,
        )
        self.local_subgraph = LocalSubgraph(
            input_dim=(
                self.input_dim
                + self.type_embedding_dim
                + self.vector_attribute_dim
            ),
            output_dim=self.embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def _validate_parameters(self):
        """Validate configured vector-map encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if self.type_embedding_dim <= 0:
            raise ValueError("type_embedding_dim must be positive.")
        if self.num_polyline_types <= 0:
            raise ValueError("num_polyline_types must be positive.")
        if self.num_agent_types <= 0:
            raise ValueError("num_agent_types must be positive.")
        if self.vector_attribute_dim < 0:
            raise ValueError("vector_attribute_dim must be non-negative.")

    def forward(
        self,
        map_vectors,
        vector_mask,
        polyline_mask,
        polyline_types,
        map_positions=None,
        vector_attributes=None,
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
        return self._encode_polylines(
            vectors=map_vectors,
            vector_mask=vector_mask,
            polyline_mask=polyline_mask,
            polyline_types=polyline_types,
            type_embedding=self.map_type_embedding,
            num_types=self.num_polyline_types,
            positions=map_positions,
            vector_attributes=vector_attributes,
            name="map",
        )

    def encode_scene(
        self,
        map_vectors,
        vector_mask,
        polyline_mask,
        polyline_types,
        map_positions,
        agent_vectors,
        agent_vector_mask,
        agent_polyline_mask,
        agent_types,
        agent_positions,
        agent_vector_attributes,
        vector_attributes=None,
    ):
        """Encode map and agent polylines through the shared local subgraph."""
        map_output = self.forward(
            map_vectors=map_vectors,
            vector_mask=vector_mask,
            polyline_mask=polyline_mask,
            polyline_types=polyline_types,
            map_positions=map_positions,
            vector_attributes=vector_attributes,
        )
        agent_output = self._encode_polylines(
            vectors=agent_vectors,
            vector_mask=agent_vector_mask,
            polyline_mask=agent_polyline_mask,
            polyline_types=agent_types,
            type_embedding=self.agent_type_embedding,
            num_types=self.num_agent_types,
            positions=agent_positions,
            vector_attributes=agent_vector_attributes,
            name="agent",
        )
        return {
            "map": map_output,
            "agents": agent_output,
        }

    def _encode_polylines(
        self,
        vectors,
        vector_mask,
        polyline_mask,
        polyline_types,
        type_embedding,
        num_types,
        positions,
        vector_attributes,
        name,
    ):
        if vectors.dim() != 5 or vectors.size(-1) != self.input_dim:
            raise ValueError(
                f"{name}_vectors must have shape [B, N, P, K, "
                f"{self.input_dim}]."
            )
        if vector_mask.shape != vectors.shape[:-1]:
            raise ValueError("vector_mask must have shape [B, N, P, K].")
        if polyline_mask.shape != vectors.shape[:3]:
            raise ValueError("polyline_mask must have shape [B, N, P].")
        if polyline_types.shape != vectors.shape[:3]:
            raise ValueError("polyline_types must have shape [B, N, P].")
        if positions is not None and (
            positions.shape != (*vectors.shape[:3], 2)
        ):
            raise ValueError("positions must have shape [B, N, P, 2].")
        expected_attributes_shape = (
            *vectors.shape[:-1],
            self.vector_attribute_dim,
        )
        if vector_attributes is not None and (
            vector_attributes.shape != expected_attributes_shape
        ):
            raise ValueError(
                f"vector_attributes must have shape "
                f"{expected_attributes_shape}."
            )

        vector_mask = vector_mask.to(
            device=vectors.device,
            dtype=torch.bool,
        )
        polyline_mask = polyline_mask.to(
            device=vectors.device,
            dtype=torch.bool,
        )
        polyline_types = polyline_types.to(
            device=vectors.device,
            dtype=torch.long,
        )
        if torch.any(polyline_types < 0) or torch.any(
            polyline_types >= num_types
        ):
            raise ValueError(
                f"{name} polyline type is outside the configured vocabulary."
            )

        finite_vectors = torch.isfinite(vectors).all(dim=-1)
        valid_vectors = vector_mask & finite_vectors
        map_mask = polyline_mask & valid_vectors.any(dim=-1)
        safe_vectors = torch.where(
            valid_vectors.unsqueeze(-1),
            vectors,
            torch.zeros_like(vectors),
        )

        type_features = type_embedding(polyline_types)
        type_features = type_features.unsqueeze(-2).expand(
            *vectors.shape[:-1],
            self.type_embedding_dim,
        )
        if vector_attributes is None:
            vector_attributes = vectors.new_zeros(expected_attributes_shape)
        else:
            vector_attributes = vector_attributes.to(
                device=vectors.device,
                dtype=vectors.dtype,
            )
            vector_attributes = torch.nan_to_num(vector_attributes)
        node_features = torch.cat(
            [safe_vectors, type_features, vector_attributes],
            dim=-1,
        )
        map_tokens, valid_vectors = self.local_subgraph(
            node_features,
            valid_vectors,
        )
        map_mask = map_mask & valid_vectors.any(dim=-1)
        map_tokens = map_tokens * map_mask.unsqueeze(-1).to(
            dtype=map_tokens.dtype
        )

        if positions is None:
            midpoints = 0.5 * (
                safe_vectors[..., :2] + safe_vectors[..., 2:4]
            )
            weights = valid_vectors.unsqueeze(-1).to(dtype=midpoints.dtype)
            positions = (midpoints * weights).sum(dim=-2)
            positions = positions / weights.sum(dim=-2).clamp_min(1.0)
        else:
            positions = positions.to(
                device=vectors.device,
                dtype=vectors.dtype,
            )
        positions = torch.nan_to_num(positions)
        positions = positions * map_mask.unsqueeze(-1).to(
            dtype=positions.dtype
        )

        return torch.nan_to_num(map_tokens), map_mask, positions
