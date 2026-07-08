#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .base import MapEncoder, PolylineMLPEncoder, build_mlp


class VectorNetStyleEncoder(MapEncoder):
    """
    Minimal VectorNet-style map encoder.

    This is not an exact VectorNet reproduction. It first encodes each local
    polyline independently, then applies a lightweight attention layer over
    the polyline embeddings to produce one map embedding per target agent.

    Expected inputs:
        map_polylines: [B, N, P, M, F]
        polyline_mask: [B, N, P]
        point_mask: optional [B, N, P, M]

    Returns:
        map_embedding: [B, N, D]
    """

    def __init__(
        self,
        input_dim=2,
        embedding_dim=32,
        polyline_embedding_dim=None,
        hidden_dim=None,
        num_layers=2,
        dropout=0.0,
        point_pooling="max",
    ):
        super().__init__()

        if polyline_embedding_dim is None:
            polyline_embedding_dim = embedding_dim
        if hidden_dim is None:
            hidden_dim = embedding_dim

        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.polyline_encoder = PolylineMLPEncoder(
            input_dim=input_dim,
            embedding_dim=polyline_embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pooling=point_pooling,
        )
        self.attention_score = nn.Linear(polyline_embedding_dim, 1)
        self.global_mlp = build_mlp(
            input_dim=polyline_embedding_dim,
            hidden_dim=hidden_dim,
            output_dim=embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(self, map_polylines, polyline_mask, point_mask=None):
        if map_polylines.dim() != 5 or map_polylines.size(-1) != self.input_dim:
            raise ValueError(f"map_polylines must have shape [B, N, P, M, {self.input_dim}].")
        if polyline_mask.shape != map_polylines.shape[:3]:
            raise ValueError("polyline_mask must have shape [B, N, P].")

        finite_polyline = torch.isfinite(map_polylines).all(dim=-1).any(dim=-1)
        valid_polyline = polyline_mask.to(device=map_polylines.device, dtype=torch.bool) & finite_polyline

        polyline_embeddings = self.polyline_encoder(map_polylines, point_mask=point_mask)
        polyline_embeddings = polyline_embeddings * valid_polyline.unsqueeze(-1).to(
            dtype=polyline_embeddings.dtype,
        )

        scores = self.attention_score(polyline_embeddings).squeeze(-1)
        scores = scores.masked_fill(~valid_polyline, -1.0e9)
        weights = torch.softmax(scores, dim=-1) * valid_polyline.to(dtype=scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)

        global_context = (polyline_embeddings * weights.unsqueeze(-1)).sum(dim=-2)
        map_embedding = self.global_mlp(global_context)
        has_context = valid_polyline.any(dim=-1, keepdim=True).to(dtype=map_embedding.dtype)
        return torch.nan_to_num(map_embedding * has_context)
