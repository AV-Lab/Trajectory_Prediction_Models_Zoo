#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from .base import MapEncoder, PolylineMLPEncoder


class SimpleLaneEncoder(MapEncoder):
    """
    Encode one target-local lane polyline per agent.

    Expected inputs:
        lane_points: [B, N, M, 2]
        lane_mask: optional [B, N]

    Returns:
        map_embedding: [B, N, D]
    """

    def __init__(
        self,
        input_dim=2,
        embedding_dim=32,
        hidden_dim=None,
        num_layers=2,
        dropout=0.0,
        pooling="mean",
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.polyline_encoder = PolylineMLPEncoder(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pooling=pooling,
        )

    def forward(self, lane_points, lane_mask=None, point_mask=None):
        if lane_points.dim() != 4:
            raise ValueError("lane_points must have shape [B, N, M, 2].")

        embedding = self.polyline_encoder(lane_points, point_mask=point_mask)

        if lane_mask is not None:
            if lane_mask.shape != lane_points.shape[:2]:
                raise ValueError("lane_mask must have shape [B, N].")
            embedding = embedding * lane_mask.to(
                device=embedding.device,
                dtype=embedding.dtype,
            ).unsqueeze(-1)

        return torch.nan_to_num(embedding)
