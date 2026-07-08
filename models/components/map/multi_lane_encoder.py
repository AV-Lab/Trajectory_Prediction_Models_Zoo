#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from .base import MapEncoder, PolylineMLPEncoder, masked_pool


class MultiLaneEncoder(MapEncoder):
    """
    Encode multiple candidate lane polylines per agent.

    Expected inputs:
        lane_polylines: [B, N, K_lane, M, 2]
        lane_mask: [B, N, K_lane]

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
        point_pooling="mean",
        lane_pooling="mean",
    ):
        super().__init__()

        if lane_pooling not in {"mean", "max"}:
            raise ValueError("lane_pooling must be either 'mean' or 'max'.")

        self.embedding_dim = int(embedding_dim)
        self.lane_pooling = lane_pooling
        self.polyline_encoder = PolylineMLPEncoder(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pooling=point_pooling,
        )

    def forward(self, lane_polylines, lane_mask, point_mask=None):
        if lane_polylines.dim() != 5:
            raise ValueError("lane_polylines must have shape [B, N, K_lane, M, 2].")
        if lane_mask.shape != lane_polylines.shape[:3]:
            raise ValueError("lane_mask must have shape [B, N, K_lane].")

        finite_lane = torch.isfinite(lane_polylines).all(dim=-1).any(dim=-1)
        valid_lane = lane_mask.to(device=lane_polylines.device, dtype=torch.bool) & finite_lane

        lane_embeddings = self.polyline_encoder(lane_polylines, point_mask=point_mask)
        lane_embeddings = lane_embeddings * valid_lane.unsqueeze(-1).to(dtype=lane_embeddings.dtype)

        map_embedding = masked_pool(
            lane_embeddings,
            valid_lane,
            dim=-2,
            mode=self.lane_pooling,
        )
        return torch.nan_to_num(map_embedding)
