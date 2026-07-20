#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .base import MapEncoder, PolylineMLPEncoder, build_mlp


class SingleLaneEncoder(MapEncoder):
    """
    Encode one nearest target-local lane per agent, with direction and
    situatedness features, into a single map embedding.

    The lane polyline (position + direction) is encoded by a per-point MLP and
    pooled into one vector per agent; the agent's lane offset/alignment scalars
    are then concatenated and projected to the final embedding. Agents without a
    lane are zeroed via lane_mask.

    Expected inputs:
        lane_points ([B, N, M, 4]): Per agent, the nearest lane resampled to M
            points as [x, y, dx, dy] in the agent's local frame.
        lane_offset ([B, N, 2]): Per agent, [lateral_offset, heading_alignment].
        lane_mask ([B, N], optional): True where a lane was found.

    Returns:
        map_embedding ([B, N, D]): One map-context embedding per agent.
    """

    #: Per-point feature dimension expected in lane_points (x, y, dx, dy).
    POINT_FEATURE_DIM = 4
    #: Number of situatedness features (lateral offset, heading alignment).
    OFFSET_FEATURE_DIM = 2

    def __init__(
        self,
        embedding_dim=32,
        hidden_dim=None,
        num_layers=2,
        dropout=0.0,
        pooling="mean",
    ):
        """
        Initialize the single-lane encoder.

        Args:
            embedding_dim (int): Output embedding size D.
            hidden_dim (int or None): Hidden size of the per-point MLP (defaults
                to embedding_dim).
            num_layers (int): Number of layers in the per-point MLP.
            dropout (float): Dropout in the per-point MLP.
            pooling (str): "mean" or "max" pooling over lane points.
        """
        super().__init__()
        self.embedding_dim = int(embedding_dim)

        # Encode the lane polyline (position + direction) into one vector.
        self.polyline_encoder = PolylineMLPEncoder(
            input_dim=self.POINT_FEATURE_DIM,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pooling=pooling,
        )

        # Fuse the pooled lane embedding with the offset/alignment scalars.
        self.fusion = build_mlp(
            input_dim=embedding_dim + self.OFFSET_FEATURE_DIM,
            hidden_dim=embedding_dim,
            output_dim=embedding_dim,
            num_layers=2,
            dropout=dropout,
        )

    def forward(self, lane_points, lane_offset=None, lane_mask=None, point_mask=None):
        """
        Encode single-lane features into a per-agent map embedding.

        Args:
            lane_points (torch.Tensor): [B, N, M, 4] lane position + direction.
            lane_offset (torch.Tensor or None): [B, N, 2] offset/alignment; zeros
                are used if not provided.
            lane_mask (torch.Tensor or None): [B, N] validity mask per agent.
            point_mask (torch.Tensor or None): [B, N, M] per-point mask.

        Returns:
            torch.Tensor: [B, N, D] map embedding, zeroed where lane_mask is False.

        Raises:
            ValueError: If lane_points or lane_offset have the wrong shape.
        """
        if lane_points.dim() != 4 or lane_points.size(-1) != self.POINT_FEATURE_DIM:
            raise ValueError("lane_points must have shape [B, N, M, 4].")

        lane_embedding = self.polyline_encoder(lane_points, point_mask=point_mask)

        if lane_offset is None:
            lane_offset = lane_points.new_zeros(
                lane_points.shape[0], lane_points.shape[1], self.OFFSET_FEATURE_DIM
            )
        elif lane_offset.shape != lane_points.shape[:2] + (self.OFFSET_FEATURE_DIM,):
            raise ValueError("lane_offset must have shape [B, N, 2].")

        fused = self.fusion(torch.cat([lane_embedding, lane_offset], dim=-1))

        if lane_mask is not None:
            if lane_mask.shape != lane_points.shape[:2]:
                raise ValueError("lane_mask must have shape [B, N].")
            fused = fused * lane_mask.to(device=fused.device, dtype=fused.dtype).unsqueeze(-1)

        return torch.nan_to_num(fused)