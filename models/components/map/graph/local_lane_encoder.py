#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Encoder for lightweight local lane-segment features."""

import torch

from ..base import MapEncoder
from utils.neural import build_mlp


class LocalLaneEncoder(MapEncoder):
    """Encode independently selected lane segments into map tokens."""

    SEGMENT_FEATURE_DIM = 3

    def __init__(
        self,
        embedding_dim,
        max_segments,
        hidden_dim,
        num_layers,
        dropout,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.max_segments = int(max_segments)
        if hidden_dim is None:
            hidden_dim = embedding_dim
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()
        self.segment_mlp = build_mlp(
            input_dim=self.SEGMENT_FEATURE_DIM,
            hidden_dim=self.hidden_dim,
            output_dim=self.embedding_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )

    def _validate_parameters(self):
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if self.max_segments <= 0:
            raise ValueError("max_segments must be positive.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def forward(
        self,
        segment_geometry,
        segment_positions,
        segment_mask=None,
    ):
        """Return segment tokens, masks, and agent-relative positions."""
        if (
            segment_geometry.dim() != 4
            or segment_geometry.size(-2) != self.max_segments
            or segment_geometry.size(-1) != self.SEGMENT_FEATURE_DIM
        ):
            raise ValueError(
                "segment_geometry must have shape "
                f"[B,N,{self.max_segments},{self.SEGMENT_FEATURE_DIM}]."
            )
        if segment_positions.shape != segment_geometry.shape[:-1] + (2,):
            raise ValueError(
                "segment_positions must have shape "
                f"[B,N,{self.max_segments},2]."
            )
        if segment_mask is None:
            segment_mask = torch.ones(
                segment_geometry.shape[:-1],
                device=segment_geometry.device,
                dtype=torch.bool,
            )
        elif segment_mask.shape != segment_geometry.shape[:-1]:
            raise ValueError(
                f"segment_mask must have shape [B,N,{self.max_segments}]."
            )

        finite = torch.isfinite(segment_geometry).all(dim=-1)
        finite = finite & torch.isfinite(segment_positions).all(dim=-1)
        map_mask = segment_mask.to(
            device=segment_geometry.device,
            dtype=torch.bool,
        ) & finite
        safe_geometry = torch.where(
            map_mask.unsqueeze(-1),
            segment_geometry,
            torch.zeros_like(segment_geometry),
        )
        safe_positions = torch.where(
            map_mask.unsqueeze(-1),
            segment_positions.to(
                device=segment_geometry.device,
                dtype=segment_geometry.dtype,
            ),
            torch.zeros_like(segment_positions, device=segment_geometry.device),
        )
        float_mask = map_mask.to(dtype=segment_geometry.dtype).unsqueeze(-1)
        map_tokens = torch.nan_to_num(
            self.segment_mlp(safe_geometry) * float_mask
        )
        map_positions = torch.nan_to_num(safe_positions * float_mask)
        return map_tokens, map_mask, map_positions
