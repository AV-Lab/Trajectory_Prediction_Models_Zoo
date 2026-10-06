"""LaneNet-style map encoder for mmTransformer."""

import math

import torch
import torch.nn as nn

from core.models.components.map.base import MapEncoder

from core.models.sota.mm_transformer.transformer import TransformerEncoder


class MMTransformerMapEncoder(MapEncoder):
    """Encode fixed ten-point lanes with local aggregation and self-attention."""

    def __init__(
        self,
        point_dim,
        embedding_dim,
        local_hidden_dim,
        num_local_layers,
        num_attention_heads,
        feedforward_dim,
        num_attention_layers,
        dropout,
    ):
        """Initialize LaneNet and its lane-level Transformer encoder."""
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        layers = []
        current = int(point_dim) + 2
        for _ in range(int(num_local_layers)):
            layers.extend([
                nn.Linear(current, int(local_hidden_dim)),
                nn.LayerNorm(int(local_hidden_dim)),
                nn.ReLU(),
            ])
            current = int(local_hidden_dim) * 2
        self.local_layers = nn.ModuleList(layers)
        self.output = nn.Linear(int(local_hidden_dim) * 2, int(embedding_dim))
        self.lane_encoder = TransformerEncoder(
            embedding_dim,
            num_attention_heads,
            feedforward_dim,
            num_attention_layers,
            dropout,
        )

    def forward(self, lanes, point_mask, lane_mask):
        """Encode ``lanes [B,L,P,5]`` into ``[B,L,D]`` lane tokens."""
        start = lanes[..., :-1, :]
        end = lanes[..., 1:, :]
        segment_mask = point_mask[..., :-1] & point_mask[..., 1:]
        # Official LaneNet uses one seven-dimensional vector per adjacent
        # point pair: start XY, end XY, and the lane's three semantic values.
        features = torch.cat([start[..., :2], end[..., :2], start[..., 2:]], dim=-1)
        hidden = features
        modules = list(self.local_layers)
        for index in range(0, len(modules), 3):
            projected = modules[index + 2](modules[index + 1](modules[index](hidden)))
            projected = projected * segment_mask.unsqueeze(-1).to(projected.dtype)
            pooled = projected.masked_fill(
                ~segment_mask.unsqueeze(-1), torch.finfo(projected.dtype).min
            ).max(dim=-2, keepdim=True).values
            has_segment = segment_mask.any(dim=-1, keepdim=True).unsqueeze(-1)
            pooled = torch.where(has_segment, pooled, torch.zeros_like(pooled))
            hidden = torch.cat([projected, pooled.expand_as(projected)], dim=-1)
        local = hidden.masked_fill(
            ~segment_mask.unsqueeze(-1), torch.finfo(hidden.dtype).min
        ).max(dim=-2).values
        local = torch.where(
            segment_mask.any(dim=-1, keepdim=True),
            local,
            torch.zeros_like(local),
        )
        tokens = self.output(local) * math.sqrt(self.embedding_dim)
        return self.lane_encoder(tokens, lane_mask), lane_mask
