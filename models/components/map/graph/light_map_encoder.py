#!/usr/bin/env python3
"""Masked temporal-convolution encoding of LightMap route hypotheses."""

import torch
import torch.nn as nn


class _MaskedResidualConv1D(nn.Module):
    """One residual convolution that cannot populate padded route points."""

    def __init__(self, embedding_dim, dilation, dropout):
        super().__init__()
        self.convolution = nn.Conv1d(
            embedding_dim,
            embedding_dim,
            kernel_size=3,
            padding=int(dilation),
            dilation=int(dilation),
        )
        self.normalization = nn.LayerNorm(embedding_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, values, point_mask):
        update = self.convolution(values.transpose(1, 2)).transpose(1, 2)
        update = self.dropout(self.activation(self.normalization(update)))
        mask = point_mask.to(dtype=values.dtype).unsqueeze(-1)
        return (values + update) * mask


class LightMapEncoder(nn.Module):
    """Encode ordered routes into point features and pooled route summaries."""

    def __init__(
        self,
        embedding_dim=128,
        hidden_dim=128,
        dilations=(1, 2, 4),
        dropout=0.0,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        hidden_dim = int(hidden_dim)
        dilations = tuple(int(value) for value in dilations)
        if self.embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("embedding_dim and hidden_dim must be positive.")
        if hidden_dim != self.embedding_dim:
            raise ValueError("hidden_dim must equal embedding_dim for residual blocks.")
        if not dilations or any(value <= 0 for value in dilations):
            raise ValueError("dilations must contain positive integers.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.point_projection = nn.Sequential(
            nn.Linear(4, self.embedding_dim),
            nn.LayerNorm(self.embedding_dim),
            nn.GELU(),
        )
        self.route_convolutions = nn.ModuleList([
            _MaskedResidualConv1D(
                self.embedding_dim, dilation, dropout,
            )
            for dilation in dilations
        ])
        self.route_projection = nn.Sequential(
            nn.Linear(3 * self.embedding_dim, self.embedding_dim),
            nn.LayerNorm(self.embedding_dim),
        )

    def forward(
        self,
        route_points,
        route_point_mask,
        route_mask,
        **unused,
    ):
        """Return masked point features, route summaries, and both masks."""
        del unused
        if route_points.dim() != 5 or route_points.size(-1) != 4:
            raise ValueError("route_points must have shape [B,N,R,P,4].")
        if route_point_mask.shape != route_points.shape[:-1]:
            raise ValueError("route_point_mask must align with route_points.")
        if route_mask.shape != route_points.shape[:-2]:
            raise ValueError("route_mask must have shape [B,N,R].")

        point_mask = route_point_mask.to(
            device=route_points.device, dtype=torch.bool,
        )
        route_mask = route_mask.to(
            device=route_points.device, dtype=torch.bool,
        )
        if not torch.equal(route_mask, point_mask.any(dim=-1)):
            raise ValueError("route_mask must identify routes with valid points.")

        batch_size, num_agents, num_routes, num_points, _ = route_points.shape
        if num_routes < 1 or num_points < 2:
            raise ValueError("Route tensors require R >= 1 and P >= 2.")
        if not torch.isfinite(route_points[point_mask]).all():
            raise ValueError("Valid route points must be finite.")
        flat_points = route_points.reshape(-1, num_points, 4)
        flat_point_mask = point_mask.reshape(-1, num_points)
        lengths = flat_point_mask.sum(dim=-1)
        expected_mask = torch.arange(
            num_points, device=route_points.device,
        ).unsqueeze(0) < lengths.unsqueeze(-1)
        if not torch.equal(flat_point_mask, expected_mask):
            raise ValueError("Valid route points must form a contiguous prefix.")
        if torch.any(route_mask.reshape(-1) & (lengths < 2)):
            raise ValueError("Every valid route must contain at least two points.")
        mask_values = flat_point_mask.to(route_points).unsqueeze(-1)
        flat_points = flat_points.masked_fill(~flat_point_mask.unsqueeze(-1), 0.0)
        values = self.point_projection(flat_points) * mask_values
        for convolution in self.route_convolutions:
            values = convolution(values, flat_point_mask)

        safe_lengths = lengths.clamp_min(1)
        first = values[:, 0]
        last_indices = (safe_lengths - 1).view(-1, 1, 1).expand(
            -1, 1, self.embedding_dim,
        )
        last = values.gather(1, last_indices).squeeze(1)
        mean = values.sum(dim=1) / safe_lengths.to(values).unsqueeze(-1)
        tokens = self.route_projection(torch.cat((first, mean, last), dim=-1))
        flat_route_mask = route_mask.reshape(-1)
        tokens = tokens * flat_route_mask.to(tokens).unsqueeze(-1)
        tokens = tokens.reshape(
            batch_size, num_agents, num_routes, self.embedding_dim,
        )
        return {
            "route_tokens": tokens,
            "point_features": values.reshape(
                batch_size, num_agents, num_routes, num_points, self.embedding_dim,
            ),
            "route_mask": route_mask,
            "point_mask": point_mask,
        }
