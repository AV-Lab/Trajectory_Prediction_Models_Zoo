#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


def build_mlp(input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.0):
    num_layers = int(num_layers)
    if num_layers <= 0:
        raise ValueError("num_layers must be positive.")

    layers = []
    last_dim = int(input_dim)
    hidden_dim = int(hidden_dim)
    output_dim = int(output_dim)

    for _ in range(num_layers - 1):
        layers.append(nn.Linear(last_dim, hidden_dim))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        last_dim = hidden_dim

    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


def masked_pool(values, mask, dim, mode="mean"):
    if mask is None:
        if mode == "mean":
            return values.mean(dim=dim)
        if mode == "max":
            return values.max(dim=dim).values
        raise ValueError(f"Unknown pooling mode: {mode}")

    value_dim = dim if dim >= 0 else values.dim() + dim
    mask_dim = value_dim
    mask = mask.to(device=values.device, dtype=torch.bool)
    value_mask = mask.unsqueeze(-1)

    if mode == "mean":
        weighted = values * value_mask.to(dtype=values.dtype)
        denom = mask.sum(dim=mask_dim, keepdim=True).clamp_min(1).to(dtype=values.dtype)
        return weighted.sum(dim=dim) / denom

    if mode == "max":
        neg_inf = torch.finfo(values.dtype).min
        masked = values.masked_fill(~value_mask, neg_inf)
        pooled = masked.max(dim=dim).values
        has_value = mask.any(dim=mask_dim, keepdim=False).unsqueeze(-1)
        return torch.where(has_value, pooled, torch.zeros_like(pooled))

    raise ValueError(f"Unknown pooling mode: {mode}")


class MapEncoder(nn.Module, ABC):
    """
    Base interface for map-context encoders.

    Implementations should accept preprocessed map tensors and return one
    embedding per target agent with shape [B, N, D].
    """

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass


class PolylineMLPEncoder(nn.Module):
    """
    Encode a polyline by applying an MLP to each point and pooling over points.

    Expected input shape is [..., M, F], where M is the number of sampled points
    and F is the per-point feature dimension.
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
        if hidden_dim is None:
            hidden_dim = embedding_dim

        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.pooling = str(pooling)
        self._validate_parameters()
        self.point_mlp = build_mlp(
            input_dim=self.input_dim,
            hidden_dim=hidden_dim,
            output_dim=embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def _validate_parameters(self):
        """Validate configured polyline-encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.pooling not in {"mean", "max"}:
            raise ValueError("pooling must be either 'mean' or 'max'.")

    def forward(self, points, point_mask=None):
        if points.dim() < 3 or points.size(-1) != self.input_dim:
            raise ValueError(f"points must have shape [..., M, {self.input_dim}].")

        finite_points = torch.isfinite(points).all(dim=-1)
        if point_mask is not None:
            if point_mask.shape != points.shape[:-1]:
                raise ValueError("point_mask shape must match points.shape[:-1].")
            finite_points = finite_points & point_mask.to(device=points.device, dtype=torch.bool)

        safe_points = torch.where(
            finite_points.unsqueeze(-1),
            points,
            torch.zeros_like(points),
        )
        point_features = self.point_mlp(safe_points)
        pooled = masked_pool(point_features, finite_points, dim=-2, mode=self.pooling)

        has_points = finite_points.any(dim=-1, keepdim=True).to(dtype=pooled.dtype)
        return pooled * has_points
