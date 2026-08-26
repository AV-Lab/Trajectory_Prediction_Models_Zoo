#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from ..base import MapEncoder
from utils.neural import build_mlp


class SimpleRouteEncoder(MapEncoder):
    """
    Encode K ranked target-centered routes into independent map tokens.

    Each fixed-size route is flattened in point order and encoded by a shared
    MLP. Route tokens remain separate so downstream models can choose their own
    aggregation or fusion strategy. Invalid routes produce zero tokens and
    positions.

    Expected inputs:
        routes ([B, N, K, M, 4]): Ranked routes as [x, y, dx, dy].
        route_mask ([B, N, K]): True where a route was found.

    Returns:
        map_tokens ([B, N, K, D]): One token per route.
        map_mask ([B, N, K]): True for valid route tokens.
        map_positions ([B, N, K, 2]): Mean target-centered route position.
    """

    #: Per-point route feature dimension (x, y, dx, dy).
    POINT_FEATURE_DIM = 4

    def __init__(
        self,
        embedding_dim,
        num_points,
        num_routes,
        hidden_dim,
        num_layers,
        dropout,
    ):
        """
        Initialize the simple-route encoder.

        Args:
            embedding_dim (int): Output embedding size D.
            num_points (int): Fixed number of ordered lane points M.
            num_routes (int): Fixed maximum number of ranked routes K.
            hidden_dim (int or None): Hidden size of the lane MLP (defaults to
                embedding_dim).
            num_layers (int): Number of layers in the lane MLP.
            dropout (float): Dropout in the lane MLP.
        """
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_points = int(num_points)
        self.num_routes = int(num_routes)
        if hidden_dim is None:
            hidden_dim = embedding_dim
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()

        # Flattening preserves the fixed order of all [x, y, dx, dy] points.
        self.lane_mlp = build_mlp(
            input_dim=self.num_points * self.POINT_FEATURE_DIM,
            hidden_dim=self.hidden_dim,
            output_dim=self.embedding_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        )

    def _validate_parameters(self):
        """Validate configured route-encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.num_points <= 0:
            raise ValueError("num_points must be positive.")
        if self.num_routes <= 0:
            raise ValueError("num_routes must be positive.")

    def forward(self, routes, route_mask=None):
        """
        Encode ranked route features into per-route map tokens.

        Args:
            routes (torch.Tensor): [B, N, K, M, 4] route features. For backward
                compatibility, [B, N, M, 4] is accepted when K=1.
            route_mask (torch.Tensor or None): [B, N, K] validity mask.

        Returns:
            tuple:
                map_tokens: [B, N, K, D], zeroed for invalid routes.
                map_mask: [B, N, K] boolean validity mask.
                map_positions: [B, N, K, 2], zeroed for invalid routes.

        Raises:
            ValueError: If routes or route_mask have the wrong shape.
        """
        if routes.dim() == 4 and self.num_routes == 1:
            routes = routes.unsqueeze(-3)
            if route_mask is not None and route_mask.dim() == 2:
                route_mask = route_mask.unsqueeze(-1)

        expected = (self.num_points, self.POINT_FEATURE_DIM)
        if (
            routes.dim() != 5
            or routes.size(-3) != self.num_routes
            or routes.shape[-2:] != expected
        ):
            raise ValueError(
                f"routes must have shape [B, N, {self.num_routes}, "
                f"{self.num_points}, {self.POINT_FEATURE_DIM}]."
            )

        if route_mask is None:
            route_mask = torch.ones(
                routes.shape[:3], device=routes.device, dtype=torch.bool
            )
        elif route_mask.shape != routes.shape[:3]:
            raise ValueError("route_mask must have shape [B, N, K].")

        route_mask = route_mask.to(device=routes.device, dtype=torch.bool)
        finite_routes = torch.isfinite(routes).all(dim=-1).all(dim=-1)
        map_mask = route_mask & finite_routes
        safe_routes = torch.where(
            map_mask[..., None, None],
            routes,
            torch.zeros_like(routes),
        )

        ordered_routes = safe_routes.flatten(start_dim=-2)
        route_embeddings = self.lane_mlp(ordered_routes)
        float_mask = map_mask.to(
            device=route_embeddings.device,
            dtype=route_embeddings.dtype,
        )
        map_tokens = torch.nan_to_num(
            route_embeddings * float_mask.unsqueeze(-1)
        )
        map_positions = safe_routes[..., :2].mean(dim=-2)
        map_positions = torch.nan_to_num(
            map_positions * float_mask.unsqueeze(-1)
        )
        return map_tokens, map_mask, map_positions
