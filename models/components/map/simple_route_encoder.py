#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from .base import MapEncoder, build_mlp


class SimpleRouteEncoder(MapEncoder):
    """
    Encode K ranked target-local routes per agent into one map embedding.

    Each fixed-size route is flattened in point order and encoded by a shared
    MLP. For K > 1, ranked route embeddings and their mask are fused by a second
    MLP. Agents without a route are zeroed via route_mask.

    Expected inputs:
        routes ([B, N, K, M, 4]): Ranked routes as [x, y, dx, dy].
        route_mask ([B, N, K]): True where a route was found.

    Returns:
        map_embedding ([B, N, D]): One map-context embedding per agent.
    """

    #: Per-point route feature dimension (x, y, dx, dy).
    POINT_FEATURE_DIM = 4

    def __init__(
        self,
        embedding_dim=32,
        num_points=20,
        num_routes=1,
        hidden_dim=None,
        num_layers=2,
        dropout=0.0,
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
        if self.num_points <= 0:
            raise ValueError("num_points must be positive.")
        self.num_routes = int(num_routes)
        if self.num_routes <= 0:
            raise ValueError("num_routes must be positive.")
        if hidden_dim is None:
            hidden_dim = embedding_dim

        # Flattening preserves the fixed order of all [x, y, dx, dy] points.
        self.lane_mlp = build_mlp(
            input_dim=self.num_points * self.POINT_FEATURE_DIM,
            hidden_dim=hidden_dim,
            output_dim=embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        # K=1 intentionally has no fusion module, preserving the current
        # single-route architecture and checkpoint parameter keys.
        self.route_fusion = (
            build_mlp(
                input_dim=self.num_routes * embedding_dim + self.num_routes,
                hidden_dim=embedding_dim,
                output_dim=embedding_dim,
                num_layers=2,
                dropout=dropout,
            )
            if self.num_routes > 1
            else None
        )

    def forward(self, routes, route_mask=None):
        """
        Encode ranked route features into a per-agent map embedding.

        Args:
            routes (torch.Tensor): [B, N, K, M, 4] route features. For backward
                compatibility, [B, N, M, 4] is accepted when K=1.
            route_mask (torch.Tensor or None): [B, N, K] validity mask.

        Returns:
            torch.Tensor: [B, N, D] map embedding, zeroed where no route exists.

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

        ordered_routes = routes.flatten(start_dim=-2)
        route_embeddings = self.lane_mlp(ordered_routes)
        float_mask = route_mask.to(
            device=route_embeddings.device,
            dtype=route_embeddings.dtype,
        )
        route_embeddings = route_embeddings * float_mask.unsqueeze(-1)

        if self.route_fusion is None:
            map_embedding = route_embeddings.squeeze(-2)
        else:
            ranked_routes = route_embeddings.flatten(start_dim=-2)
            fusion_input = torch.cat([ranked_routes, float_mask], dim=-1)
            map_embedding = self.route_fusion(fusion_input)

        has_route = route_mask.any(dim=-1, keepdim=True).to(
            dtype=map_embedding.dtype
        )
        return torch.nan_to_num(map_embedding * has_route)
