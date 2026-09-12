#!/usr/bin/env python3
"""Supervise GT-matching timesteps against one GT-selected reference route."""

import torch
import torch.nn as nn


class RouteFollowingLoss(nn.Module):
    """Choose one route by mean GT distance over all valid future timesteps.

    Only timesteps whose GT is within ``tolerance_m`` of that reference are
    supervised. The penalty is averaged over those timesteps, then over
    supervised entities. Prediction and attention never select the reference;
    ties use the first route. No matching GT timesteps means zero auxiliary loss.
    The same tolerance still defines the prediction penalty's dead zone.
    """

    def __init__(
        self,
        tolerance_m=0.5,
        reduction="mean",
        distance_chunk_elements=2000000,
    ):
        super().__init__()
        self.tolerance_m = float(tolerance_m)
        self.reduction = str(reduction)
        self.distance_chunk_elements = int(distance_chunk_elements)
        self.last_diagnostics = {}
        if not 0.0 <= self.tolerance_m < float("inf"):
            raise ValueError("tolerance_m must be finite and non-negative.")
        if self.reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be mean, sum, or none.")
        if self.distance_chunk_elements <= 0:
            raise ValueError("distance_chunk_elements must be positive.")

    @torch.no_grad()
    def reference_supervision(self, target_distances, route_mask, future_mask):
        """Return one reference mask [B,N,R] and supervised steps [B,N,R,T].

        Shared with visualization so reference selection and padding semantics
        stay identical. An entity with no valid route/future has no reference.
        """
        if route_mask.size(-1) == 0:
            return route_mask.clone(), torch.zeros_like(target_distances, dtype=torch.bool)
        valid_future = future_mask.any(dim=-1)
        valid_routes = route_mask & valid_future.unsqueeze(-1)
        mean_distance = target_distances.masked_fill(
            ~future_mask.unsqueeze(-2), 0.0,
        ).sum(dim=-1) / future_mask.sum(dim=-1).clamp_min(1).unsqueeze(-1)
        mean_distance = mean_distance.masked_fill(~valid_routes, float("inf"))
        reference_index = mean_distance.argmin(dim=-1, keepdim=True)
        route_indices = torch.arange(route_mask.size(-1), device=route_mask.device)
        reference_mask = valid_routes & (route_indices == reference_index)
        supervised_steps = (
            reference_mask.unsqueeze(-1)
            & future_mask.unsqueeze(-2)
            & (target_distances <= self.tolerance_m)
        )
        return reference_mask, supervised_steps

    def forward(self, prediction, output):
        if not isinstance(prediction, dict):
            raise TypeError("RouteFollowingLoss expects a prediction dictionary.")
        required = {
            "positions",
            "route_points",
            "route_point_mask",
            "route_mask",
            "route_follow_mask",
        }
        missing = required.difference(prediction)
        if missing:
            raise KeyError("Missing route-following fields: {}".format(
                ", ".join(sorted(missing))
            ))
        if "target_positions" not in output or "mask" not in output:
            raise KeyError(
                "RouteFollowingLoss requires target_positions and mask."
            )

        positions = prediction["positions"]
        target = output["target_positions"].to(positions)
        future_mask = output["mask"].to(
            device=positions.device, dtype=torch.bool,
        )
        if positions.dim() != 4 or positions.size(-1) != 2:
            raise ValueError(
                "RouteFollowingLoss supports single-mode positions [B,N,T,2]."
            )
        if target.shape != positions.shape or future_mask.shape != positions.shape[:-1]:
            raise ValueError("Prediction, target_positions, and mask must align.")

        route_points = prediction["route_points"].to(positions)
        point_mask = prediction["route_point_mask"].to(
            device=positions.device, dtype=torch.bool,
        )
        route_mask = prediction["route_mask"].to(
            device=positions.device, dtype=torch.bool,
        )
        follow_mask = prediction["route_follow_mask"].to(
            device=positions.device, dtype=torch.bool,
        )
        if route_points.dim() != 5 or route_points.size(-1) != 4:
            raise ValueError("route_points must have shape [B,N,R,P,4].")
        if route_points.shape[:2] != positions.shape[:2]:
            raise ValueError("Route and trajectory batch/agent dimensions must match.")
        if point_mask.shape != route_points.shape[:-1]:
            raise ValueError("route_point_mask must align with route_points.")
        if route_mask.shape != route_points.shape[:-2]:
            raise ValueError("route_mask must have shape [B,N,R].")
        if follow_mask.shape != positions.shape[:2]:
            raise ValueError("route_follow_mask must have shape [B,N].")
        if not torch.equal(route_mask, point_mask.any(dim=-1)):
            raise ValueError("route_mask must identify routes with valid points.")
        point_indices = torch.arange(
            point_mask.size(-1), device=positions.device,
        )
        expected_mask = point_indices.view(1, 1, 1, -1) < point_mask.sum(
            dim=-1, keepdim=True,
        )
        if not torch.equal(point_mask, expected_mask):
            raise ValueError("Valid route points must form a contiguous prefix.")
        if torch.any(route_mask & (point_mask.sum(dim=-1) < 2)):
            raise ValueError("Every valid route must contain at least two points.")

        # Mask before geometry arithmetic: arbitrary padded coordinates must not
        # contaminate the loss or its gradients (including NaN padding).
        positions = positions.masked_fill(~future_mask.unsqueeze(-1), 0.0)
        target = target.masked_fill(~future_mask.unsqueeze(-1), 0.0)
        route_points = route_points.masked_fill(~point_mask.unsqueeze(-1), 0.0)
        future_valid = future_mask.any(dim=-1)
        eligible = follow_mask & future_valid
        zero_per_entity = positions.sum(dim=(-1, -2)) * 0.0

        with torch.no_grad():
            target_distances = self._distances_to_routes(
                target, route_points, point_mask,
                route_mask & eligible.unsqueeze(-1),
            )
            reference_mask, supervised_steps = self.reference_supervision(
                target_distances, route_mask & eligible.unsqueeze(-1), future_mask,
            )
            valid_entity = supervised_steps.any(dim=-1).any(dim=-1)
            self.last_diagnostics = {
                "eligible_count": eligible.sum().detach(),
                # Coverage now means at least one supervised reference timestep.
                "covered_count": valid_entity.sum().detach(),
                "bypassed_count": (future_valid & ~eligible).sum().detach(),
            }

        if not valid_entity.any():
            if self.reduction == "none":
                return zero_per_entity
            return zero_per_entity.sum()

        prediction_distances = self._distances_to_routes(
            positions, route_points, point_mask,
            reference_mask & valid_entity.unsqueeze(-1),
        )
        # Replace invalid infinities before squaring, avoiding inf * 0 gradients.
        prediction_distances = prediction_distances.masked_fill(
            ~supervised_steps, 0.0,
        )
        penalty = torch.relu(prediction_distances - self.tolerance_m).square()
        matched_steps = supervised_steps.sum(dim=(-1, -2)).clamp_min(1)
        reference_cost = penalty.sum(dim=(-1, -2)) / matched_steps
        per_entity = torch.where(valid_entity, reference_cost, zero_per_entity)

        if self.reduction == "none":
            return per_entity
        if self.reduction == "sum":
            return per_entity[valid_entity].sum()
        return per_entity[valid_entity].mean()

    def _distances_to_routes(
        self,
        positions,
        route_points,
        point_mask,
        route_mask,
    ):
        """Compute exact point-to-polyline distances with bounded workspace."""
        batch_size, num_agents, time_steps, _ = positions.shape
        num_routes = route_points.size(2)
        num_segments = route_points.size(3) - 1
        if num_routes == 0:
            return positions.new_empty((batch_size, num_agents, 0, time_steps))
        entity_count = batch_size * num_agents
        flat_positions = positions.reshape(entity_count, time_steps, 2)
        flat_points = route_points[..., :2].reshape(
            entity_count, num_routes, route_points.size(3), 2,
        )
        flat_point_mask = point_mask.reshape(
            entity_count, num_routes, point_mask.size(-1),
        )
        flat_route_mask = route_mask.reshape(entity_count, num_routes)
        route_distances = []
        chunk_size = max(
            1,
            self.distance_chunk_elements // max(time_steps * num_segments, 1),
        )
        for route_index in range(num_routes):
            valid_indices = flat_route_mask[:, route_index].nonzero(
                as_tuple=False,
            ).squeeze(-1)
            flat_distance = positions.new_full(
                (flat_positions.size(0), time_steps), float("inf"),
            )
            chunks = []
            for start_index in range(0, valid_indices.numel(), chunk_size):
                indices = valid_indices[start_index:start_index + chunk_size]
                points = flat_points[indices, route_index]
                segment_start = points[:, :-1]
                segment_delta = points[:, 1:] - segment_start
                squared_length = segment_delta.square().sum(
                    dim=-1,
                ).clamp_min(1.0e-12)
                difference = (
                    flat_positions[indices].unsqueeze(-2)
                    - segment_start.unsqueeze(1)
                )
                fraction = (
                    difference * segment_delta.unsqueeze(1)
                ).sum(dim=-1) / squared_length.unsqueeze(1)
                projection = segment_start.unsqueeze(1) + (
                    fraction.clamp(0.0, 1.0).unsqueeze(-1)
                    * segment_delta.unsqueeze(1)
                )
                distance = torch.linalg.vector_norm(
                    flat_positions[indices].unsqueeze(-2) - projection,
                    dim=-1,
                )
                segment_mask = (
                    flat_point_mask[indices, route_index, :-1]
                    & flat_point_mask[indices, route_index, 1:]
                )
                distance = distance.masked_fill(
                    ~segment_mask.unsqueeze(1), float("inf"),
                ).min(dim=-1).values
                chunks.append(distance)
            if chunks:
                flat_distance = flat_distance.index_copy(
                    0, valid_indices, torch.cat(chunks, dim=0),
                )
            route_distances.append(flat_distance.reshape(
                batch_size, num_agents, time_steps,
            ))
        return torch.stack(route_distances, dim=2)
