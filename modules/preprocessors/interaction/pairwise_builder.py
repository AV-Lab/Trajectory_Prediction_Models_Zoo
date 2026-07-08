#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PairwiseNeighbors:
    neighbor_index: torch.Tensor
    neighbor_mask: torch.Tensor
    distances: torch.Tensor
    relative_positions: torch.Tensor
    relative_displacements: torch.Tensor | None
    neighbor_displacements: torch.Tensor | None
    pair_mask: torch.Tensor
    num_batches: int
    num_agents: int
    max_neighbors: int


class PairwiseNeighborBuilder(nn.Module):
    """
    Build top-k pairwise neighbor assignments without a spatial grid.
    """

    def __init__(self, max_neighbors=4):
        super().__init__()

        max_neighbors = int(max_neighbors)
        if max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive.")

        self.max_neighbors = max_neighbors

    def _validate_inputs(self, positions, agent_mask, displacements):
        if positions.dim() != 3 or positions.size(-1) != 2:
            raise ValueError("positions must have shape [B, N, 2].")

        if agent_mask.dim() != 2:
            raise ValueError("agent_mask must have shape [B, N].")

        if agent_mask.shape != positions.shape[:2]:
            raise ValueError("agent_mask shape must match positions[:2].")

        if displacements is not None and displacements.shape != positions.shape:
            raise ValueError("displacements must have the same shape as positions: [B, N, 2].")

    def _pad_neighbors(self, tensor, fill_value=0):
        missing = self.max_neighbors - tensor.size(2)
        if missing <= 0:
            return tensor

        pad_shape = tensor.shape[:2] + (missing,) + tensor.shape[3:]
        padding = torch.full(
            pad_shape,
            fill_value,
            dtype=tensor.dtype,
            device=tensor.device,
        )
        return torch.cat([tensor, padding], dim=2)

    def _gather_pair_features(self, pair_features, neighbor_index):
        gather_index = neighbor_index.unsqueeze(-1).expand(
            *neighbor_index.shape,
            pair_features.size(-1),
        )
        return torch.gather(pair_features, dim=2, index=gather_index)

    def forward(self, positions, agent_mask, displacements=None):
        self._validate_inputs(positions, agent_mask, displacements)

        device = positions.device
        batch_size, num_agents, _ = positions.shape

        if num_agents == 0:
            empty_index = torch.empty(
                batch_size,
                0,
                self.max_neighbors,
                dtype=torch.long,
                device=device,
            )
            empty_bool = torch.empty(
                batch_size,
                0,
                self.max_neighbors,
                dtype=torch.bool,
                device=device,
            )
            empty_feature = positions.new_empty(batch_size, 0, self.max_neighbors, 2)
            return PairwiseNeighbors(
                neighbor_index=empty_index,
                neighbor_mask=empty_bool,
                distances=positions.new_empty(batch_size, 0, self.max_neighbors),
                relative_positions=empty_feature,
                relative_displacements=None,
                neighbor_displacements=None,
                pair_mask=torch.empty(batch_size, 0, 0, dtype=torch.bool, device=device),
                num_batches=batch_size,
                num_agents=0,
                max_neighbors=self.max_neighbors,
            )

        finite_agent = torch.isfinite(positions).all(dim=-1)
        valid_agent = agent_mask.to(device=device, dtype=torch.bool) & finite_agent
        safe_positions = torch.where(
            finite_agent.unsqueeze(-1),
            positions,
            torch.zeros_like(positions),
        )

        target_positions = safe_positions.unsqueeze(2)
        neighbor_positions = safe_positions.unsqueeze(1)
        relative_positions = neighbor_positions - target_positions

        target_valid = valid_agent.unsqueeze(2)
        neighbor_valid = valid_agent.unsqueeze(1)
        pair_mask = target_valid & neighbor_valid

        self_mask = torch.eye(num_agents, dtype=torch.bool, device=device).unsqueeze(0)
        pair_mask = pair_mask & ~self_mask

        distances = torch.linalg.norm(relative_positions, dim=-1)
        inf = torch.full_like(distances, float("inf"))
        distances = torch.where(pair_mask, distances, inf)

        topk_count = min(self.max_neighbors, num_agents)
        topk_distances, neighbor_index = torch.topk(
            distances,
            k=topk_count,
            dim=2,
            largest=False,
        )

        neighbor_mask = torch.gather(pair_mask, dim=2, index=neighbor_index)
        neighbor_mask = neighbor_mask & torch.isfinite(topk_distances)
        topk_relative_positions = self._gather_pair_features(
            relative_positions,
            neighbor_index,
        )

        relative_displacements = None
        neighbor_displacements = None
        if displacements is not None:
            finite_displacement = torch.isfinite(displacements).all(dim=-1)
            safe_displacements = torch.where(
                finite_displacement.unsqueeze(-1),
                displacements,
                torch.zeros_like(displacements),
            )
            target_displacements = safe_displacements.unsqueeze(2)
            all_neighbor_displacements = safe_displacements.unsqueeze(1).expand(
                -1,
                num_agents,
                -1,
                -1,
            )
            all_relative_displacements = all_neighbor_displacements - target_displacements
            relative_displacements = self._gather_pair_features(
                all_relative_displacements,
                neighbor_index,
            )
            neighbor_displacements = self._gather_pair_features(
                all_neighbor_displacements,
                neighbor_index,
            )

        if topk_count < self.max_neighbors:
            neighbor_index = self._pad_neighbors(neighbor_index, fill_value=0)
            neighbor_mask = self._pad_neighbors(neighbor_mask, fill_value=False)
            topk_distances = self._pad_neighbors(topk_distances, fill_value=float("inf"))
            topk_relative_positions = self._pad_neighbors(topk_relative_positions)
            if relative_displacements is not None:
                relative_displacements = self._pad_neighbors(relative_displacements)
            if neighbor_displacements is not None:
                neighbor_displacements = self._pad_neighbors(neighbor_displacements)

        neighbor_mask_float = neighbor_mask.unsqueeze(-1).to(dtype=positions.dtype)
        topk_relative_positions = topk_relative_positions * neighbor_mask_float
        if relative_displacements is not None:
            relative_displacements = relative_displacements * neighbor_mask_float
        if neighbor_displacements is not None:
            neighbor_displacements = neighbor_displacements * neighbor_mask_float

        return PairwiseNeighbors(
            neighbor_index=neighbor_index,
            neighbor_mask=neighbor_mask,
            distances=topk_distances,
            relative_positions=topk_relative_positions,
            relative_displacements=relative_displacements,
            neighbor_displacements=neighbor_displacements,
            pair_mask=pair_mask,
            num_batches=batch_size,
            num_agents=num_agents,
            max_neighbors=self.max_neighbors,
        )
