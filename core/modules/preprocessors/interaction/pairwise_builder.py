#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class PairwiseNeighbors:
    agent_mask: torch.Tensor
    neighbor_index: torch.Tensor
    neighbor_mask: torch.Tensor
    distances: torch.Tensor
    relative_positions: torch.Tensor
    relative_displacements: Optional[torch.Tensor]
    neighbor_displacements: Optional[torch.Tensor]
    pair_mask: torch.Tensor
    num_agents: int
    max_neighbors: int


class PairwiseNeighborBuilder(nn.Module):
    """
    Build radius-limited nearest-neighbor assignments in two dimensions.
    """

    def __init__(self, max_neighbors, radius):
        """Initialize pairwise neighbor selection.

        Args:
            max_neighbors: Maximum number of retained neighbors per target.
            radius: Maximum target-to-neighbor distance in input coordinates.

        Returns:
            None.
        """
        super().__init__()

        self.max_neighbors = int(max_neighbors)
        self.radius = float(radius)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured neighbor-selection parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive.")
        if self.radius <= 0.0:
            raise ValueError("radius must be positive.")

    def _validate_inputs(self, positions, agent_mask, displacements):
        """Validate one scene's position, mask, and displacement tensors.

        Args:
            positions: Agent positions shaped ``[N, D]`` with ``D >= 2``.
            agent_mask: Valid-agent mask shaped ``[N]``.
            displacements: Optional agent displacements shaped ``[N, D]``.

        Returns:
            None.
        """
        if positions.dim() != 2 or positions.size(-1) < 2:
            raise ValueError(
                "positions must have shape [N, D] with D >= 2."
            )

        if agent_mask.dim() != 1:
            raise ValueError("agent_mask must have shape [N].")

        if agent_mask.shape != positions.shape[:1]:
            raise ValueError("agent_mask shape must match positions[:1].")

        if (
            displacements is not None
            and (
                displacements.dim() != 2
                or displacements.size(-1) < 2
                or displacements.size(0) != positions.size(0)
            )
        ):
            raise ValueError(
                "displacements must have shape [N, D] with D >= 2 "
                "and match the number of positions."
            )

    def _pad_neighbors(self, tensor, fill_value=0):
        """Pad a selected-neighbor tensor to ``max_neighbors``.

        Args:
            tensor: Tensor whose second dimension contains selected neighbors.
            fill_value: Value assigned to padded neighbor slots.

        Returns:
            Tensor with second dimension equal to ``max_neighbors``.
        """
        missing = self.max_neighbors - tensor.size(1)
        if missing <= 0:
            return tensor

        pad_shape = tensor.shape[:1] + (missing,) + tensor.shape[2:]
        padding = torch.full(
            pad_shape,
            fill_value,
            dtype=tensor.dtype,
            device=tensor.device,
        )
        return torch.cat([tensor, padding], dim=1)

    def _gather_pair_features(self, pair_features, neighbor_index):
        """Gather pair features at selected neighbor indices.

        Args:
            pair_features: Pair tensor shaped ``[N, N, F]``.
            neighbor_index: Selected neighbor indices shaped ``[N, K]``.

        Returns:
            Selected pair features shaped ``[N, K, F]``.
        """
        gather_index = neighbor_index.unsqueeze(-1).expand(
            *neighbor_index.shape,
            pair_features.size(-1),
        )
        return torch.gather(pair_features, dim=1, index=gather_index)

    def forward(self, positions, agent_mask, displacements=None):
        """Select each valid target's nearest neighbors within the radius.

        Args:
            positions: Agent positions shaped ``[N, D]`` with ``D >= 2``.
            agent_mask: Valid-agent mask shaped ``[N]``.
            displacements: Optional agent displacements shaped ``[N, D]``.

        Returns:
            ``PairwiseNeighbors`` containing padded neighbor indices, masks,
            distances, relative positions, and optional displacement features.
        """
        self._validate_inputs(positions, agent_mask, displacements)

        pairwise_positions = positions[:, :2]
        pairwise_displacements = (
            None
            if displacements is None
            else displacements[:, :2].to(
                device=positions.device,
                dtype=positions.dtype,
            )
        )
        device = positions.device
        num_agents = positions.size(0)

        if num_agents == 0:
            empty_index = torch.empty(
                0,
                self.max_neighbors,
                dtype=torch.long,
                device=device,
            )
            empty_bool = torch.empty(
                0,
                self.max_neighbors,
                dtype=torch.bool,
                device=device,
            )
            empty_feature = positions.new_empty(0, self.max_neighbors, 2)
            return PairwiseNeighbors(
                agent_mask=agent_mask.to(device=device, dtype=torch.bool),
                neighbor_index=empty_index,
                neighbor_mask=empty_bool,
                distances=positions.new_empty(0, self.max_neighbors),
                relative_positions=empty_feature,
                relative_displacements=None,
                neighbor_displacements=None,
                pair_mask=torch.empty(0, 0, dtype=torch.bool, device=device),
                num_agents=0,
                max_neighbors=self.max_neighbors,
            )

        finite_agent = torch.isfinite(pairwise_positions).all(dim=-1)
        valid_agent = agent_mask.to(device=device, dtype=torch.bool) & finite_agent
        safe_positions = torch.where(
            finite_agent.unsqueeze(-1),
            pairwise_positions,
            torch.zeros_like(pairwise_positions),
        )

        target_positions = safe_positions.unsqueeze(1)
        neighbor_positions = safe_positions.unsqueeze(0)
        relative_positions = neighbor_positions - target_positions

        target_valid = valid_agent.unsqueeze(1)
        neighbor_valid = valid_agent.unsqueeze(0)
        pair_mask = target_valid & neighbor_valid

        self_mask = torch.eye(num_agents, dtype=torch.bool, device=device)
        pair_mask = pair_mask & ~self_mask

        distances = torch.linalg.norm(relative_positions, dim=-1)
        pair_mask = pair_mask & (distances <= self.radius)
        inf = torch.full_like(distances, float("inf"))
        distances = torch.where(pair_mask, distances, inf)

        topk_count = min(self.max_neighbors, num_agents)
        topk_distances, neighbor_index = torch.topk(
            distances,
            k=topk_count,
            dim=1,
            largest=False,
        )

        neighbor_mask = torch.gather(pair_mask, dim=1, index=neighbor_index)
        neighbor_mask = neighbor_mask & torch.isfinite(topk_distances)
        topk_relative_positions = self._gather_pair_features(
            relative_positions,
            neighbor_index,
        )

        relative_displacements = None
        neighbor_displacements = None
        if pairwise_displacements is not None:
            finite_displacement = torch.isfinite(
                pairwise_displacements
            ).all(dim=-1)
            safe_displacements = torch.where(
                finite_displacement.unsqueeze(-1),
                pairwise_displacements,
                torch.zeros_like(pairwise_displacements),
            )
            target_displacements = safe_displacements.unsqueeze(1)
            all_neighbor_displacements = safe_displacements.unsqueeze(0).expand(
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
            agent_mask=valid_agent,
            neighbor_index=neighbor_index,
            neighbor_mask=neighbor_mask,
            distances=topk_distances,
            relative_positions=topk_relative_positions,
            relative_displacements=relative_displacements,
            neighbor_displacements=neighbor_displacements,
            pair_mask=pair_mask,
            num_agents=num_agents,
            max_neighbors=self.max_neighbors,
        )
