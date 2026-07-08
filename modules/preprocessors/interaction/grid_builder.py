#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class GridAssignments:
    batch_index: torch.Tensor
    target_index: torch.Tensor
    neighbor_index: torch.Tensor
    cell_index: torch.Tensor
    relative_positions: torch.Tensor
    valid_pair_mask: torch.Tensor
    pair_cell_index: torch.Tensor
    num_batches: int
    num_agents: int
    grid_size: int

    @property
    def num_cells(self):
        return self.grid_size * self.grid_size

    @property
    def num_assignments(self):
        return int(self.cell_index.numel())

    def flattened_target_index(self):
        return self.batch_index * self.num_agents + self.target_index


class TargetCenteredGridBuilder(nn.Module):
    """
    Build target-centered grid assignments for pairwise agent interactions.
    """

    def __init__(self, grid_size=4, cell_size=2.0):
        super().__init__()

        grid_size = int(grid_size)
        cell_size = float(cell_size)

        if grid_size <= 0:
            raise ValueError("grid_size must be positive.")
        if cell_size <= 0.0:
            raise ValueError("cell_size must be positive.")

        self.grid_size = grid_size
        self.cell_size = cell_size

    @property
    def num_cells(self):
        return self.grid_size * self.grid_size

    @property
    def extent(self):
        return self.grid_size * self.cell_size

    def _validate_inputs(self, positions, agent_mask):
        if positions.dim() != 3 or positions.size(-1) != 2:
            raise ValueError("positions must have shape [B, N, 2].")

        if agent_mask.dim() != 2:
            raise ValueError("agent_mask must have shape [B, N].")

        if agent_mask.shape != positions.shape[:2]:
            raise ValueError("agent_mask shape must match positions[:2].")

    def forward(self, positions, agent_mask):
        self._validate_inputs(positions, agent_mask)

        device = positions.device
        batch_size, num_agents, _ = positions.shape

        finite_agent = torch.isfinite(positions).all(dim=-1)
        agent_mask = agent_mask.to(device=device, dtype=torch.bool) & finite_agent
        safe_positions = torch.where(
            finite_agent.unsqueeze(-1),
            positions,
            torch.zeros_like(positions),
        )

        target_positions = safe_positions.unsqueeze(2)
        neighbor_positions = safe_positions.unsqueeze(1)
        relative_positions = neighbor_positions - target_positions

        target_valid = agent_mask.unsqueeze(2)
        neighbor_valid = agent_mask.unsqueeze(1)
        pair_mask = target_valid & neighbor_valid

        if num_agents > 0:
            self_mask = torch.eye(num_agents, dtype=torch.bool, device=device).unsqueeze(0)
            pair_mask = pair_mask & ~self_mask

        half_extent = self.extent / 2.0
        scaled = (relative_positions + half_extent) / self.cell_size
        cell_xy = torch.floor(scaled).to(dtype=torch.long)
        cell_x = cell_xy[..., 0]
        cell_y = cell_xy[..., 1]

        inside = (
            (cell_x >= 0)
            & (cell_x < self.grid_size)
            & (cell_y >= 0)
            & (cell_y < self.grid_size)
        )

        valid_pair_mask = pair_mask & inside
        pair_cell_index = cell_x * self.grid_size + cell_y
        invalid_cell = torch.full_like(pair_cell_index, -1)
        pair_cell_index = torch.where(valid_pair_mask, pair_cell_index, invalid_cell)

        batch_index, target_index, neighbor_index = valid_pair_mask.nonzero(as_tuple=True)

        return GridAssignments(
            batch_index=batch_index,
            target_index=target_index,
            neighbor_index=neighbor_index,
            cell_index=pair_cell_index[valid_pair_mask],
            relative_positions=relative_positions[valid_pair_mask],
            valid_pair_mask=valid_pair_mask,
            pair_cell_index=pair_cell_index,
            num_batches=batch_size,
            num_agents=num_agents,
            grid_size=self.grid_size,
        )
