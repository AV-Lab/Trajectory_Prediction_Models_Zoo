#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid_builder import TargetCenteredGridBuilder


class OccupancyGridPreprocessor(nn.Module):
    """
    Build binary target-centered occupancy grids from scene-agent tensors.

    Consumes:
        positions: [B, N, 2]
        agent_mask: [B, N]

    Produces:
        {
            "grid": [B, N, grid_size * grid_size],
            "agent_mask": [B, N],
        }
    """

    def __init__(self, grid_size=4, cell_size=2.0):
        super().__init__()
        self.grid_builder = TargetCenteredGridBuilder(
            grid_size=grid_size,
            cell_size=cell_size,
        )

    @property
    def num_cells(self):
        return self.grid_builder.num_cells

    def forward(self, positions, agent_mask, displacements=None, hidden_states=None):
        assignments = self.grid_builder(positions, agent_mask)

        batch_size, num_agents = positions.shape[:2]
        flat_grid = positions.new_zeros(batch_size * num_agents, assignments.num_cells)

        if assignments.num_assignments > 0:
            rows = assignments.flattened_target_index()
            flat_grid[rows, assignments.cell_index] = 1.0

        return {
            "grid": flat_grid.view(batch_size, num_agents, assignments.num_cells),
            "agent_mask": agent_mask.to(device=positions.device, dtype=torch.bool),
        }


class DirectionalGridPreprocessor(nn.Module):
    """
    Build target-centered grids with per-cell displacement features.

    Consumes:
        positions: [B, N, 2]
        agent_mask: [B, N]
        displacements: [B, N, 2]

    Produces:
        {
            "grid": [B, N, grid_size * grid_size, 2],
            "agent_mask": [B, N],
        }
    """

    VALID_VALUE_MODES = {"relative", "neighbor"}

    def __init__(
        self,
        grid_size=4,
        cell_size=2.0,
        value_mode="relative",
        normalize=False,
        eps=1e-8,
    ):
        super().__init__()

        if value_mode not in self.VALID_VALUE_MODES:
            valid = ", ".join(sorted(self.VALID_VALUE_MODES))
            raise ValueError(f"value_mode must be one of: {valid}.")

        self.grid_builder = TargetCenteredGridBuilder(
            grid_size=grid_size,
            cell_size=cell_size,
        )
        self.value_mode = value_mode
        self.normalize = bool(normalize)
        self.eps = float(eps)
        self.cell_feature_dim = 2

    @property
    def num_cells(self):
        return self.grid_builder.num_cells

    def _validate_displacements(self, displacements, positions):
        if displacements is None:
            raise ValueError("DirectionalGridPreprocessor requires displacements with shape [B, N, 2].")

        if displacements.shape != positions.shape:
            raise ValueError("displacements must have the same shape as positions: [B, N, 2].")

    def _assignment_values(self, assignments, displacements):
        neighbor_disp = displacements[
            assignments.batch_index,
            assignments.neighbor_index,
        ]

        if self.value_mode == "neighbor":
            values = neighbor_disp
        else:
            target_disp = displacements[
                assignments.batch_index,
                assignments.target_index,
            ]
            values = neighbor_disp - target_disp

        values = torch.where(torch.isfinite(values), values, torch.zeros_like(values))

        if self.normalize:
            values = F.normalize(values, p=2, dim=-1, eps=self.eps)

        return values

    def forward(self, positions, agent_mask, displacements=None, hidden_states=None):
        self._validate_displacements(displacements, positions)
        displacements = displacements.to(device=positions.device, dtype=positions.dtype)
        assignments = self.grid_builder(positions, agent_mask)

        batch_size, num_agents = positions.shape[:2]
        flat_grid = positions.new_zeros(
            batch_size * num_agents,
            assignments.num_cells,
            self.cell_feature_dim,
        )
        counts = positions.new_zeros(
            batch_size * num_agents,
            assignments.num_cells,
            1,
        )

        if assignments.num_assignments > 0:
            rows = assignments.flattened_target_index()
            cells = assignments.cell_index
            values = self._assignment_values(assignments, displacements)
            ones = torch.ones(values.shape[:-1] + (1,), dtype=positions.dtype, device=positions.device)

            flat_grid.index_put_((rows, cells), values, accumulate=True)
            counts.index_put_((rows, cells), ones, accumulate=True)
            flat_grid = flat_grid / counts.clamp_min(1.0)

        return {
            "grid": flat_grid.view(batch_size, num_agents, assignments.num_cells, self.cell_feature_dim),
            "agent_mask": agent_mask.to(device=positions.device, dtype=torch.bool),
        }


class HiddenStateGridPreprocessor(nn.Module):
    """
    Build target-centered grids with pooled neighbor hidden states.
    """

    VALID_AGGREGATIONS = {"mean", "sum"}

    def __init__(
        self,
        grid_size=4,
        cell_size=2.0,
        hidden_state_dim=64,
        aggregation="mean",
    ):
        super().__init__()

        if aggregation not in self.VALID_AGGREGATIONS:
            valid = ", ".join(sorted(self.VALID_AGGREGATIONS))
            raise ValueError(f"aggregation must be one of: {valid}.")

        self.grid_builder = TargetCenteredGridBuilder(
            grid_size=grid_size,
            cell_size=cell_size,
        )
        self.hidden_state_dim = int(hidden_state_dim)
        self.aggregation = aggregation

    @property
    def num_cells(self):
        return self.grid_builder.num_cells

    def _validate_hidden_states(self, hidden_states, positions):
        if hidden_states is None:
            raise ValueError(
                "HiddenStateGridPreprocessor requires hidden_states with shape [B, N, hidden_state_dim]."
            )

        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must have shape [B, N, hidden_state_dim].")

        if hidden_states.shape[:2] != positions.shape[:2]:
            raise ValueError("hidden_states must match positions batch and agent dimensions.")

        if hidden_states.size(-1) != self.hidden_state_dim:
            raise ValueError(
                f"hidden_states last dimension must be {self.hidden_state_dim}."
            )

    def forward(self, positions, agent_mask, displacements=None, hidden_states=None):
        self._validate_hidden_states(hidden_states, positions)

        hidden_states = hidden_states.to(device=positions.device)
        assignments = self.grid_builder(positions, agent_mask)

        batch_size, num_agents = positions.shape[:2]
        flat_grid = hidden_states.new_zeros(
            batch_size * num_agents,
            assignments.num_cells,
            self.hidden_state_dim,
        )
        counts = hidden_states.new_zeros(
            batch_size * num_agents,
            assignments.num_cells,
            1,
        )

        if assignments.num_assignments > 0:
            rows = assignments.flattened_target_index()
            cells = assignments.cell_index
            values = hidden_states[
                assignments.batch_index,
                assignments.neighbor_index,
            ]
            values = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
            ones = torch.ones(
                values.shape[:-1] + (1,),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

            flat_grid.index_put_((rows, cells), values, accumulate=True)
            counts.index_put_((rows, cells), ones, accumulate=True)

            if self.aggregation == "mean":
                flat_grid = flat_grid / counts.clamp_min(1.0)

        return {
            "grid": flat_grid.view(batch_size, num_agents, assignments.num_cells, self.hidden_state_dim),
            "agent_mask": agent_mask.to(device=positions.device, dtype=torch.bool),
        }
