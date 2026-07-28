#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch.nn as nn

from .grid_builder import TargetCenteredGridBuilder


class OccupancyGridPreprocessor(nn.Module):
    """Build binary target-centered occupancy grids for one scene."""

    def __init__(self, grid_size, cell_size):
        super().__init__()
        self.grid_builder = TargetCenteredGridBuilder(
            grid_size=grid_size,
            cell_size=cell_size,
        )

    @property
    def num_cells(self):
        return self.grid_builder.num_cells

    def forward(
        self,
        positions,
        agent_mask,
        displacements=None,
        hidden_states=None,
    ):
        assignments = self.grid_builder(positions, agent_mask)
        grid = positions.new_zeros(
            positions.size(0),
            assignments.num_cells,
        )

        if assignments.num_assignments > 0:
            grid[
                assignments.target_index,
                assignments.cell_index,
            ] = 1.0

        return {
            "grid": grid,
            "agent_mask": assignments.agent_mask,
        }
