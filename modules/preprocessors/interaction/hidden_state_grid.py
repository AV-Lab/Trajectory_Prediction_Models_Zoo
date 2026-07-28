#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .grid_builder import TargetCenteredGridBuilder


class HiddenStateGridPreprocessor(nn.Module):
    """Build target-centered grids with pooled neighbor hidden states."""

    def __init__(
        self,
        grid_size,
        cell_size,
        hidden_state_dim,
        aggregation,
    ):
        super().__init__()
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
                "HiddenStateGridPreprocessor requires hidden_states with "
                "shape [N, hidden_state_dim]."
            )
        if hidden_states.dim() != 2:
            raise ValueError(
                "hidden_states must have shape [N, hidden_state_dim]."
            )
        if hidden_states.shape[:1] != positions.shape[:1]:
            raise ValueError(
                "hidden_states must match the positions agent dimension."
            )
        if hidden_states.size(-1) != self.hidden_state_dim:
            raise ValueError(
                f"hidden_states last dimension must be {self.hidden_state_dim}."
            )

    def forward(
        self,
        positions,
        agent_mask,
        displacements=None,
        hidden_states=None,
    ):
        self._validate_hidden_states(hidden_states, positions)
        hidden_states = hidden_states.to(device=positions.device)
        assignments = self.grid_builder(positions, agent_mask)

        grid = hidden_states.new_zeros(
            positions.size(0),
            assignments.num_cells,
            self.hidden_state_dim,
        )
        counts = hidden_states.new_zeros(
            positions.size(0),
            assignments.num_cells,
            1,
        )

        if assignments.num_assignments > 0:
            rows = assignments.target_index
            cells = assignments.cell_index
            values = hidden_states[
                assignments.neighbor_index,
            ]
            values = torch.where(
                torch.isfinite(values),
                values,
                torch.zeros_like(values),
            )
            ones = torch.ones(
                values.shape[:-1] + (1,),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

            grid.index_put_((rows, cells), values, accumulate=True)
            counts.index_put_((rows, cells), ones, accumulate=True)

            if self.aggregation == "mean":
                grid = grid / counts.clamp_min(1.0)

        return {
            "grid": grid,
            "agent_mask": assignments.agent_mask,
        }
