#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid_builder import TargetCenteredGridBuilder


class DirectionalGridPreprocessor(nn.Module):
    """Build target-centered grids with per-cell displacement features."""

    def __init__(
        self,
        grid_size,
        cell_size,
        value_mode,
        normalize,
        eps,
    ):
        super().__init__()
        self.grid_builder = TargetCenteredGridBuilder(
            grid_size=grid_size,
            cell_size=cell_size,
        )
        self.value_mode = value_mode
        self.normalize = bool(normalize)
        self.eps = float(eps)
        self.cell_feature_dim = 2
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured directional-grid parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")

    @property
    def num_cells(self):
        return self.grid_builder.num_cells

    @staticmethod
    def _validate_displacements(displacements, positions):
        if displacements is None:
            raise ValueError(
                "DirectionalGridPreprocessor requires displacements "
                "with shape [N, D] where D >= 2."
            )
        if (
            displacements.dim() != 2
            or displacements.size(-1) < 2
            or displacements.size(0) != positions.size(0)
        ):
            raise ValueError(
                "displacements must have shape [N, D] with D >= 2 "
                "and match the number of positions."
            )

    def _assignment_values(self, assignments, displacements):
        neighbor_displacements = displacements[
            assignments.neighbor_index,
        ]

        if self.value_mode == "neighbor":
            values = neighbor_displacements
        else:
            target_displacements = displacements[
                assignments.target_index,
            ]
            values = neighbor_displacements - target_displacements

        values = torch.where(
            torch.isfinite(values),
            values,
            torch.zeros_like(values),
        )
        if self.normalize:
            values = F.normalize(
                values,
                p=2,
                dim=-1,
                eps=self.eps,
            )
        return values

    def forward(
        self,
        positions,
        agent_mask,
        displacements=None,
        hidden_states=None,
    ):
        self._validate_displacements(displacements, positions)
        displacements = displacements.to(
            device=positions.device,
            dtype=positions.dtype,
        )[:, :2]
        assignments = self.grid_builder(positions, agent_mask)

        grid = positions.new_zeros(
            positions.size(0),
            assignments.num_cells,
            self.cell_feature_dim,
        )
        counts = positions.new_zeros(
            positions.size(0),
            assignments.num_cells,
            1,
        )

        if assignments.num_assignments > 0:
            rows = assignments.target_index
            cells = assignments.cell_index
            values = self._assignment_values(assignments, displacements)
            ones = torch.ones(
                values.shape[:-1] + (1,),
                dtype=positions.dtype,
                device=positions.device,
            )

            grid.index_put_((rows, cells), values, accumulate=True)
            counts.index_put_((rows, cells), ones, accumulate=True)
            grid = grid / counts.clamp_min(1.0)

        return {
            "grid": grid,
            "agent_mask": assignments.agent_mask,
        }
