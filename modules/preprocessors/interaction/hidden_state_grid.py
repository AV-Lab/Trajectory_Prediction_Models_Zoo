#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from .grid_builder import TargetCenteredGridBuilder


class HiddenStateGridPreprocessor(nn.Module):
    """Build SocialLSTM grids by summing neighboring recurrent states.

    Grid membership is computed from world-frame positions. Each valid target
    receives one flattened spatial neighborhood whose cells contain the sum of
    the previous hidden states of context-enabled neighbors in that cell. The
    target itself is excluded by ``TargetCenteredGridBuilder``.
    """

    def __init__(
        self,
        grid_size,
        cell_size,
        hidden_state_dim,
    ):
        """Initialize the hidden-state grid.

        Args:
            grid_size: Number of cells along each grid axis.
            cell_size: Width and height of one grid cell in position units.
            hidden_state_dim: Number of recurrent hidden features per agent.

        Returns:
            None.
        """
        super().__init__()
        self.grid_builder = TargetCenteredGridBuilder(
            grid_size=grid_size,
            cell_size=cell_size,
        )
        self.hidden_state_dim = int(hidden_state_dim)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured hidden-state-grid parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.hidden_state_dim <= 0:
            raise ValueError("hidden_state_dim must be positive.")

    @property
    def num_cells(self):
        """Return the total number of spatial grid cells.

        Returns:
            The squared grid size.
        """
        return self.grid_builder.num_cells

    def _validate_hidden_states(self, hidden_states, positions):
        """Validate recurrent-state dimensions against agent positions.

        Args:
            hidden_states: Tensor shaped ``[N, hidden_state_dim]``.
            positions: Tensor shaped ``[N, D]`` with ``D >= 2``.

        Returns:
            None.
        """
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
        hidden_states,
        context_mask=None,
    ):
        """Construct one hidden-state social grid per target agent.

        Args:
            positions: World-frame agent positions shaped ``[N, D]``.
            agent_mask: Boolean mask ``[N]`` selecting valid target agents.
            hidden_states: Previous recurrent states shaped ``[N, H]``.
            context_mask: Optional boolean mask ``[N]`` selecting agents whose
                hidden states may influence other agents. Defaults to
                ``agent_mask``.

        Returns:
            Dictionary containing ``grid`` shaped
            ``[N, grid_size * grid_size, H]`` and the validated target
            ``agent_mask`` shaped ``[N]``.
        """
        self._validate_hidden_states(hidden_states, positions)
        hidden_states = hidden_states.to(device=positions.device)
        assignments = self.grid_builder(positions, agent_mask)
        if context_mask is None:
            context_mask = assignments.agent_mask
        else:
            if context_mask.dim() != 1:
                raise ValueError("context_mask must have shape [N].")
            if context_mask.shape != positions.shape[:1]:
                raise ValueError(
                    "context_mask shape must match positions[:1]."
                )
            context_mask = context_mask.to(
                device=positions.device,
                dtype=torch.bool,
            )

        grid = hidden_states.new_zeros(
            positions.size(0),
            assignments.num_cells,
            self.hidden_state_dim,
        )

        if assignments.num_assignments > 0:
            include = context_mask[assignments.neighbor_index]
            rows = assignments.target_index[include]
            cells = assignments.cell_index[include]
            values = hidden_states[
                assignments.neighbor_index[include],
            ]
            values = torch.where(
                torch.isfinite(values),
                values,
                torch.zeros_like(values),
            )
            if values.numel() > 0:
                grid.index_put_((rows, cells), values, accumulate=True)

        return {
            "grid": grid,
            "agent_mask": assignments.agent_mask,
        }
