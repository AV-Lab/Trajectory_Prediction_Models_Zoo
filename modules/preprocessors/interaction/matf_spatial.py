#!/usr/bin/env python3
"""World-aligned scene-grid preprocessing for MATF-GAN."""

import torch
import torch.nn as nn


class MATFSpatialPreprocessor(nn.Module):
    """Place scene agents in one shared, non-rotated spatial grid.

    The grid is centred on the axis-aligned bounds of valid last observed
    positions. Its world axes are never rotated. The returned origin and
    resolution form the common coordinate contract used by both agent
    scattering and MATF semantic-map rasterization.

    Args:
        grid_size: Number of cells along both spatial axes.
        cell_size: World-space width and height of one cell.

    Input:
        positions: Last observed positions shaped ``[N,D]``, with ``D >= 2``.
        agent_mask: Valid-agent mask shaped ``[N]``.

    Returns:
        Dictionary containing cell indices, masks, scene origin, resolution,
        and grid size.
    """

    def __init__(self, grid_size, cell_size):
        """Initialize the fixed-resolution square scene grid.

        Args:
            grid_size: Number of rows and columns.
            cell_size: World units represented by one grid cell.

        Returns:
            None.
        """
        super().__init__()
        self.grid_size = int(grid_size)
        self.cell_size = float(cell_size)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate grid dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive.")
        if self.cell_size <= 0.0:
            raise ValueError("cell_size must be positive.")

    def forward(self, positions, agent_mask):
        """Convert world positions into shared MATF raster cells.

        Args:
            positions: Position tensor shaped ``[N,D]`` with ``D >= 2``.
            agent_mask: Boolean-compatible mask shaped ``[N]``.

        Returns:
            Dictionary with ``cell_index [N,2]`` in ``(row,column)`` order,
            ``cell_mask [N]``, ``origin [2]``, scalar ``cell_size``, and scalar
            ``grid_size`` tensors.
        """
        if positions.dim() != 2 or positions.size(-1) < 2:
            raise ValueError("positions must have shape [N,D] with D >= 2.")
        if agent_mask.shape != positions.shape[:1]:
            raise ValueError("agent_mask must have shape [N].")

        xy = positions[:, :2]
        finite = torch.isfinite(xy).all(dim=-1)
        valid = agent_mask.to(device=xy.device, dtype=torch.bool) & finite
        safe_xy = torch.where(valid.unsqueeze(-1), xy, torch.zeros_like(xy))
        if valid.any():
            valid_xy = safe_xy[valid]
            center = (valid_xy.amin(dim=0) + valid_xy.amax(dim=0)) * 0.5
        else:
            center = xy.new_zeros(2)

        extent = self.grid_size * self.cell_size
        origin = center - extent * 0.5
        cell_xy = torch.floor((safe_xy - origin) / self.cell_size).long()
        column = cell_xy[:, 0]
        row_from_bottom = cell_xy[:, 1]
        inside = (
            (column >= 0)
            & (column < self.grid_size)
            & (row_from_bottom >= 0)
            & (row_from_bottom < self.grid_size)
        )
        cell_mask = valid & inside
        row = self.grid_size - 1 - row_from_bottom
        cell_index = torch.stack([row, column], dim=-1)
        cell_index = torch.where(
            cell_mask.unsqueeze(-1),
            cell_index,
            torch.full_like(cell_index, -1),
        )
        return {
            "cell_index": cell_index,
            "cell_mask": cell_mask,
            "origin": origin,
            "cell_size": xy.new_tensor(self.cell_size),
            "grid_size": torch.tensor(
                self.grid_size,
                dtype=torch.long,
                device=xy.device,
            ),
        }
