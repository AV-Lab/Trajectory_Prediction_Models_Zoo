#!/usr/bin/env python3
"""Author-aligned Multi-Agent Tensor Fusion spatial encoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import InteractionEncoder


class MATFFusionEncoder(InteractionEncoder):
    """Fuse scattered agent embeddings and optional scene-map features.

    Agent vectors sharing a cell are max pooled against a zero-initialized
    tensor, matching the released MATF architecture. Three spatial scales are
    computed with Conv-BatchNorm-ReLU blocks and combined additively at full
    resolution. The fused feature at each agent cell is then added to that
    agent's original trajectory embedding.

    Args:
        agent_dim: Width of each trajectory embedding and fused output.
        map_dim: Optional spatial map-feature width; zero disables map input.
        grid_size: Height and width of the shared spatial grid.

    Input:
        agent_embedding: Tensor ``[B,N,D]``.
        cell_index: Grid indices ``[B,N,2]`` in ``(row,column)`` order.
        cell_mask: Valid-cell mask ``[B,N]``.
        map_features: Optional tensor ``[B,map_dim,H,W]``.

    Returns:
        Residually fused agent vectors ``[B,N,D]``.
    """

    def __init__(self, agent_dim, map_dim, grid_size):
        """Initialize spatial multi-scale fusion layers.

        Args:
            agent_dim: Agent embedding width.
            map_dim: Spatial map channel count or zero.
            grid_size: Height and width of the shared spatial grid.

        Returns:
            None.
        """
        super().__init__()
        self.agent_dim = int(agent_dim)
        self.map_dim = int(map_dim)
        self.grid_size = int(grid_size)
        self.embedding_dim = self.agent_dim
        self._validate_parameters()
        input_channels = self.agent_dim + self.map_dim
        self.conv1 = self._block(input_channels, kernel_size=3, padding=1)
        self.conv2 = self._block(self.agent_dim, kernel_size=3, padding=1)
        self.conv3 = self._block(self.agent_dim, kernel_size=4, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(
                self.agent_dim,
                self.agent_dim,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.agent_dim),
            nn.ReLU(inplace=True),
        )

    def _validate_parameters(self):
        """Validate tensor-fusion dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.agent_dim <= 0:
            raise ValueError("agent_dim must be positive.")
        if self.map_dim < 0:
            raise ValueError("map_dim must be non-negative.")
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive.")

    def _block(self, input_channels, kernel_size, padding):
        """Build one author-aligned Conv-BatchNorm-ReLU block.

        Args:
            input_channels: Input channel count.
            kernel_size: Spatial convolution kernel.
            padding: Symmetric convolution padding.

        Returns:
            Sequential convolution, batch normalization, and ReLU.
        """
        return nn.Sequential(
            nn.Conv2d(
                input_channels,
                self.agent_dim,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(self.agent_dim),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _scatter_agents(agent_embedding, cell_index, cell_mask, height, width):
        """Max-pool agent vectors into their global scene cells.

        Args:
            agent_embedding: Tensor shaped ``[B,N,D]``.
            cell_index: Row-column indices shaped ``[B,N,2]``.
            cell_mask: Valid-cell mask shaped ``[B,N]``.
            height: Spatial grid height.
            width: Spatial grid width.

        Returns:
            Agent feature image shaped ``[B,D,H,W]``.
        """
        batch_size, num_agents, feature_dim = agent_embedding.shape
        flat_index = (
            cell_index[..., 0].clamp(min=0) * width
            + cell_index[..., 1].clamp(min=0)
        )
        safe_source = torch.where(
            cell_mask.unsqueeze(-1), agent_embedding, torch.zeros_like(agent_embedding)
        )
        flat = agent_embedding.new_zeros(
            batch_size, height * width, feature_dim
        )
        flat = flat.scatter_reduce(
            1,
            flat_index.unsqueeze(-1).expand(-1, -1, feature_dim),
            safe_source,
            reduce="amax",
            include_self=True,
        )
        return flat.transpose(1, 2).reshape(
            batch_size, feature_dim, height, width
        )

    @staticmethod
    def _gather_agents(spatial, cell_index, cell_mask):
        """Sample spatial features at every valid agent cell.

        Args:
            spatial: Feature map shaped ``[B,D,H,W]``.
            cell_index: Row-column indices shaped ``[B,N,2]``.
            cell_mask: Valid-cell mask shaped ``[B,N]``.

        Returns:
            Sampled agent features shaped ``[B,N,D]``.
        """
        width = spatial.size(-1)
        flat_index = (
            cell_index[..., 0].clamp(min=0) * width
            + cell_index[..., 1].clamp(min=0)
        )
        flat = spatial.flatten(start_dim=2).transpose(1, 2)
        gathered = flat.gather(
            1,
            flat_index.unsqueeze(-1).expand(-1, -1, spatial.size(1)),
        )
        return torch.where(
            cell_mask.unsqueeze(-1), gathered, torch.zeros_like(gathered)
        )

    def forward(
        self,
        agent_embedding,
        cell_index,
        cell_mask,
        map_features=None,
    ):
        """Run multi-scale fusion and return one vector per agent.

        Args:
            agent_embedding: History vectors ``[B,N,agent_dim]``.
            cell_index: MATF grid indices ``[B,N,2]``.
            cell_mask: Valid cell mask ``[B,N]``.
            map_features: Optional map tensor ``[B,map_dim,H,W]``.

        Returns:
            Contextual agent vectors ``[B,N,agent_dim]``.
        """
        if agent_embedding.dim() != 3 or agent_embedding.size(-1) != self.agent_dim:
            raise ValueError("agent_embedding must have shape [B,N,agent_dim].")
        if cell_index.shape != (*agent_embedding.shape[:2], 2):
            raise ValueError("cell_index must have shape [B,N,2].")
        if cell_mask.shape != agent_embedding.shape[:2]:
            raise ValueError("cell_mask must have shape [B,N].")
        if self.map_dim > 0:
            if map_features is None or map_features.dim() != 4:
                raise ValueError("Configured MATF map features are required.")
            if map_features.size(1) != self.map_dim:
                raise ValueError("map_features channel count does not match map_dim.")
            height, width = map_features.shape[-2:]
            if (height, width) != (self.grid_size, self.grid_size):
                raise ValueError("map_features must match configured grid_size.")
        else:
            if map_features is not None:
                raise ValueError("map_features supplied to map-free MATF fusion.")
            height = width = self.grid_size

        agent_tensor = self._scatter_agents(
            agent_embedding, cell_index, cell_mask, height, width
        )
        fused = (
            torch.cat([agent_tensor, map_features], dim=1)
            if map_features is not None
            else agent_tensor
        )
        conv1 = self.conv1(fused)
        conv2 = self.conv2(self.pool(conv1))
        conv3 = self.conv3(self.pool(conv2))
        up2 = self.deconv2(conv2)
        up3 = F.interpolate(
            conv3,
            size=conv1.shape[-2:],
            mode="nearest",
        )
        spatial_context = conv1 + up2 + up3
        sampled = self._gather_agents(spatial_context, cell_index, cell_mask)
        return torch.where(
            cell_mask.unsqueeze(-1),
            agent_embedding + sampled,
            torch.zeros_like(agent_embedding),
        )
