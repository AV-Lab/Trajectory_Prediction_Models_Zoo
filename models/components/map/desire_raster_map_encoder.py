#!/usr/bin/env python3
"""Static scene raster encoder for DESIRE."""

import torch
import torch.nn as nn

from .base import MapEncoder


class DESIRERasterMapEncoder(MapEncoder):
    """Encode a global semantic raster while preserving spatial resolution."""

    def __init__(self, map_channels, hidden_channels, kernels, dropout):
        """Initialize configurable Conv-BatchNorm-ReLU scene encoding.

        Args:
            map_channels: Input semantic channel count.
            hidden_channels: Output widths of consecutive convolutions.
            kernels: Odd convolution kernels aligned with hidden channels.
            dropout: Spatial dropout probability after each block.

        Returns:
            None.
        """
        super().__init__()
        self.map_channels = int(map_channels)
        self.hidden_channels = tuple(int(value) for value in hidden_channels)
        self.kernels = tuple(int(value) for value in kernels)
        self.dropout = float(dropout)
        self.embedding_dim = (
            self.hidden_channels[-1] if self.hidden_channels else 0
        )
        self._validate_parameters()
        blocks = []
        input_channels = self.map_channels
        for output_channels, kernel in zip(
            self.hidden_channels, self.kernels
        ):
            layers = [
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=kernel,
                    padding=kernel // 2,
                    bias=False,
                ),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            ]
            if self.dropout > 0.0:
                layers.append(nn.Dropout2d(self.dropout))
            blocks.append(nn.Sequential(*layers))
            input_channels = output_channels
        self.blocks = nn.ModuleList(blocks)

    def _validate_parameters(self):
        """Validate raster encoder dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.map_channels <= 0:
            raise ValueError("DESIRE map_channels must be positive.")
        if not self.hidden_channels or min(self.hidden_channels) <= 0:
            raise ValueError("DESIRE hidden_channels must be positive.")
        if len(self.kernels) != len(self.hidden_channels):
            raise ValueError("DESIRE kernels must align with hidden_channels.")
        if any(kernel <= 0 or kernel % 2 == 0 for kernel in self.kernels):
            raise ValueError("DESIRE kernels must be positive and odd.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("DESIRE map dropout must be in [0,1).")

    def forward(self, raster, map_mask):
        """Encode a batch of available static rasters once per scene.

        Args:
            raster: Semantic rasters shaped ``[B,C,H,W]``.
            map_mask: Scene map-availability mask shaped ``[B]``.

        Returns:
            Encoded feature map shaped ``[B,embedding_dim,H,W]``.
        """
        if raster.dim() != 4 or raster.size(1) != self.map_channels:
            raise ValueError("DESIRE raster must have shape [B,map_channels,H,W].")
        if map_mask.shape != raster.shape[:1]:
            raise ValueError("DESIRE map_mask must have shape [B].")
        encoded = raster
        for block in self.blocks:
            encoded = block(encoded)
        return encoded * map_mask.to(
            device=encoded.device, dtype=encoded.dtype
        ).view(-1, 1, 1, 1)
