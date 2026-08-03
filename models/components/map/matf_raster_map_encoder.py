#!/usr/bin/env python3
"""Spatial semantic-map encoder for MATF-GAN."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MapEncoder


class MATFRasterMapEncoder(MapEncoder):
    """Encode one global semantic raster without removing spatial layout.

    Args:
        map_channels: Number of semantic input channels.
        hidden_channels: Consecutive convolution output widths.
        kernels: Odd convolution kernels, one per hidden width.
        dropout: Spatial dropout probability.

    Input:
        raster: Batched semantic maps shaped ``[B,C,H,W]``.
        map_mask: Scene-level map availability shaped ``[B]``.

    Returns:
        Spatial map features shaped ``[B,D,H,W]``.
    """

    def __init__(self, map_channels, hidden_channels, kernels, dropout):
        """Initialize same-resolution semantic convolutions.

        Args:
            map_channels: Input raster channel count.
            hidden_channels: Non-empty convolution channel sequence.
            kernels: Odd kernel sizes aligned with ``hidden_channels``.
            dropout: Dropout2d probability.

        Returns:
            None.
        """
        super().__init__()
        self.map_channels = int(map_channels)
        self.hidden_channels = tuple(int(value) for value in hidden_channels)
        self.kernels = tuple(int(value) for value in kernels)
        self.dropout = float(dropout)
        self.embedding_dim = self.hidden_channels[-1] if self.hidden_channels else 0
        self._validate_parameters()
        layers = []
        input_channels = self.map_channels
        for output_channels, kernel in zip(self.hidden_channels, self.kernels):
            layers.append(nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=kernel,
                padding=kernel // 2,
            ))
            input_channels = output_channels
        self.convolutions = nn.ModuleList(layers)

    def _validate_parameters(self):
        """Validate spatial encoder dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.map_channels <= 0:
            raise ValueError("map_channels must be positive.")
        if not self.hidden_channels or min(self.hidden_channels) <= 0:
            raise ValueError("hidden_channels must contain positive values.")
        if len(self.kernels) != len(self.hidden_channels):
            raise ValueError("kernels must align with hidden_channels.")
        if any(kernel <= 0 or kernel % 2 == 0 for kernel in self.kernels):
            raise ValueError("kernels must be positive odd values.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, raster, map_mask):
        """Produce masked same-resolution semantic features.

        Args:
            raster: Tensor shaped ``[B,C,H,W]``.
            map_mask: Boolean-compatible tensor shaped ``[B]``.

        Returns:
            Tensor shaped ``[B,embedding_dim,H,W]``.
        """
        if raster.dim() != 4 or raster.size(1) != self.map_channels:
            raise ValueError("raster must have shape [B,map_channels,H,W].")
        if map_mask.shape != raster.shape[:1]:
            raise ValueError("map_mask must have shape [B].")
        encoded = raster * 2.0 - 1.0
        for convolution in self.convolutions:
            encoded = F.relu(convolution(encoded))
            encoded = F.dropout2d(
                encoded,
                p=self.dropout,
                training=self.training,
            )
        return encoded * map_mask.to(
            device=encoded.device,
            dtype=encoded.dtype,
        ).view(-1, 1, 1, 1)
