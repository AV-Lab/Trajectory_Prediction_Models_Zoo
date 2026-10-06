#!/usr/bin/env python3
"""CNN encoder for target-centred semantic raster patches."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import MapEncoder


class TrajectronRasterMapEncoder(MapEncoder):
    """Encode one semantic raster patch into one vector per agent."""

    def __init__(
        self,
        map_channels,
        hidden_channels,
        output_size,
        kernels,
        strides,
        patch_size,
        dropout,
    ):
        """Initialize the official Trajectron++ map-CNN structure.

        Args:
            map_channels: Number of semantic input channels.
            hidden_channels: Output channels for consecutive convolutions.
            output_size: Encoded map-vector dimension.
            kernels: Convolution kernel sizes.
            strides: Convolution strides.
            patch_size: Pixel extents ``[left,back,right,front]``.
            dropout: Dropout probability on the final map vector.

        Returns:
            None.
        """
        super().__init__()
        self.map_channels = int(map_channels)
        self.hidden_channels = tuple(int(value) for value in hidden_channels)
        self.embedding_dim = int(output_size)
        self.kernels = tuple(int(value) for value in kernels)
        self.strides = tuple(int(value) for value in strides)
        self.patch_size = tuple(int(value) for value in patch_size)
        self.dropout = float(dropout)
        self._validate_parameters()

        layers = []
        input_channels = self.map_channels
        for output_channels, kernel, stride in zip(
            self.hidden_channels,
            self.kernels,
            self.strides,
        ):
            layers.append(
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=kernel,
                    stride=stride,
                )
            )
            input_channels = output_channels
        self.convolutions = nn.ModuleList(layers)
        height = self.patch_size[1] + self.patch_size[3]
        width = self.patch_size[0] + self.patch_size[2]
        with torch.no_grad():
            dummy = torch.zeros(1, self.map_channels, height, width)
            for convolution in self.convolutions:
                dummy = convolution(dummy)
        self.projection = nn.Linear(
            math.prod(dummy.shape[1:]),
            self.embedding_dim,
        )

    def _validate_parameters(self):
        """Validate map-encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.map_channels <= 0 or self.embedding_dim <= 0:
            raise ValueError("map_channels and output_size must be positive.")
        count = len(self.hidden_channels)
        if count == 0 or len(self.kernels) != count or len(self.strides) != count:
            raise ValueError(
                "hidden_channels, kernels, and strides must align."
            )
        if len(self.patch_size) != 4:
            raise ValueError("patch_size must contain four values.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")

    def forward(self, raster, map_mask):
        """Encode batched per-agent rasters.

        Args:
            raster: Semantic rasters shaped ``[B,N,C,H,W]``.
            map_mask: Valid-raster mask shaped ``[B,N]``.

        Returns:
            Map embeddings shaped ``[B,N,embedding_dim]``.
        """
        if raster.dim() != 5 or raster.size(2) != self.map_channels:
            raise ValueError("raster must have shape [B,N,C,H,W].")
        batch_size, num_agents = raster.shape[:2]
        encoded = raster.reshape(
            batch_size * num_agents,
            *raster.shape[2:],
        )
        encoded = encoded * 2.0 - 1.0
        for convolution in self.convolutions:
            encoded = F.leaky_relu(convolution(encoded), negative_slope=0.2)
        encoded = self.projection(encoded.flatten(start_dim=1))
        encoded = F.dropout(
            encoded,
            p=self.dropout,
            training=self.training,
        )
        encoded = encoded.view(batch_size, num_agents, self.embedding_dim)
        return encoded * map_mask.to(
            device=encoded.device,
            dtype=encoded.dtype,
        ).unsqueeze(-1)
