#!/usr/bin/env python3
"""Global world-aligned semantic raster preprocessing for MATF-GAN."""

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..base import map_layers_from_data, require_map_data


class MATFRasterMapPreprocessor:
    """Rasterize unified map geometry in MATF's shared scene frame.

    Unlike Trajectron++ raster preprocessing, this component creates exactly
    one non-rotated semantic image per scene. The spatial frame is supplied by
    ``MATFSpatialPreprocessor`` so raster pixels and scattered agent embeddings
    have identical rows and columns.

    Args:
        layer_names: Ordered unified map layers represented as channels.
        line_width: Width in pixels used for open polylines.

    Returns:
        A semantic raster ``[C,H,W]`` and a scalar availability mask.
    """

    def __init__(self, layer_names, line_width):
        """Initialize configured semantic layers.

        Args:
            layer_names: Unified map-layer names.
            line_width: Positive line width in pixels.

        Returns:
            None.
        """
        self.layer_names = tuple(str(name) for name in layer_names)
        self.line_width = int(line_width)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate raster parameters.

        Args:
            None.

        Returns:
            None.
        """
        if not self.layer_names:
            raise ValueError("layer_names must not be empty.")
        if self.line_width <= 0:
            raise ValueError("line_width must be positive.")

    @property
    def num_channels(self):
        """Return the number of semantic raster channels."""
        return len(self.layer_names)

    @staticmethod
    def _to_pixels(points, origin, cell_size, grid_size):
        """Map world geometry into the shared MATF image frame.

        Args:
            points: Geometry shaped ``[P,D]`` with ``D >= 2``.
            origin: Bottom-left world coordinate shaped ``[2]``.
            cell_size: World units per raster pixel.
            grid_size: Raster height and width.

        Returns:
            Integer ``(column,row)`` pixel coordinates.
        """
        xy = np.asarray(points, dtype=np.float32)[:, :2]
        scaled = (xy - origin.reshape(1, 2)) / float(cell_size)
        columns = scaled[:, 0]
        rows = int(grid_size) - 1 - scaled[:, 1]
        return [
            (int(round(column)), int(round(row)))
            for column, row in zip(columns, rows)
        ]

    def process_sample(self, sample, spatial_frame):
        """Rasterize one scene in a precomputed MATF spatial frame.

        Args:
            sample: Raw scene dictionary containing unified ``map_data``.
            spatial_frame: Dictionary containing ``origin``, ``cell_size``,
                and ``grid_size`` from ``MATFSpatialPreprocessor``.

        Returns:
            Dictionary with ``raster [C,H,W]`` and scalar ``map_mask``.
        """
        origin = torch.as_tensor(spatial_frame["origin"]).detach().cpu().numpy()
        cell_size = float(torch.as_tensor(spatial_frame["cell_size"]).item())
        grid_size = int(torch.as_tensor(spatial_frame["grid_size"]).item())
        map_data = require_map_data(sample)
        layers = map_layers_from_data(map_data)
        available = bool(map_data.get("available", False)) and any(
            layers.get(name) for name in self.layer_names
        )
        channels = []
        filled_layers = {"driveable_areas", "crosswalks", "speed_bumps"}
        for layer_name in self.layer_names:
            image = Image.new("L", (grid_size, grid_size), color=0)
            draw = ImageDraw.Draw(image)
            for geometry in layers.get(layer_name, []):
                pixels = self._to_pixels(
                    geometry, origin, cell_size, grid_size
                )
                if len(pixels) < 2:
                    continue
                if layer_name in filled_layers and len(pixels) >= 3:
                    draw.polygon(pixels, fill=255)
                else:
                    draw.line(pixels, fill=255, width=self.line_width)
            channels.append(torch.from_numpy(
                np.asarray(image, dtype=np.float32).copy() / 255.0
            ))
        return {
            "raster": torch.stack(channels, dim=0),
            "map_mask": torch.tensor(available, dtype=torch.bool),
        }
