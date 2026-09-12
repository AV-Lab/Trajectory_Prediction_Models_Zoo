#!/usr/bin/env python3
"""World-aligned raster-map preprocessing for DESIRE."""

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..base import map_layers_from_data, require_map_data


class DESIRERasterMapPreprocessor:
    """Rasterize unified static map geometry around a scene center.

    The returned frame is retained so DESIRE can sample the encoded raster at
    predicted world coordinates throughout ranking and iterative refinement.
    """

    def __init__(
        self,
        layer_names,
        raster_size,
        meters_per_pixel,
        line_width,
    ):
        """Initialize semantic raster layers and world resolution.

        Args:
            layer_names: Ordered unified static-map layers.
            raster_size: Square raster width and height in pixels.
            meters_per_pixel: World-space resolution of one pixel.
            line_width: Open-polyline drawing width in pixels.

        Returns:
            None.
        """
        self.layer_names = tuple(str(name) for name in layer_names)
        self.raster_size = int(raster_size)
        self.meters_per_pixel = float(meters_per_pixel)
        self.line_width = int(line_width)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate raster dimensions and semantic layers.

        Args:
            None.

        Returns:
            None.
        """
        if not self.layer_names:
            raise ValueError("DESIRE layer_names must not be empty.")
        if self.raster_size <= 1:
            raise ValueError("DESIRE raster_size must exceed one pixel.")
        if self.meters_per_pixel <= 0.0:
            raise ValueError("DESIRE meters_per_pixel must be positive.")
        if self.line_width <= 0:
            raise ValueError("DESIRE line_width must be positive.")

    @property
    def num_channels(self):
        """Return the number of semantic raster channels."""
        return len(self.layer_names)

    def _to_pixels(self, points, origin):
        """Convert world geometry into raster pixel coordinates.

        Args:
            points: Geometry shaped ``[P,D]`` with at least two coordinates.
            origin: Bottom-left world coordinate shaped ``[2]``.

        Returns:
            List of integer ``(column,row)`` pixel coordinates.
        """
        xy = np.asarray(points, dtype=np.float32)[:, :2]
        scaled = (xy - origin.reshape(1, 2)) / self.meters_per_pixel
        return [
            (
                int(round(column)),
                int(round(self.raster_size - 1 - row_from_bottom)),
            )
            for column, row_from_bottom in scaled
        ]

    def process_sample(self, sample, center):
        """Rasterize one scene and preserve its world-to-pixel frame.

        Args:
            sample: Raw scene dictionary containing unified ``map_data``.
            center: World-space crop center shaped ``[2]``.

        Returns:
            Dictionary containing ``raster [C,H,W]``, ``map_mask``, ``origin``,
            and scalar ``resolution`` tensors.
        """
        center = torch.as_tensor(center, dtype=torch.float32)[:2]
        extent = self.raster_size * self.meters_per_pixel
        origin_tensor = center - extent / 2.0
        origin = origin_tensor.detach().cpu().numpy()
        map_data = require_map_data(sample)
        layers = map_layers_from_data(map_data)
        available = bool(map_data.get("available", False)) and any(
            layers.get(name) for name in self.layer_names
        )
        filled_layers = {"driveable_areas", "crosswalks", "speed_bumps"}
        channels = []
        for layer_name in self.layer_names:
            image = Image.new(
                "L", (self.raster_size, self.raster_size), color=0
            )
            draw = ImageDraw.Draw(image)
            for geometry in layers.get(layer_name, []):
                pixels = self._to_pixels(geometry, origin)
                if len(pixels) < 2:
                    continue
                if layer_name in filled_layers and len(pixels) >= 3:
                    draw.polygon(pixels, fill=255)
                else:
                    draw.line(
                        pixels,
                        fill=255,
                        width=self.line_width,
                    )
            channels.append(torch.from_numpy(
                np.asarray(image, dtype=np.float32).copy() / 255.0
            ))
        return {
            "raster": torch.stack(channels, dim=0),
            "map_mask": torch.tensor(available, dtype=torch.bool),
            "origin": origin_tensor,
            "resolution": torch.tensor(
                self.meters_per_pixel, dtype=torch.float32
            ),
        }
