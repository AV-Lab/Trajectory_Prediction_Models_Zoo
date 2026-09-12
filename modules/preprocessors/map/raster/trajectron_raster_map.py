#!/usr/bin/env python3
"""Target-centred semantic raster-map preprocessing."""

import math

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..base import (
    BaseMapFeaturePreprocessor,
    map_layers_from_data,
    require_map_data,
)


class TrajectronRasterMapPreprocessor(BaseMapFeaturePreprocessor):
    """Rasterize unified vector-map geometry around every selected agent."""

    def __init__(
        self,
        layer_names,
        patch_size,
        meters_per_pixel,
        line_width,
    ):
        """Initialize semantic rasterization.

        Args:
            layer_names: Ordered unified map layers used as raster channels.
            patch_size: Pixel extents ``[left, back, right, front]``.
            meters_per_pixel: World-space resolution of one raster pixel.
            line_width: Width in pixels used for open polylines.

        Returns:
            None.
        """
        self.layer_names = tuple(str(name) for name in layer_names)
        self.patch_size = tuple(int(value) for value in patch_size)
        self.meters_per_pixel = float(meters_per_pixel)
        self.line_width = int(line_width)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate raster-map parameters.

        Args:
            None.

        Returns:
            None.
        """
        if not self.layer_names:
            raise ValueError("layer_names must not be empty.")
        if len(self.patch_size) != 4 or min(self.patch_size) <= 0:
            raise ValueError(
                "patch_size must contain four positive pixel extents."
            )
        if self.meters_per_pixel <= 0.0:
            raise ValueError("meters_per_pixel must be positive.")
        if self.line_width <= 0:
            raise ValueError("line_width must be positive.")

    @property
    def num_channels(self):
        """Return the number of semantic raster channels."""
        return len(self.layer_names)

    @property
    def height(self):
        """Return raster height in pixels."""
        return self.patch_size[1] + self.patch_size[3]

    @property
    def width(self):
        """Return raster width in pixels."""
        return self.patch_size[0] + self.patch_size[2]

    def _to_pixels(self, points, center, heading):
        """Transform world geometry into target-centred raster pixels.

        Args:
            points: World points shaped ``[P,2]``.
            center: Target world position shaped ``[2]``.
            heading: Target heading in radians.

        Returns:
            List of integer ``(column,row)`` pixel coordinates.
        """
        delta = np.asarray(points, dtype=np.float32)[:, :2] - center
        cosine = math.cos(float(heading))
        sine = math.sin(float(heading))
        forward = delta[:, 0] * cosine + delta[:, 1] * sine
        lateral = -delta[:, 0] * sine + delta[:, 1] * cosine
        columns = self.patch_size[0] + lateral / self.meters_per_pixel
        rows = self.patch_size[3] - forward / self.meters_per_pixel
        return [
            (int(round(column)), int(round(row)))
            for column, row in zip(columns, rows)
        ]

    def _rasterize_agent(self, layers, center, heading):
        """Rasterize all configured layers for one target.

        Args:
            layers: Unified map geometry grouped by layer name.
            center: Target position shaped ``[2]``.
            heading: Target heading in radians.

        Returns:
            Float raster shaped ``[C,H,W]``.
        """
        channels = []
        filled_layers = {"driveable_areas", "crosswalks", "speed_bumps"}
        for layer_name in self.layer_names:
            image = Image.new("L", (self.width, self.height), color=0)
            draw = ImageDraw.Draw(image)
            for geometry in layers.get(layer_name, []):
                pixels = self._to_pixels(geometry, center, heading)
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
            channels.append(
                torch.from_numpy(
                    np.asarray(image, dtype=np.float32).copy() / 255.0
                )
            )
        return torch.stack(channels, dim=0)

    def process_sample(self, sample, objects=None):
        """Build heading-aligned semantic rasters for one scene.

        Args:
            sample: Raw scene dictionary containing unified ``map_data``.
            objects: Optional selected object list; defaults to sample objects.

        Returns:
            Dictionary with rasters ``[N,C,H,W]`` and valid-map mask ``[N]``.
        """
        objects = objects if objects is not None else sample.get("objects", [])
        agents = self._extract_agents(sample, objects=objects)
        if len(agents) != len(objects):
            raise ValueError(
                "TrajectronRasterMapPreprocessor requires a valid center for every "
                "selected object."
            )
        map_data = require_map_data(sample)
        layers = map_layers_from_data(map_data)
        available = bool(map_data.get("available", False)) and any(
            layers.get(name) for name in self.layer_names
        )
        rasters = [
            self._rasterize_agent(
                layers,
                np.asarray(agent["center"], dtype=np.float32),
                agent["heading"],
            )
            for agent in agents
        ]
        if rasters:
            raster = torch.stack(rasters, dim=0)
        else:
            raster = torch.empty(
                0,
                self.num_channels,
                self.height,
                self.width,
                dtype=torch.float32,
            )
        return {
            "raster": raster,
            "map_mask": torch.full(
                (len(agents),),
                available,
                dtype=torch.bool,
            ),
        }
