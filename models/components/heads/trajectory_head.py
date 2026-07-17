#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

import torch.nn as nn


class BaseTrajectoryHead(nn.Module, ABC):
    """Map model decoder features to one trajectory output representation."""

    output_dim = None

    def __init__(self, input_dim, output_dim=None):
        super().__init__()
        self.input_dim = int(input_dim)
        expected_output_dim = int(type(self).output_dim)
        if output_dim is not None and int(output_dim) != expected_output_dim:
            raise ValueError(
                f"{type(self).__name__} expects output_dim={expected_output_dim}, "
                f"got {output_dim}."
            )
        self.output_dim = expected_output_dim
        self.projection = nn.Linear(self.input_dim, self.output_dim)

    def forward(self, features):
        return self.projection(features)

    @abstractmethod
    def position(self, output):
        """Return the position/displacement channels represented by output."""
        raise NotImplementedError


class _MeanPositionHead(BaseTrajectoryHead):
    """Head whose first two output channels represent the predicted mean."""

    def position(self, output):
        return output[..., :2]


class PointHead(_MeanPositionHead):
    """Predict one deterministic 2D point from each decoder feature."""

    output_dim = 2


class GaussianHead(_MeanPositionHead):
    """Predict 2D mean and diagonal log-variance parameters."""

    output_dim = 4


class BivariateGaussianHead(_MeanPositionHead):
    """Predict 2D mean, log-scales, and raw correlation."""

    output_dim = 5
