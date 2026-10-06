#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared interface and input handling for trajectory encoders."""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class TrajectoryEncoder(nn.Module, ABC):
    """Base interface for fixed-batch, per-agent trajectory encoders.

    A trajectory encoder consumes already-preprocessed agent histories. It does
    not translate, rotate, normalize, or otherwise change coordinate frames.
    Every implementation follows the same tensor contract and produces one
    fixed-size embedding for each agent slot.

    Args:
        input_dim: Number of features in each trajectory timestep.
        embedding_dim: Number of features in each returned agent embedding.

    Input:
        trajectory: Tensor with shape ``[B, N, T, F]``, where ``F`` equals
            ``input_dim``.
        trajectory_mask: Tensor with shape ``[B, N, T]``. Truthy entries mark
            observed timesteps. A timestep containing a non-finite trajectory
            feature is treated as invalid regardless of this mask.

    Returns:
        Tensor with shape ``[B, N, D]``, where ``D`` equals
        ``embedding_dim``. Agent slots without any valid history return an
        exact zero embedding.
    """

    def __init__(self, input_dim, embedding_dim):
        """Initialize the shared trajectory-encoder dimensions.

        Args:
            input_dim: Number of features in each input timestep.
            embedding_dim: Number of features in each output embedding.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        TrajectoryEncoder._validate_parameters(self)

    def _validate_parameters(self):
        """Validate the shared encoder dimensions.

        Args:
            None.

        Returns:
            None.

        Raises:
            ValueError: If an input or output dimension is not positive.
        """
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

    def _prepare_inputs(self, trajectory, trajectory_mask):
        """Validate and sanitize a batch of trajectory histories.

        Args:
            trajectory: Tensor with shape ``[B, N, T, F]``.
            trajectory_mask: Tensor with shape ``[B, N, T]`` whose truthy
                entries identify observed timesteps.

        Returns:
            A pair ``(safe_trajectory, valid_mask)``. ``safe_trajectory`` has
            the same shape, dtype, and device as ``trajectory`` with invalid
            values replaced by zero. ``valid_mask`` is a Boolean tensor with
            shape ``[B, N, T]`` combining the supplied mask with a finite-value
            check.

        Raises:
            TypeError: If either input is not a tensor.
            ValueError: If either input has an incompatible shape.
        """
        if not torch.is_tensor(trajectory):
            raise TypeError("trajectory must be a tensor.")
        if not torch.is_tensor(trajectory_mask):
            raise TypeError("trajectory_mask must be a tensor.")
        if trajectory.dim() != 4:
            raise ValueError("trajectory must have shape [B, N, T, F].")
        if trajectory.size(-1) != self.input_dim:
            raise ValueError(
                "trajectory feature dimension must equal input_dim "
                f"({self.input_dim})."
            )
        if trajectory_mask.dim() != 3:
            raise ValueError("trajectory_mask must have shape [B, N, T].")
        if trajectory_mask.shape != trajectory.shape[:-1]:
            raise ValueError(
                "trajectory_mask shape must match trajectory.shape[:-1]."
            )

        supplied_mask = trajectory_mask.to(
            device=trajectory.device,
            dtype=torch.bool,
        )
        valid_mask = supplied_mask & torch.isfinite(trajectory).all(dim=-1)
        safe_trajectory = torch.where(
            valid_mask.unsqueeze(-1),
            trajectory,
            torch.zeros_like(trajectory),
        )
        return safe_trajectory, valid_mask

    @abstractmethod
    def forward(self, trajectory, trajectory_mask):
        """Encode trajectory histories into one vector per agent.

        Args:
            trajectory: Tensor with shape ``[B, N, T, F]``.
            trajectory_mask: Tensor with shape ``[B, N, T]``.

        Returns:
            Tensor with shape ``[B, N, D]``.
        """
        raise NotImplementedError
