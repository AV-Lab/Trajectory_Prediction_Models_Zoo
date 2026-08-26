#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class PositionPostprocessor:
    """Reconstruct absolute position distributions from displacement distributions.

    Displacement trajectories are cumulatively summed from ``last_position``.
    Optional per-step displacement covariances are cumulatively summed under
    the independent-increment assumption. Mode probabilities are unchanged.
    """

    def process(self, pred, last_position):
        """
        Convert model outputs into absolute future trajectories.

        Args:
            pred (dict): Unified prediction containing ``trajectories`` shaped
                ``[N,K,T,D]``, ``probabilities`` shaped ``[N,K]``, and optional
                ``covariances`` shaped ``[N,K,T,D,D]``.
            last_position (torch.Tensor or Sequence): The last observed absolute
                position, ``[N, D]`` or ``[D]``, broadcast across time and modes.

        Returns:
            dict: Unified prediction with absolute trajectories and positional
                covariances. Probabilities are unchanged.
        """
        if not isinstance(pred, dict):
            raise TypeError("PositionPostprocessor expects a prediction dictionary.")
        trajectories = pred["trajectories"]
        probabilities = pred["probabilities"]
        covariances = pred["covariances"]
        anchor = torch.as_tensor(last_position)
        if anchor.dim() < 1 or anchor.size(-1) < 1:
            raise ValueError("last_position must have shape [D] or [N, D].")
        dimension = anchor.size(-1)
        if trajectories.size(-1) != dimension:
            raise ValueError(
                "Trajectory and anchor coordinate dimensions must match."
            )
        absolute = self._to_absolute(trajectories, last_position)
        position_covariances = None
        if covariances is not None:
            position_covariances = self._to_position_covariances(
                covariances,
                absolute,
                last_position,
            )
        return {
            "trajectories": absolute,
            "probabilities": probabilities,
            "covariances": position_covariances,
        }

    @staticmethod
    def _to_absolute(coords, last_position):
        """
        Reconstruct absolute positions from displacements by cumulative sum from
        the last observed position.

        Args:
            coords (torch.Tensor): Mean displacements ``[..., T, D]``.
            last_position (torch.Tensor or Sequence): Last observed absolute
                position, ``[N, D]`` or ``[D]``, broadcast across time and modes.

        Returns:
            torch.Tensor: Absolute positions ``[..., T, D]``.
        """
        if not isinstance(last_position, torch.Tensor):
            last_position = torch.tensor(
                last_position, dtype=coords.dtype, device=coords.device
            )
        else:
            last_position = last_position.to(device=coords.device, dtype=coords.dtype)

        if last_position.dim() == 1:
            last_position = last_position.unsqueeze(0)

        # Broadcast last_position over the trailing (mode/time) dimensions of coords.
        base_position = last_position
        while base_position.dim() < coords.dim():
            base_position = base_position.unsqueeze(-2)

        return base_position + torch.cumsum(coords, dim=-2)

    @staticmethod
    def _to_position_covariances(covariances, trajectories, last_position):
        """Accumulate independent displacement covariances over time.

        Args:
            covariances (torch.Tensor or Sequence): Displacement covariances
                shaped ``[..., T, D, D]``.
            trajectories (torch.Tensor): Aligned absolute trajectories shaped
                ``[..., T, D]``.
            last_position (torch.Tensor or Sequence): Absolute anchor used to
                determine the coordinate dimension.

        Returns:
            torch.Tensor: Positional covariances shaped ``[..., T, D, D]``.
        """
        covariances = torch.as_tensor(
            covariances,
            dtype=trajectories.dtype,
            device=trajectories.device,
        )
        dimension = torch.as_tensor(last_position).size(-1)
        expected_shape = trajectories.shape[:-1] + (dimension, dimension)
        if covariances.shape != expected_shape:
            raise ValueError(
                "covariances must align with trajectories and have shape "
                "[..., T, D, D]."
            )
        return torch.cumsum(covariances, dim=-3)
