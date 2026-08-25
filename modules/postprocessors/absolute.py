#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class AbsolutePostprocessor:
    """Reconstruct absolute position distributions from displacement distributions.

    The coordinate dimension is inferred from ``last_position``. Any trailing
    prediction channels are returned unchanged. For dictionary inputs,
    optional per-step displacement ``covariances`` are cumulatively summed
    under the independent-increment assumption.
    """

    def process(self, pred, last_position):
        """
        Convert model outputs into absolute future trajectories.

        Args:
            pred (torch.Tensor or dict): A tensor ``[..., T, C]`` whose first
                ``D`` channels are displacements, or a dictionary containing
                ``pred_trajs`` and optional displacement ``covariances`` with
                shape ``[..., T, D, D]``. ``D`` is inferred from
                ``last_position``.
            last_position (torch.Tensor or Sequence): The last observed absolute
                position, ``[N, D]`` or ``[D]``, broadcast across time and modes.

        Returns:
            torch.Tensor or dict: The same structure as the input, with
                coordinates converted to absolute and optional displacement
                covariances converted to positional covariances. Other fields
                are unchanged.
        """
        if isinstance(pred, dict):
            processed = dict(pred)
            processed["pred_trajs"] = self.process(pred["pred_trajs"], last_position)
            if pred.get("covariances") is not None:
                processed["covariances"] = self._to_position_covariances(
                    pred["covariances"],
                    processed["pred_trajs"],
                    last_position,
                )
            return processed

        if not isinstance(pred, torch.Tensor):
            pred = torch.as_tensor(pred, dtype=torch.float32)

        anchor = torch.as_tensor(last_position)
        if anchor.dim() < 1 or anchor.size(-1) < 1:
            raise ValueError("last_position must have shape [D] or [N, D].")
        dimension = anchor.size(-1)
        if pred.size(-1) < dimension:
            raise ValueError(
                "Prediction has fewer channels than the coordinate dimension."
            )

        coords = pred[..., :dimension]
        absolute_coords = self._to_absolute(coords, last_position)

        if pred.shape[-1] > dimension:
            return torch.cat([absolute_coords, pred[..., dimension:]], dim=-1)
        return absolute_coords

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
                "covariances must align with pred_trajs and have shape "
                "[..., T, D, D]."
            )
        return torch.cumsum(covariances, dim=-3)
