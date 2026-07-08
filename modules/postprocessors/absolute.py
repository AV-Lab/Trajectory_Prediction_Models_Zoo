#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class AbsolutePostprocessor:
    """
    Convert model outputs from displacement space into absolute future
    trajectories.

    Single responsibility: this postprocessor performs only the coordinate
    transform. It reconstructs absolute positions for the mean-position channels
    by cumulative sum from the last observed position, and leaves every other
    value untouched. It does not read, produce, or interpret confidences, mode
    probabilities, or uncertainty parameters; those are the model's
    responsibility. It is the symmetric counterpart of the displacement
    preprocessor: the preprocessor turns absolute positions into displacements,
    this turns displacements back into absolute positions.

    Accepts (process):
        pred: Either
            - a tensor [..., T, C] with C >= 2, where channels 0:2 are the mean
              displacement and channels 2: are uncertainty channels; or
            - a dict with "pred_trajs" ([..., K, T, 2]) plus any other keys
              (e.g. "confidences").
        last_position ([N, 2] or [2]): The last observed absolute position, one
            per agent, broadcast across time and modes.

    Returns:
        The same structure as the input, with coordinates converted to absolute:
            - tensor in -> tensor out of the same shape [..., T, C]; channels 0:2
              are converted to absolute positions, channels 2: are left
              untouched.
            - dict in -> dict out; "pred_trajs" is converted to absolute, and all
              other keys are passed through unchanged.
    """

    def process(self, pred, last_position):
        """
        Convert model outputs into absolute future trajectories.

        Args:
            pred (torch.Tensor or dict): A tensor [..., T, C] (C >= 2; channels
                0:2 are the mean displacement, channels 2: are uncertainty
                channels), or a dict with "pred_trajs" plus any other keys.
            last_position (torch.Tensor or Sequence): The last observed absolute
                position, [N, 2] or [2], one per agent, broadcast across time and
                modes.

        Returns:
            torch.Tensor or dict: The same structure as the input, with
                coordinates converted to absolute. For a tensor, channels 0:2 are
                made absolute and channels 2: are untouched. For a dict,
                "pred_trajs" is made absolute and all other keys are passed
                through unchanged.
        """
        if isinstance(pred, dict):
            processed = dict(pred)
            processed["pred_trajs"] = self.process(pred["pred_trajs"], last_position)
            return processed

        if not isinstance(pred, torch.Tensor):
            pred = torch.tensor(pred, dtype=torch.float32)

        coords = pred[..., :2]
        absolute_coords = self._to_absolute(coords, last_position)

        # Preserve any uncertainty channels beyond the first two, untouched.
        if pred.shape[-1] > 2:
            return torch.cat([absolute_coords, pred[..., 2:]], dim=-1)
        return absolute_coords

    @staticmethod
    def _to_absolute(coords, last_position):
        """
        Reconstruct absolute positions from displacements by cumulative sum from
        the last observed position.

        Args:
            coords (torch.Tensor): Mean displacements [..., T, 2].
            last_position (torch.Tensor or Sequence): Last observed absolute
                position, [N, 2] or [2], one per agent, broadcast across time and
                modes.

        Returns:
            torch.Tensor: Absolute positions [..., T, 2].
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
