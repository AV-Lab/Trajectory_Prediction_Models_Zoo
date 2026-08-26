#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class TranslationPostprocessor:
    """Translate relative position predictions back to absolute coordinates.

    Translation changes trajectory means but not covariance or mode
    probabilities.
    """

    def process(self, prediction, last_position):
        """Translate every predicted mode by the final observed position.

        Args:
            prediction (dict): Unified prediction containing ``trajectories``,
                ``probabilities``, and ``covariances``.
            last_position (Tensor or Sequence): Final observed position.

        Returns:
            dict: Absolute trajectories with unchanged probabilities and
                covariances.
        """
        if not isinstance(prediction, dict):
            raise TypeError("TranslationPostprocessor expects a prediction dictionary.")
        trajectories = prediction["trajectories"]
        anchor = torch.as_tensor(
            last_position,
            dtype=trajectories.dtype,
            device=trajectories.device,
        )
        if anchor.dim() < 1 or anchor.size(-1) != trajectories.size(-1):
            raise ValueError(
                "last_position must have the same coordinate dimension as "
                "the prediction."
            )
        if anchor.dim() == 1:
            anchor = anchor.unsqueeze(0)
        while anchor.dim() < trajectories.dim():
            anchor = anchor.unsqueeze(-2)
        return {
            "trajectories": trajectories + anchor,
            "probabilities": prediction["probabilities"],
            "covariances": prediction["covariances"],
        }
