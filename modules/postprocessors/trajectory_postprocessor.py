#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class TrajectoryPostprocessor:
    def __init__(self, prediction_type="displacement"):
        self.prediction_type = prediction_type

    def requires_last_position(self):
        return self.prediction_type in {"displacement", "relative"}

    def process(self, pred, last_position=None):
        """
        Convert raw model outputs to absolute future trajectories.

        pred:
            [N, T, 2+] model output. For probabilistic heads, the first two
            channels are treated as the predicted mean displacement/position.
        last_position:
            [N, 2] or [2] last absolute observed position.
        """
        if not isinstance(pred, torch.Tensor):
            pred = torch.tensor(pred, dtype=torch.float32)

        coords = pred[..., :2]

        if self.prediction_type == "absolute":
            return coords

        if not self.requires_last_position():
            raise ValueError(f"Unknown prediction_type: {self.prediction_type}")

        if last_position is None:
            raise ValueError("last_position is required for displacement postprocessing.")

        if not isinstance(last_position, torch.Tensor):
            last_position = torch.tensor(last_position, dtype=coords.dtype, device=coords.device)
        else:
            last_position = last_position.to(device=coords.device, dtype=coords.dtype)

        if last_position.dim() == 1:
            last_position = last_position.unsqueeze(0)

        return last_position.unsqueeze(1) + torch.cumsum(coords, dim=1)
