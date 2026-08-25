#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class TranslationPostprocessor:
    """Translate relative position predictions back to absolute coordinates.

    Translation changes the trajectory mean but not its covariance. Dictionary
    inputs therefore receive an absolute ``pred_traj`` while every other field,
    including ``covariance``, is preserved unchanged.
    """

    def process(self, prediction, last_position):
        if isinstance(prediction, dict):
            output = dict(prediction)
            output["pred_traj"] = self.process(
                prediction["pred_traj"], last_position
            )
            return output

        if not isinstance(prediction, torch.Tensor):
            prediction = torch.as_tensor(prediction, dtype=torch.float32)
        anchor = torch.as_tensor(
            last_position,
            dtype=prediction.dtype,
            device=prediction.device,
        )
        if anchor.dim() < 1 or anchor.size(-1) != prediction.size(-1):
            raise ValueError(
                "last_position must have the same coordinate dimension as "
                "the prediction."
            )
        if anchor.dim() == 1:
            anchor = anchor.unsqueeze(0)
        while anchor.dim() < prediction.dim():
            anchor = anchor.unsqueeze(-2)
        return prediction + anchor
