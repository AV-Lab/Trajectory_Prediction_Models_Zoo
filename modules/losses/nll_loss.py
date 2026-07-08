#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn

from modules.losses.loss_utils import apply_masked_reduction, mask_from_output, target_from_output


class NLLLoss(nn.Module):
    def __init__(self, eps=1e-6, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred, output):
        """
        pred: (..., 4) -> [mu_x, mu_y, log_var_x, log_var_y]
        target: (..., 2)
        """
        target = target_from_output(output)
        mask = mask_from_output(output)

        mu = pred[..., :2]
        log_var = pred[..., 2:]

        var = torch.exp(log_var).clamp_min(self.eps)
        diff = target - mu

        loss = 0.5 * (
            log_var[..., 0] +
            log_var[..., 1] +
            (diff[..., 0] ** 2) / var[..., 0] +
            (diff[..., 1] ** 2) / var[..., 1] +
            2 * math.log(2 * math.pi)
        )

        return apply_masked_reduction(loss, mask=mask, reduction=self.reduction)
