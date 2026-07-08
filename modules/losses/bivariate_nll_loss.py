#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn

from modules.losses.loss_utils import apply_masked_reduction, mask_from_output, target_from_output


class BivariateNLLLoss(nn.Module):
    def __init__(self, eps=1e-6, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred, output):
        """
        pred: (..., 5) -> [mu_x, mu_y, log_sx, log_sy, rho_raw]
        target: (..., 2)
        """
        target = target_from_output(output)
        mask = mask_from_output(output)

        mu_x = pred[..., 0]
        mu_y = pred[..., 1]
        log_sx = pred[..., 2]
        log_sy = pred[..., 3]
        rho = torch.tanh(pred[..., 4])

        sx = torch.exp(log_sx).clamp_min(self.eps)
        sy = torch.exp(log_sy).clamp_min(self.eps)

        x = target[..., 0]
        y = target[..., 1]

        norm_x = (x - mu_x) / sx
        norm_y = (y - mu_y) / sy

        z = norm_x**2 + norm_y**2 - 2 * rho * norm_x * norm_y
        rho_term = (1 - rho**2).clamp_min(self.eps)

        loss = (
            log_sx +
            log_sy +
            0.5 * torch.log(rho_term) +
            z / (2 * rho_term) +
            math.log(2 * math.pi)
        )

        return apply_masked_reduction(loss, mask=mask, reduction=self.reduction)
