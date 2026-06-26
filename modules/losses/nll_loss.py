#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn


class NLLLoss(nn.Module):
    def __init__(self, eps=1e-6, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred, target):
        """
        pred: (..., 4) -> [mu_x, mu_y, log_var_x, log_var_y]
        target: (..., 2)
        """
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

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss