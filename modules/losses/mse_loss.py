#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch.nn as nn


class MSELoss(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.loss_fn = nn.MSELoss(reduction=reduction)

    def forward(self, pred, target):
        return self.loss_fn(pred, target)