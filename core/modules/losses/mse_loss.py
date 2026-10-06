#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from core.modules.losses.loss_utils import apply_masked_reduction, mask_from_output, target_from_output


class MSELoss(nn.Module):
    def __init__(self, reduction):
        super().__init__()
        self.reduction = str(reduction)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured MSE parameters.

        Args:
            None.

        Returns:
            None.
        """
        return None

    def forward(self, pred, output):
        target = target_from_output(output)
        mask = mask_from_output(output)
        loss = torch.square(pred - target)
        return apply_masked_reduction(loss, mask=mask, reduction=self.reduction)
