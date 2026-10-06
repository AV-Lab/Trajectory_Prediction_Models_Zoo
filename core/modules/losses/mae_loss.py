#!/usr/bin/env python3
"""Masked mean absolute trajectory error for regression training."""

import torch
import torch.nn as nn

from core.modules.losses.loss_utils import (
    apply_masked_reduction,
    mask_from_output,
    target_from_output,
)


class MAELoss(nn.Module):
    """Compute coordinate-wise absolute error over valid trajectory steps.

    Args:
        reduction: ``mean``, ``sum``, or ``none`` over valid coordinates.

    Input:
        pred: Predicted trajectory tensor.
        output: Target tensor or dictionary containing ``target`` and ``mask``.

    Returns:
        Reduced absolute-error tensor.
    """

    def __init__(self, reduction):
        """Initialize the requested masked reduction.

        Args:
            reduction: ``mean``, ``sum``, or ``none``.

        Returns:
            None.
        """
        super().__init__()
        self.reduction = str(reduction)
        self._validate_parameters()

    def _validate_parameters(self):
        """Reserve class-level validation for non-schema invariants.

        Args:
            None.

        Returns:
            None.
        """
        return None

    def forward(self, pred, output):
        """Compute masked absolute trajectory error.

        Args:
            pred: Prediction tensor matching the target shape.
            output: Target tensor or target/mask dictionary.

        Returns:
            Absolute error with the configured reduction.
        """
        target = target_from_output(output)
        mask = mask_from_output(output)
        loss = torch.abs(pred - target)
        return apply_masked_reduction(
            loss,
            mask=mask,
            reduction=self.reduction,
        )
