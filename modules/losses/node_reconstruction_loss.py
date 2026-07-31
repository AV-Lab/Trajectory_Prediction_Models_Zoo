#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class NodeReconstructionLoss(nn.Module):
    """Masked Huber loss for reconstructing hidden graph-node features."""

    def __init__(self, beta, reduction):
        super().__init__()
        self.beta = float(beta)
        self.reduction = str(reduction)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured loss parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.beta <= 0.0:
            raise ValueError("beta must be positive.")

    def forward(self, prediction, output=None):
        if not isinstance(prediction, dict):
            raise TypeError(
                "NodeReconstructionLoss expects a prediction dictionary."
            )
        required = {"prediction", "target", "mask"}
        missing = required - set(prediction)
        if missing:
            names = ", ".join(sorted(missing))
            raise KeyError(f"Node reconstruction prediction is missing: {names}.")

        reconstructed = prediction["prediction"]
        target = prediction["target"].to(
            device=reconstructed.device,
            dtype=reconstructed.dtype,
        )
        mask = prediction["mask"].to(
            device=reconstructed.device,
            dtype=torch.bool,
        )
        if reconstructed.shape != target.shape:
            raise ValueError(
                "Node reconstruction prediction and target shapes must match."
            )
        if mask.shape != reconstructed.shape[:-1]:
            raise ValueError(
                "Node reconstruction mask must match token leading dimensions."
            )

        loss = F.smooth_l1_loss(
            reconstructed,
            target,
            beta=self.beta,
            reduction="none",
        ).mean(dim=-1)
        if self.reduction == "none":
            return torch.where(mask, loss, torch.zeros_like(loss))
        valid_loss = loss[mask]
        if valid_loss.numel() == 0:
            return reconstructed.sum() * 0.0
        if self.reduction == "sum":
            return valid_loss.sum()
        return valid_loss.mean()
