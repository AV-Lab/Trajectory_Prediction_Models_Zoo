#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


def target_from_output(output):
    if isinstance(output, dict):
        return output["target"]
    return output


def mask_from_output(output):
    if isinstance(output, dict):
        return output.get("mask")
    return None


def apply_masked_reduction(loss, mask=None, reduction="mean"):
    if mask is None:
        if reduction == "mean":
            return loss.mean()
        if reduction == "sum":
            return loss.sum()
        return loss

    mask = mask.to(device=loss.device, dtype=torch.bool)
    while mask.dim() < loss.dim():
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(loss)

    if reduction == "none":
        return torch.where(mask, loss, torch.zeros_like(loss))

    valid_loss = loss[mask]
    if valid_loss.numel() == 0:
        return loss.sum() * 0.0

    if reduction == "mean":
        return valid_loss.mean()
    if reduction == "sum":
        return valid_loss.sum()
    raise ValueError(f"Unknown reduction: {reduction}")
