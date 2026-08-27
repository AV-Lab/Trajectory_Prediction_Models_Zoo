#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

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


def bivariate_gaussian_log_prob(target, mean, covariance):
    """Return a numerically stable bivariate Gaussian log density.

    Args:
        target: Target coordinates ending in dimension two.
        mean: Gaussian means broadcastable with ``target``.
        covariance: Covariance matrices ending in ``[2,2]``.

    Returns:
        Log density with the two coordinate dimensions reduced.
    """
    if target.size(-1) != 2 or mean.size(-1) != 2:
        raise ValueError("Bivariate Gaussian inputs must end in two coordinates.")
    if covariance.shape[-2:] != (2, 2):
        raise ValueError("Bivariate covariance must end in shape [2,2].")

    difference = target - mean
    cholesky = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(
        cholesky,
        difference.unsqueeze(-1),
        upper=False,
    ).squeeze(-1)
    mahalanobis = whitened.square().sum(dim=-1)
    log_determinant = 2.0 * torch.log(
        torch.diagonal(cholesky, dim1=-2, dim2=-1)
    ).sum(dim=-1)
    return -0.5 * (
        2.0 * math.log(2.0 * math.pi)
        + log_determinant
        + mahalanobis
    )
