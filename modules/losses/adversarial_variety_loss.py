#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adversarial and best-of-K variety losses for trajectory GANs.

Adapted from https://github.com/agrimgupta92/sgan.
Copyright (c) 2018 Agrim Gupta, Justin Johnson. Used under the MIT notice
retained in ``models/neural/gan/gan.py``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as functional

from modules.losses.bivariate_nll_loss import BivariateNLLLoss
from modules.losses.nll_loss import NLLLoss


class AdversarialVarietyLoss(nn.Module):
    """Combine randomized GAN label losses with best-of-K variety loss.

    Variety loss is evaluated in the selected trajectory representation.
    Candidate errors are summed over every valid target agent in a scene, and
    one candidate is selected jointly for that complete scene. This matches the
    source implementation rather than independent per-agent min-of-K.
    """

    def __init__(
        self,
        best_k,
        l2_loss_weight,
        positive_label_min,
        positive_label_max,
    ):
        """Initialize loss weights, sample count, and randomized labels.

        Args:
            best_k: Number of generated candidates used during training.
            l2_loss_weight: Weight applied to scene-level variety loss.
            positive_label_min: Minimum randomized real/generator label.
            positive_label_max: Maximum randomized real/generator label.

        Returns:
            None.
        """
        super().__init__()
        self.best_k = int(best_k)
        self.l2_loss_weight = float(l2_loss_weight)
        self.positive_label_min = float(positive_label_min)
        self.positive_label_max = float(positive_label_max)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured loss parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.best_k <= 0:
            raise ValueError("best_k must be positive.")
        if self.l2_loss_weight < 0.0:
            raise ValueError("l2_loss_weight must be non-negative.")
        if self.positive_label_min < 0.0:
            raise ValueError("positive_label_min must be non-negative.")
        if self.positive_label_min > self.positive_label_max:
            raise ValueError(
                "positive_label_min must not exceed positive_label_max."
            )

    def _positive_targets(self, scores):
        """Draw one official randomized positive label for a score tensor.

        Args:
            scores: Discriminator logits.

        Returns:
            Tensor matching ``scores`` and filled with one sampled label.
        """
        label = scores.new_empty(()).uniform_(
            self.positive_label_min,
            self.positive_label_max,
        )
        return torch.ones_like(scores) * label

    def generator_adversarial_loss(self, scores_fake):
        """Compute generator BCE against randomized positive labels.

        Args:
            scores_fake: Discriminator logits for generated trajectories.

        Returns:
            Scalar generator adversarial loss.
        """
        targets = self._positive_targets(scores_fake)
        return functional.binary_cross_entropy_with_logits(
            scores_fake,
            targets,
        )

    def discriminator_loss(self, scores_real, scores_fake):
        """Compute discriminator real-plus-fake BCE.

        Args:
            scores_real: Discriminator logits for ground-truth trajectories.
            scores_fake: Discriminator logits for detached generated paths.

        Returns:
            Scalar discriminator loss.
        """
        real_targets = self._positive_targets(scores_real)
        fake_targets = torch.zeros_like(scores_fake)
        real_loss = functional.binary_cross_entropy_with_logits(
            scores_real,
            real_targets,
        )
        fake_loss = functional.binary_cross_entropy_with_logits(
            scores_fake,
            fake_targets,
        )
        return real_loss + fake_loss

    @staticmethod
    def fake_trajectory(predictions):
        """Return point predictions for discriminator input."""
        return predictions

    @staticmethod
    def _best_of_k(step_loss, mask, weight, reference):
        """Reduce per-step candidate losses with scene-level best-of-K."""
        if step_loss.dim() != 4:
            raise ValueError("Candidate step loss must have shape [B,N,K,T].")
        if mask.shape != (step_loss.size(0), step_loss.size(1), step_loss.size(3)):
            raise ValueError("Candidate loss mask must have shape [B,N,T].")

        mask = mask.to(device=step_loss.device, dtype=torch.bool)
        scene_loss = (step_loss * mask.unsqueeze(2)).sum(dim=(1, 3))
        valid_steps = mask.sum(dim=(1, 2))
        valid_scenes = valid_steps > 0
        if not valid_scenes.any():
            return reference.sum() * 0.0, torch.zeros(
                step_loss.size(0),
                dtype=torch.long,
                device=step_loss.device,
            )

        winning_loss, winning_indices = scene_loss.min(dim=-1)
        total_winning_loss = winning_loss[valid_scenes].sum()
        total_valid_steps = valid_steps[valid_scenes].sum().to(step_loss.dtype)
        normalized_loss = total_winning_loss / total_valid_steps
        return normalized_loss * float(weight), winning_indices

    def variety_loss(self, predictions, target, mask):
        """Compute official scene-level best-of-K trajectory loss.

        Args:
            predictions: Generated trajectories ``[B,N,K,T,2]``.
            target: Ground-truth trajectories ``[B,N,T,2]``.
            mask: Valid target steps shaped ``[B,N,T]``.

        Returns:
            Tuple containing the weighted scalar loss and winning sample
            indices shaped ``[B]``.
        """
        if predictions.dim() != 5 or predictions.size(-1) != 2:
            raise ValueError(
                "GAN variety predictions must have shape [B,N,K,T,2]."
            )
        if target.shape != (
            predictions.size(0),
            predictions.size(1),
            predictions.size(3),
            predictions.size(4),
        ):
            raise ValueError(
                "GAN variety target must match predictions without K."
            )
        if mask.shape != target.shape[:-1]:
            raise ValueError("GAN variety mask must match target[..., 0].")

        target = target.to(
            device=predictions.device,
            dtype=predictions.dtype,
        )
        mask = mask.to(device=predictions.device, dtype=torch.bool)
        step_loss = (
            predictions - target.unsqueeze(2)
        ).square().sum(dim=-1)
        return self._best_of_k(
            step_loss,
            mask,
            self.l2_loss_weight,
            predictions,
        )

    def forward(self, predictions, target, mask):
        """Expose variety loss through the standard loss-call interface.

        Args:
            predictions: Generated trajectories ``[B,N,K,T,2]``.
            target: Ground-truth trajectories ``[B,N,T,2]``.
            mask: Valid target steps ``[B,N,T]``.

        Returns:
            Weighted scalar scene-level variety loss.
        """
        loss, _ = self.variety_loss(predictions, target, mask)
        return loss


class _AdversarialProbabilisticVarietyLoss(AdversarialVarietyLoss):
    """Shared adversarial objective with best-of-K trajectory NLL."""

    output_dim = None
    likelihood_class = None

    def __init__(
        self,
        best_k,
        nll_loss_weight,
        positive_label_min,
        positive_label_max,
        background_weight,
        background_std,
        density_floor,
    ):
        super().__init__(
            best_k=best_k,
            l2_loss_weight=0.0,
            positive_label_min=positive_label_min,
            positive_label_max=positive_label_max,
        )
        self.nll_loss_weight = float(nll_loss_weight)
        if self.nll_loss_weight < 0.0:
            raise ValueError("nll_loss_weight must be non-negative.")
        self.likelihood = self.likelihood_class(
            reduction="none",
            background_weight=background_weight,
            background_std=background_std,
            density_floor=density_floor,
        )

    def variety_loss(self, predictions, target, mask):
        """Compute scene-level best-of-K probabilistic reconstruction loss."""
        if predictions.dim() != 5 or predictions.size(-1) != self.output_dim:
            raise ValueError(
                "Probabilistic GAN predictions must have shape "
                f"[B,N,K,T,{self.output_dim}]."
            )
        expected_target_shape = (
            predictions.shape[:2] + predictions.shape[3:4] + (2,)
        )
        if target.shape != expected_target_shape:
            raise ValueError(
                "GAN variety target must match predictions without K."
            )
        if mask.shape != target.shape[:-1]:
            raise ValueError("GAN variety mask must match target[..., 0].")

        target = target.to(device=predictions.device, dtype=predictions.dtype)
        mask = mask.to(device=predictions.device, dtype=torch.bool)
        step_nll = self.likelihood(
            predictions,
            {
                "target": target.unsqueeze(2),
                "mask": mask.unsqueeze(2),
            },
        )
        return self._best_of_k(
            step_nll,
            mask,
            self.nll_loss_weight,
            predictions,
        )


class AdversarialGaussianVarietyLoss(_AdversarialProbabilisticVarietyLoss):
    """Adversarial BCE plus best-of-K diagonal-Gaussian NLL."""

    output_dim = 4
    likelihood_class = NLLLoss

    @staticmethod
    def fake_trajectory(predictions):
        """Draw differentiable diagonal-Gaussian discriminator samples."""
        mean = predictions[..., :2]
        standard_deviation = torch.exp(0.5 * predictions[..., 2:4])
        return mean + standard_deviation * torch.randn_like(mean)


class AdversarialBivariateVarietyLoss(_AdversarialProbabilisticVarietyLoss):
    """Adversarial BCE plus best-of-K bivariate-Gaussian NLL."""

    output_dim = 5
    likelihood_class = BivariateNLLLoss

    @staticmethod
    def fake_trajectory(predictions):
        """Draw differentiable correlated-Gaussian discriminator samples."""
        mean = predictions[..., :2]
        standard_deviation = torch.exp(0.5 * predictions[..., 2:4])
        correlation = predictions[..., 4]
        epsilon = torch.randn_like(mean)
        sample_x = standard_deviation[..., 0] * epsilon[..., 0]
        sample_y = standard_deviation[..., 1] * (
            correlation * epsilon[..., 0]
            + torch.sqrt((1.0 - correlation.square()).clamp_min(1.0e-12))
            * epsilon[..., 1]
        )
        return mean + torch.stack([sample_x, sample_y], dim=-1)
