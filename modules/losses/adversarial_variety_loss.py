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


class AdversarialVarietyLoss(nn.Module):
    """Combine randomized GAN label losses with best-of-K variety loss.

    Variety loss is evaluated on predicted frame-to-frame displacements.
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

    def variety_loss(self, predictions, target, mask):
        """Compute official scene-level best-of-K displacement loss.

        Args:
            predictions: Generated displacements ``[B,N,K,T,2]``.
            target: Ground-truth displacements ``[B,N,T,2]``.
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
        squared_error = (
            predictions - target.unsqueeze(2)
        ).square().sum(dim=-1)
        squared_error = squared_error * mask.unsqueeze(2)
        scene_error = squared_error.sum(dim=(1, 3))
        valid_steps = mask.sum(dim=(1, 2))
        valid_scenes = valid_steps > 0
        if not valid_scenes.any():
            return predictions.sum() * 0.0, torch.zeros(
                predictions.size(0),
                dtype=torch.long,
                device=predictions.device,
            )

        winning_error, winning_indices = scene_error.min(dim=-1)
        normalized = winning_error[valid_scenes] / valid_steps[
            valid_scenes
        ].to(predictions.dtype)
        loss = normalized.sum() * self.l2_loss_weight
        return loss, winning_indices

    def forward(self, predictions, target, mask):
        """Expose variety loss through the standard loss-call interface.

        Args:
            predictions: Generated displacements ``[B,N,K,T,2]``.
            target: Ground-truth displacements ``[B,N,T,2]``.
            mask: Valid target steps ``[B,N,T]``.

        Returns:
            Weighted scalar scene-level variety loss.
        """
        loss, _ = self.variety_loss(predictions, target, mask)
        return loss
