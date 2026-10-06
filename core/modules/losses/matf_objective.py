#!/usr/bin/env python3
"""Paper-aligned reconstruction and adversarial objectives for MATF-GAN."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MATFObjective(nn.Module):
    """Measure absolute-trajectory reconstruction and binary GAN losses.

    The standard ``forward`` method provides deterministic Phase 1 training.
    The dedicated adversarial trainer additionally calls the discriminator and
    generator methods during Phase 2.

    Args:
        reconstruction_weight: Phase 2 multiplier for trajectory error.
        reconstruction_type: ``l2`` squared Euclidean or ``l1`` coordinate
            distance, matching the alternatives described by the paper.

    Input:
        prediction: Generated displacements shaped ``[B,N,T,2]``.
        output: Training dictionary containing absolute target trajectories,
            last positions, and valid target masks.

    Returns:
        Scalar mean squared Euclidean error in absolute position space.
    """

    def __init__(self, reconstruction_weight, reconstruction_type):
        """Initialize the Phase 2 reconstruction weight.

        Args:
            reconstruction_weight: Non-negative trajectory-loss multiplier.
            reconstruction_type: ``l2`` or ``l1``.

        Returns:
            None.
        """
        super().__init__()
        self.reconstruction_weight = float(reconstruction_weight)
        self.reconstruction_type = str(reconstruction_type)
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate objective weights.

        Args:
            None.

        Returns:
            None.
        """
        if self.reconstruction_weight < 0.0:
            raise ValueError("reconstruction_weight must be non-negative.")

    def reconstruction_loss(self, prediction, output):
        """Compute valid absolute-position squared L2 reconstruction.

        Args:
            prediction: Future displacements shaped ``[B,N,T,2]``.
            output: Target dictionary with ``target``, ``last_position``, and
                ``mask`` tensors.

        Returns:
            Scalar reconstruction loss.
        """
        if prediction.dim() != 4 or prediction.size(-1) != 2:
            raise ValueError("MATF prediction must have shape [B,N,T,2].")
        target = output["target"].to(
            device=prediction.device, dtype=prediction.dtype
        )
        mask = output["mask"].to(device=prediction.device, dtype=torch.bool)
        last_position = output["last_position"].to(
            device=prediction.device, dtype=prediction.dtype
        )
        if target.shape != prediction.shape or mask.shape != prediction.shape[:-1]:
            raise ValueError("MATF target and mask must match prediction.")
        absolute = last_position.unsqueeze(-2) + prediction.cumsum(dim=-2)
        difference = absolute - target
        distance = (
            difference.square().sum(dim=-1)
            if self.reconstruction_type == "l2"
            else difference.abs().sum(dim=-1)
        )
        if not mask.any():
            return prediction.sum() * 0.0
        scene_loss = (distance * mask).sum(dim=(1, 2))
        valid_scene = mask.any(dim=(1, 2))
        return scene_loss[valid_scene].mean()

    @staticmethod
    def _scene_reduction(agent_loss, agent_mask):
        """Sum valid agent losses per scene, then average valid scenes.

        Args:
            agent_loss: Per-agent losses shaped ``[B,N]``.
            agent_mask: Valid-agent mask shaped ``[B,N]``.

        Returns:
            Scalar scene-balanced loss.
        """
        if agent_loss.shape != agent_mask.shape:
            raise ValueError("MATF score mask must match per-agent losses.")
        agent_mask = agent_mask.to(device=agent_loss.device, dtype=torch.bool)
        valid_scenes = agent_mask.any(dim=-1)
        if not valid_scenes.any():
            return agent_loss.sum() * 0.0
        scene_loss = (
            agent_loss * agent_mask.to(dtype=agent_loss.dtype)
        ).sum(dim=-1)
        return scene_loss[valid_scenes].mean()

    @classmethod
    def discriminator_loss(cls, scores_real, scores_fake, score_mask):
        """Compute scene-balanced real-plus-fake binary cross entropy.

        Args:
            scores_real: Valid-agent real logits.
            scores_fake: Valid-agent generated logits.
            score_mask: Valid target agents shaped ``[B,N]``.

        Returns:
            Scalar discriminator loss.
        """
        real_loss = F.binary_cross_entropy_with_logits(
            scores_real,
            torch.ones_like(scores_real),
            reduction="none",
        )
        fake_loss = F.binary_cross_entropy_with_logits(
            scores_fake,
            torch.zeros_like(scores_fake),
            reduction="none",
        )
        return cls._scene_reduction(real_loss + fake_loss, score_mask)

    @classmethod
    def generator_adversarial_loss(cls, scores_fake, score_mask):
        """Compute scene-balanced generator BCE against real labels.

        Args:
            scores_fake: Valid-agent generated logits.
            score_mask: Valid target agents shaped ``[B,N]``.

        Returns:
            Scalar adversarial generator loss.
        """
        agent_loss = F.binary_cross_entropy_with_logits(
            scores_fake,
            torch.ones_like(scores_fake),
            reduction="none",
        )
        return cls._scene_reduction(agent_loss, score_mask)

    def generator_loss(self, prediction, output, scores_fake, score_mask):
        """Combine Phase 2 reconstruction and adversarial objectives.

        Args:
            prediction: Generated displacements ``[B,N,T,2]``.
            output: MATF training-output dictionary.
            scores_fake: Valid-agent generated logits.
            score_mask: Valid target agents shaped ``[B,N]``.

        Returns:
            Dictionary containing total, reconstruction, and adversarial loss.
        """
        reconstruction = self.reconstruction_loss(prediction, output)
        adversarial = self.generator_adversarial_loss(
            scores_fake, score_mask
        )
        total = adversarial + self.reconstruction_weight * reconstruction
        return {
            "total": total,
            "reconstruction": reconstruction,
            "adversarial": adversarial,
        }

    def forward(self, prediction, output):
        """Expose deterministic Phase 1 reconstruction training.

        Args:
            prediction: Generated displacements ``[B,N,T,2]``.
            output: MATF training-output dictionary.

        Returns:
            Scalar absolute-position reconstruction loss.
        """
        return self.reconstruction_loss(prediction, output)
