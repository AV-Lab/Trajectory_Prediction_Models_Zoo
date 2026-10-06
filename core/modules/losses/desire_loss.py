#!/usr/bin/env python3
"""End-to-end multi-task objective for DESIRE."""

import torch
import torch.nn as nn

from .gaussian_kl_loss import GaussianKLDivergenceLoss


class DESIRELoss(nn.Module):
    """Combine DESIRE reconstruction, KL, ranking, and refinement losses."""

    def __init__(
        self,
        reconstruction_weight,
        kl_weight,
        ranking_weight,
        refinement_weight,
        free_bits,
    ):
        """Initialize paper loss weights and reusable Gaussian KL loss.

        Args:
            reconstruction_weight: Initial-sample trajectory loss weight.
            kl_weight: Posterior-to-prior KL weight.
            ranking_weight: Candidate ranking cross-entropy weight.
            refinement_weight: Corrected-trajectory loss weight.
            free_bits: Per-latent-dimension KL lower bound.

        Returns:
            None.
        """
        super().__init__()
        self.reconstruction_weight = float(reconstruction_weight)
        self.kl_weight = float(kl_weight)
        self.ranking_weight = float(ranking_weight)
        self.refinement_weight = float(refinement_weight)
        self.free_bits = float(free_bits)
        self._validate_parameters()
        self.kl_divergence = GaussianKLDivergenceLoss(
            free_bits=self.free_bits,
            reduction="none",
        )

    def _validate_parameters(self):
        """Validate non-negative multi-task weights.

        Args:
            None.

        Returns:
            None.
        """
        values = (
            self.reconstruction_weight,
            self.kl_weight,
            self.ranking_weight,
            self.refinement_weight,
            self.free_bits,
        )
        if min(values) < 0.0:
            raise ValueError("DESIRE loss weights and free_bits must be non-negative.")
        if sum(values[:4]) <= 0.0:
            raise ValueError("At least one DESIRE loss weight must be positive.")

    @staticmethod
    def _validate_inputs(prediction, output):
        """Validate prediction and target tensor contracts.

        Args:
            prediction: DESIRE forward-output dictionary.
            output: DESIRE preprocessing target dictionary.

        Returns:
            Tuple ``(samples, scores, refinements, target, mask)``.
        """
        if not isinstance(prediction, dict):
            raise TypeError("DESIRELoss expects a prediction dictionary.")
        samples = prediction["samples"]
        scores = prediction["scores"]
        refinements = prediction["refinements"]
        target = output["target"].to(
            device=samples.device, dtype=samples.dtype
        )
        mask = output["mask"].to(device=samples.device, dtype=torch.bool)
        if samples.dim() != 5 or samples.size(-1) != 2:
            raise ValueError("DESIRE samples must have shape [B,N,K,T,2].")
        if target.shape != (samples.size(0), samples.size(1), samples.size(3), 2):
            raise ValueError("DESIRE target does not match sample axes.")
        if mask.shape != target.shape[:-1]:
            raise ValueError("DESIRE mask does not match target axes.")
        if scores.shape != samples.shape[:3]:
            raise ValueError("DESIRE scores must have shape [B,N,K].")
        if refinements.shape != samples.shape:
            raise ValueError("DESIRE refinements must match samples.")
        return samples, scores, refinements, target, mask

    @staticmethod
    def _trajectory_error(candidates, target, mask):
        """Compute masked pointwise L2 errors for every candidate.

        Args:
            candidates: Relative trajectories ``[B,N,K,T,2]``.
            target: Relative ground truth ``[B,N,T,2]``.
            mask: Valid target points ``[B,N,T]``.

        Returns:
            Pointwise distances shaped ``[B,N,K,T]``.
        """
        difference = candidates - target.unsqueeze(2)
        distance = torch.linalg.vector_norm(difference, dim=-1)
        return distance * mask.unsqueeze(2).to(dtype=distance.dtype)

    @staticmethod
    def _mean_valid_agent(values, valid_agents):
        """Average one scalar per agent over valid training agents.

        Args:
            values: Per-agent tensor shaped ``[B,N]``.
            valid_agents: Boolean mask shaped ``[B,N]``.

        Returns:
            Scalar mean or a differentiable zero without valid agents.
        """
        if not valid_agents.any():
            return values.sum() * 0.0
        return values[valid_agents].mean()

    def reconstruction_loss(self, samples, target, mask):
        """Average initial trajectory error across all latent samples.

        Args:
            samples: Initial relative candidates ``[B,N,K,T,2]``.
            target: Relative ground truth ``[B,N,T,2]``.
            mask: Valid target points ``[B,N,T]``.

        Returns:
            Scalar reconstruction loss.
        """
        error = self._trajectory_error(samples, target, mask)
        per_agent = error.sum(dim=-1).mean(dim=-1)
        return self._mean_valid_agent(per_agent, mask.any(dim=-1))

    def ranking_loss(self, samples, scores, target, mask):
        """Match learned score probabilities to ground-truth proximity.

        Args:
            samples: Initial relative candidates ``[B,N,K,T,2]``.
            scores: Accumulated candidate rewards ``[B,N,K]``.
            target: Relative ground truth ``[B,N,T,2]``.
            mask: Valid target points ``[B,N,T]``.

        Returns:
            Scalar soft-target cross-entropy loss.
        """
        error = self._trajectory_error(samples, target, mask)
        valid_time = mask.unsqueeze(2)
        maximum_error = error.masked_fill(~valid_time, float("-inf")).max(
            dim=-1
        ).values
        valid_agents = mask.any(dim=-1)
        maximum_error = torch.where(
            valid_agents.unsqueeze(-1),
            maximum_error,
            torch.zeros_like(maximum_error),
        )
        target_probability = torch.softmax(-maximum_error.detach(), dim=-1)
        log_probability = torch.log_softmax(scores, dim=-1)
        per_agent = -(target_probability * log_probability).sum(dim=-1)
        return self._mean_valid_agent(per_agent, valid_agents)

    def refinement_loss(self, samples, refinements, target, mask):
        """Measure corrected trajectory error across every candidate.

        Args:
            samples: Initial relative candidates ``[B,N,K,T,2]``.
            refinements: Predicted full-horizon corrections matching samples.
            target: Relative ground truth ``[B,N,T,2]``.
            mask: Valid target points ``[B,N,T]``.

        Returns:
            Scalar refinement loss.
        """
        error = self._trajectory_error(
            samples + refinements, target, mask
        )
        per_agent = error.sum(dim=-1).mean(dim=-1)
        return self._mean_valid_agent(per_agent, mask.any(dim=-1))

    def forward(self, prediction, output):
        """Compute the single end-to-end DESIRE training objective.

        Args:
            prediction: DESIRE forward-output dictionary.
            output: Target dictionary from DESIRE preprocessing.

        Returns:
            Weighted scalar sum of reconstruction, KL, ranking, and refinement.
        """
        samples, scores, refinements, target, mask = self._validate_inputs(
            prediction, output
        )
        reconstruction = self.reconstruction_loss(samples, target, mask)
        ranking = self.ranking_loss(samples, scores, target, mask)
        refinement = self.refinement_loss(
            samples, refinements, target, mask
        )
        latent = prediction["latent"]
        if latent.get("posterior_mean") is None:
            raise ValueError("DESIRE training loss requires posterior parameters.")
        kl_per_agent = self.kl_divergence(latent, output)
        kl = self._mean_valid_agent(kl_per_agent, mask.any(dim=-1))
        return (
            self.reconstruction_weight * reconstruction
            + self.kl_weight * kl
            + self.ranking_weight * ranking
            + self.refinement_weight * refinement
        )
