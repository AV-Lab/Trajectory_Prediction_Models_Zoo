#!/usr/bin/env python3
"""Official EWTA-to-GMM-NLL objective for MTP-GO."""

import math

import torch
import torch.nn as nn


class MTPGOLoss(nn.Module):
    """Train MTP-GO with evolving WTA warm-up followed by mixture NLL."""

    def __init__(self, huber_delta, covariance_epsilon):
        """Initialize the scheduled objective.

        Args:
            huber_delta: Huber transition point used by EWTA.
            covariance_epsilon: Positive covariance diagonal regularizer.

        Returns:
            None.
        """
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.covariance_epsilon = float(covariance_epsilon)
        self.epoch_index = 0
        self.total_epochs = 1
        self.validation_only = False
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate loss parameters.

        Args:
            None.

        Returns:
            None.
        """
        if min(self.huber_delta, self.covariance_epsilon) <= 0.0:
            raise ValueError("MTP-GO loss parameters must be positive.")

    def set_epoch(self, epoch, total_epochs, validation=False):
        """Select the current EWTA/NLL phase.

        Args:
            epoch: One-based training epoch.
            total_epochs: Total configured training epochs.
            validation: Whether validation should use steady-state NLL only.

        Returns:
            None.
        """
        self.epoch_index = max(int(epoch) - 1, 0)
        self.total_epochs = max(int(total_epochs), 1)
        self.validation_only = bool(validation)

    @staticmethod
    def _read_inputs(prediction, output):
        """Read and align MTP-GO prediction and target tensors.

        Args:
            prediction: Model prediction dictionary.
            output: Preprocessed supervision dictionary.

        Returns:
            Tuple of means, covariances, logits, targets, and masks.
        """
        if not isinstance(prediction, dict):
            raise ValueError("MTPGOLoss expects a prediction dictionary.")
        required = {
            "full_state_means",
            "full_state_covariances",
            "mode_logits",
        }
        missing = sorted(required - set(prediction))
        if missing:
            raise ValueError(f"MTP-GO prediction is missing keys: {missing}.")
        means = prediction["full_state_means"]
        covariances = prediction["full_state_covariances"]
        logits = prediction["mode_logits"]
        target = output["target_state"].to(device=means.device, dtype=means.dtype)
        mask = output["mask"].to(device=means.device, dtype=torch.bool)
        if means.shape[:2] != target.shape[:2]:
            raise ValueError("MTP-GO prediction and target agent axes must match.")
        if means.shape[-2:] != (target.size(-2), target.size(-1)):
            raise ValueError("MTP-GO prediction and target state axes must match.")
        if covariances.shape != means.shape + (means.size(-1),):
            raise ValueError("MTP-GO full-state covariance shape is invalid.")
        if logits.shape != means.shape[:3]:
            raise ValueError("MTP-GO mode logits must have shape [B,N,K].")
        if mask.shape != target.shape[:-1]:
            raise ValueError("MTP-GO loss mask must have shape [B,N,T].")
        return means, covariances, logits, target, mask

    def _ewta(self, means, target, mask, winners):
        """Compute evolving winner-takes-all trajectory Huber loss.

        Args:
            means: State means shaped ``[B,N,K,T,S]``.
            target: Target states shaped ``[B,N,T,S]``.
            mask: Valid target mask shaped ``[B,N,T]``.
            winners: Number of lowest-error modes receiving gradients.

        Returns:
            Scalar EWTA loss.
        """
        expanded_target = target.unsqueeze(-3)
        difference = torch.abs(means - expanded_target)
        quadratic = torch.minimum(
            difference, difference.new_tensor(self.huber_delta)
        )
        linear = difference - quadratic
        huber = 0.5 * quadratic.square() + self.huber_delta * linear
        trajectory_error = (
            huber.sum(dim=-1) * mask.unsqueeze(-2).to(huber.dtype)
        ).sum(dim=-1)
        selected = torch.topk(
            trajectory_error,
            k=int(winners),
            dim=-1,
            largest=False,
        ).values
        valid_agents = mask.any(dim=-1)
        if not valid_agents.any():
            return selected.sum() * 0.0
        return selected[valid_agents].mean()

    def _nll(self, means, covariances, logits, target, mask):
        """Compute official timestep-wise Gaussian-mixture NLL reduction.

        Args:
            means: State means shaped ``[B,N,K,T,S]``.
            covariances: Full covariances shaped ``[B,N,K,T,S,S]``.
            logits: Constant mode logits shaped ``[B,N,K]``.
            target: Target states shaped ``[B,N,T,S]``.
            mask: Valid target mask shaped ``[B,N,T]``.

        Returns:
            Scalar NLL, averaged over valid agents and summed over time.
        """
        state_dim = means.size(-1)
        identity = torch.eye(
            state_dim, device=means.device, dtype=means.dtype
        )
        covariance = 0.5 * (covariances + covariances.transpose(-1, -2))
        covariance = covariance + self.covariance_epsilon * identity
        distribution = torch.distributions.MultivariateNormal(
            means.permute(0, 1, 3, 2, 4),
            covariance_matrix=covariance.permute(0, 1, 3, 2, 4, 5),
        )
        component_log_probability = distribution.log_prob(target.unsqueeze(-2))
        log_weights = torch.log_softmax(logits, dim=-1).unsqueeze(-2)
        timestep_nll = -torch.logsumexp(
            log_weights + component_log_probability,
            dim=-1,
        )
        numeric_mask = mask.to(timestep_nll.dtype)
        counts = numeric_mask.sum(dim=(0, 1))
        summed = (timestep_nll * numeric_mask).sum(dim=(0, 1))
        per_timestep = torch.where(
            counts > 0,
            summed / counts.clamp_min(1.0),
            torch.zeros_like(summed),
        )
        return per_timestep.sum()

    def forward(self, prediction, output):
        """Evaluate the objective for the configured training phase.

        Args:
            prediction: MTP-GO mixture prediction dictionary.
            output: Supervision dictionary containing target states and mask.

        Returns:
            Scalar scheduled loss.
        """
        means, covariances, logits, target, mask = self._read_inputs(
            prediction, output
        )
        if self.validation_only:
            return self._nll(means, covariances, logits, target, mask)

        ewta_epochs = max(self.total_epochs // 8, 1)
        warm_epochs = max(self.total_epochs // 4, ewta_epochs + 1)
        if self.epoch_index < ewta_epochs:
            fraction = (ewta_epochs - self.epoch_index) / ewta_epochs
            winners = max(
                1,
                min(means.size(2), math.ceil(means.size(2) * fraction)),
            )
            return self._ewta(means, target, mask, winners)

        nll = self._nll(means, covariances, logits, target, mask)
        if self.epoch_index < warm_epochs:
            weight = (warm_epochs - self.epoch_index) / (
                warm_epochs - ewta_epochs
            )
            ewta = self._ewta(means, target, mask, winners=1)
            return weight * ewta + (1.0 - weight) * nll
        return nll
