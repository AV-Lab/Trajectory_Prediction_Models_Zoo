#!/usr/bin/env python3
"""Official-style Trajectron++ discrete-CVAE training objective."""

import torch
import torch.nn as nn

from core.modules.losses.loss_utils import bivariate_gaussian_log_prob


class TrajectronPlusPlusLoss(nn.Module):
    """Combine trajectory likelihood, categorical KL, and prior information."""

    def __init__(
        self,
        kl_min,
        kl_weight_start,
        kl_weight,
        kl_crossover,
        kl_sigmoid_divisor,
        mutual_information_weight,
        max_step_log_likelihood,
        use_logit_clipping,
        logit_clip_start,
        logit_clip_final,
        logit_clip_crossover,
        logit_clip_divisor,
    ):
        """Initialize objective terms and step-wise annealing parameters.

        Args:
            kl_min: Minimum categorical KL contribution.
            kl_weight_start: Initial KL multiplier.
            kl_weight: Final KL multiplier.
            kl_crossover: Optimization step at the KL sigmoid midpoint.
            kl_sigmoid_divisor: Controls the KL sigmoid transition width.
            mutual_information_weight: Prior mutual-information multiplier.
            max_step_log_likelihood: Upper clamp for per-step log likelihood.
            use_logit_clipping: Whether to clip centered training logits.
            logit_clip_start: Initial absolute categorical-logit limit.
            logit_clip_final: Final absolute categorical-logit limit.
            logit_clip_crossover: Logit-clipping sigmoid midpoint.
            logit_clip_divisor: Logit-clipping sigmoid transition divisor.

        Returns:
            None.
        """
        super().__init__()
        self.kl_min = float(kl_min)
        self.kl_weight_start = float(kl_weight_start)
        self.final_kl_weight = float(kl_weight)
        self.kl_crossover = float(kl_crossover)
        self.kl_sigmoid_divisor = float(kl_sigmoid_divisor)
        self.mutual_information_weight = float(mutual_information_weight)
        self.max_step_log_likelihood = float(max_step_log_likelihood)
        self.use_logit_clipping = bool(use_logit_clipping)
        self.logit_clip_start = float(logit_clip_start)
        self.logit_clip_final = float(logit_clip_final)
        self.logit_clip_crossover = float(logit_clip_crossover)
        self.logit_clip_divisor = float(logit_clip_divisor)
        self.register_buffer("annealing_step", torch.zeros((), dtype=torch.long))
        self.last_terms = {}
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate objective and annealing parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.kl_min < 0.0:
            raise ValueError("kl_min must be non-negative.")
        if self.kl_sigmoid_divisor <= 0.0:
            raise ValueError("kl_sigmoid_divisor must be positive.")
        if self.logit_clip_divisor <= 0.0:
            raise ValueError("logit_clip_divisor must be positive.")
        if self.logit_clip_start <= 0.0 or self.logit_clip_final <= 0.0:
            raise ValueError("logit clipping limits must be positive.")

    @staticmethod
    def _sigmoid_value(step, start, finish, crossover, divisor):
        """Evaluate the official sigmoid annealing schedule.

        Args:
            step: Current optimization step tensor.
            start: Initial value.
            finish: Final value.
            crossover: Sigmoid midpoint.
            divisor: Midpoint divisor controlling transition width.

        Returns:
            Scalar annealed value on ``step``'s device.
        """
        width = float(crossover) / float(divisor)
        if width == 0.0:
            return step.new_tensor(float(finish), dtype=torch.float32)
        argument = (step.float() - float(crossover)) / width
        return float(start) + (float(finish) - float(start)) * torch.sigmoid(
            argument
        )

    @property
    def current_kl_weight(self):
        """Return the KL multiplier at the current optimization step."""
        return self._sigmoid_value(
            self.annealing_step,
            self.kl_weight_start,
            self.final_kl_weight,
            self.kl_crossover,
            self.kl_sigmoid_divisor,
        )

    @property
    def current_logit_clip(self):
        """Return the categorical-logit limit at the current step."""
        return self._sigmoid_value(
            self.annealing_step,
            self.logit_clip_start,
            self.logit_clip_final,
            self.logit_clip_crossover,
            self.logit_clip_divisor,
        )

    def step_annealers(self):
        """Advance loss schedules after one optimizer update.

        Args:
            None.

        Returns:
            None.
        """
        self.annealing_step.add_(1)

    def _center_and_clip(self, logits):
        """Center and optionally clip categorical logits.

        Args:
            logits: Categorical logits ending in the latent dimension.

        Returns:
            Centered, optionally clipped logits.
        """
        logits = logits - logits.mean(dim=-1, keepdim=True)
        if self.use_logit_clipping and self.training:
            limit = self.current_logit_clip.to(
                device=logits.device,
                dtype=logits.dtype,
            )
            logits = logits.clamp(min=-limit, max=limit)
        return logits

    @staticmethod
    def _mutual_information(logits):
        """Estimate categorical mutual information across a minibatch.

        Args:
            logits: Valid categorical logits ``[M,K]``.

        Returns:
            Scalar Monte-Carlo mutual-information estimate.
        """
        probabilities = torch.softmax(logits, dim=-1)
        mean_probability = probabilities.mean(dim=0)
        marginal_entropy = -(
            mean_probability
            * mean_probability.clamp_min(1e-12).log()
        ).sum()
        conditional_entropy = -(
            probabilities
            * probabilities.clamp_min(1e-12).log()
        ).sum(dim=-1).mean()
        return marginal_entropy - conditional_entropy

    def forward(self, prediction, output):
        """Evaluate the Trajectron++ InfoVAE-style objective.

        Args:
            prediction: Model output containing latent-mode position
                distributions and categorical prior/posterior logits.
            output: Training target dictionary containing relative positions
                and a valid-step mask.

        Returns:
            Scalar loss.
        """
        means = prediction["mode_means"]
        covariances = prediction["mode_covariances"]
        posterior_logits = prediction["posterior_logits"]
        prior_logits = prediction["prior_logits"]
        latent_mask = prediction["latent_mask"].to(
            device=means.device,
            dtype=torch.bool,
        )
        target = output["target"].to(device=means.device, dtype=means.dtype)
        step_mask = output["mask"].to(device=means.device, dtype=torch.bool)
        if posterior_logits is None:
            raise ValueError(
                "TrajectronPlusPlusLoss requires posterior logits."
            )

        valid = latent_mask & step_mask.any(dim=-1)
        if not valid.any():
            return means.sum() * 0.0
        means = means[valid]
        covariances = covariances[valid]
        target = target[valid]
        step_mask = step_mask[valid]
        posterior_logits = posterior_logits[valid]
        prior_logits = prior_logits[valid]
        posterior_logits = self._center_and_clip(posterior_logits)
        prior_logits = self._center_and_clip(prior_logits)
        step_log_probability = bivariate_gaussian_log_prob(
            target.unsqueeze(-3),
            means,
            covariances,
        ).clamp(max=self.max_step_log_likelihood)
        step_log_probability = torch.where(
            step_mask.unsqueeze(-2),
            step_log_probability,
            torch.zeros_like(step_log_probability),
        )
        trajectory_log_probability = step_log_probability.sum(dim=-1)
        mixture_logits = (
            posterior_logits if self.training else prior_logits
        )
        log_weights = torch.log_softmax(mixture_logits, dim=-1)
        mixture_log_probability = torch.logsumexp(
            log_weights + trajectory_log_probability,
            dim=-1,
        )
        negative_log_likelihood = -mixture_log_probability.mean()
        if not self.training:
            self.last_terms = {
                "nll": negative_log_likelihood.detach(),
            }
            return negative_log_likelihood

        posterior_log_probability = torch.log_softmax(
            posterior_logits,
            dim=-1,
        )
        prior_log_probability = torch.log_softmax(
            prior_logits,
            dim=-1,
        )
        posterior_probability = posterior_log_probability.exp()
        kl = (
            posterior_probability
            * (posterior_log_probability - prior_log_probability)
        ).sum(dim=-1)
        kl = kl.mean().clamp_min(self.kl_min)
        mutual_information = self._mutual_information(prior_logits)
        kl_weight = self.current_kl_weight.to(
            device=means.device,
            dtype=means.dtype,
        )
        loss = (
            negative_log_likelihood
            + kl_weight * kl
            - self.mutual_information_weight * mutual_information
        )
        self.last_terms = {
            "nll": negative_log_likelihood.detach(),
            "kl": kl.detach(),
            "kl_weight": kl_weight.detach(),
            "mutual_information": mutual_information.detach(),
        }
        return loss
