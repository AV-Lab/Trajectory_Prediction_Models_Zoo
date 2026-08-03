#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Noise-conditioned generators for track-level trajectory GANs."""

import torch
import torch.nn as nn

from models.components.trajectory import AutoregressiveLSTMDecoder, DirectMLPDecoder


class BaseGenerator(nn.Module):
    """Encode masked displacement histories and combine them with noise."""

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        pred_len,
        decoder_hidden_dim,
        noise_dim,
        noise_type,
        noise_mix_type,
    ):
        """Initialize shared generator components.

        Args:
            prediction_head: Point displacement head.
            trajectory_encoder: Registered observed-history encoder.
            pred_len: Number of future steps.
            decoder_hidden_dim: Future decoder dimension.
            noise_dim: Latent-noise dimension.
            noise_type: ``gaussian`` or ``uniform``.
            noise_mix_type: ``global`` per scene or ``ped`` per agent.

        Returns:
            None.
        """
        super().__init__()
        self.trajectory_encoder = trajectory_encoder
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.noise_dim = int(noise_dim)
        self.noise_type = str(noise_type)
        self.noise_mix_type = str(noise_mix_type)
        self.prediction_head = prediction_head
        self.pred_len = int(pred_len)
        self._validate_parameters()
        self.context_projection = nn.Linear(
            int(self.trajectory_encoder.embedding_dim),
            self.decoder_hidden_dim - self.noise_dim,
        )

    def _validate_parameters(self):
        """Validate generator parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.trajectory_encoder is None:
            raise ValueError("GAN generator requires a trajectory_encoder.")
        if self.decoder_hidden_dim <= 0:
            raise ValueError("decoder_hidden_dim must be positive.")
        if self.noise_dim <= 0:
            raise ValueError("noise_dim must be positive.")
        if self.noise_dim >= self.decoder_hidden_dim:
            raise ValueError("noise_dim must be smaller than decoder_hidden_dim.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")

    def _sample_noise(self, reference, batch_size, num_agents, user_noise):
        """Create or validate latent noise.

        Args:
            reference: Tensor providing dtype and device.
            batch_size: Number of scenes.
            num_agents: Padded agents per scene.
            user_noise: Optional deterministic noise tensor.

        Returns:
            Noise shaped ``[B,N,noise_dim]``.
        """
        expected_shape = (
            (batch_size, 1, self.noise_dim)
            if self.noise_mix_type == "global"
            else (batch_size, num_agents, self.noise_dim)
        )
        if user_noise is not None:
            noise = torch.as_tensor(
                user_noise, dtype=reference.dtype, device=reference.device
            )
            if tuple(noise.shape) != expected_shape:
                raise ValueError(
                    f"user_noise must have shape {expected_shape}, "
                    f"got {tuple(noise.shape)}."
                )
        elif self.noise_type == "gaussian":
            noise = reference.new_empty(expected_shape).normal_()
        else:
            noise = reference.new_empty(expected_shape).uniform_(-1.0, 1.0)
        if self.noise_mix_type == "global":
            noise = noise.expand(batch_size, num_agents, self.noise_dim)
        return noise

    def _condition(self, inputs, trajectory_embedding, user_noise):
        """Combine an encoded observation history with latent noise.

        Args:
            inputs: Model inputs containing displacement histories and masks.
            trajectory_embedding: Encoded histories shaped ``[B,N,D]``.
            user_noise: Optional deterministic latent noise.

        Returns:
            Tuple containing observed displacements, agent mask, and the
            noise-conditioned decoder state ``[B,N,H]``.
        """
        observed = inputs["obs_disp"]
        agent_mask = inputs["agent_mask"]
        context = self.context_projection(trajectory_embedding)
        noise = self._sample_noise(
            observed, observed.size(0), observed.size(1), user_noise
        )
        conditioned_state = torch.cat([context, noise], dim=-1)
        conditioned_state = torch.where(
            agent_mask.unsqueeze(-1),
            conditioned_state,
            torch.zeros_like(conditioned_state),
        )
        return observed, agent_mask, conditioned_state


class AutoregressiveGenerator(BaseGenerator):
    """Generate trajectories autoregressively from history and noise."""

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        pred_len,
        decoder_hidden_dim,
        noise_dim,
        noise_type,
        noise_mix_type,
    ):
        """Initialize the autoregressive generator.

        Args:
            prediction_head: Point displacement head.
            trajectory_encoder: Registered observed-history encoder.
            pred_len: Number of future steps.
            decoder_hidden_dim: Recurrent decoder dimension.
            noise_dim: Latent-noise dimension.
            noise_type: ``gaussian`` or ``uniform``.
            noise_mix_type: ``global`` per batch item or ``ped`` per agent.

        Returns:
            None.
        """
        super().__init__(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            pred_len=pred_len,
            decoder_hidden_dim=decoder_hidden_dim,
            noise_dim=noise_dim,
            noise_type=noise_type,
            noise_mix_type=noise_mix_type,
        )
        self.decoder = AutoregressiveLSTMDecoder(
            input_dim=2,
            input_embedding_dim=2,
            hidden_dim=self.decoder_hidden_dim,
            num_layers=1,
            dropout=0.0,
            embed_input=False,
        )

    def forward(
        self,
        inputs,
        trajectory_embedding,
        user_noise=None,
    ):
        """Generate one future using recurrent feedback.

        Args:
            inputs: Model inputs containing displacement histories and masks.
            trajectory_embedding: Encoded histories shaped ``[B,N,D]``.
            user_noise: Optional deterministic latent noise.

        Returns:
            Future displacements shaped ``[B,N,pred_len,2]``.
        """
        observed, agent_mask, conditioned_state = self._condition(
            inputs,
            trajectory_embedding,
            user_noise,
        )
        return self.decoder(
            initial_input=observed[:, :, -1],
            initial_hidden=conditioned_state.reshape(1, -1, self.decoder_hidden_dim),
            initial_cell=None,
            pred_len=self.pred_len,
            prediction_head=self.prediction_head,
            valid_mask=agent_mask,
        )


class DirectGenerator(BaseGenerator):
    """Generate complete trajectories directly from history and noise."""

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        pred_len,
        decoder_hidden_dim,
        noise_dim,
        noise_type,
        noise_mix_type,
    ):
        """Initialize the direct GAN generator.

        Args:
            prediction_head: Point displacement head.
            trajectory_encoder: Registered observed-history encoder.
            pred_len: Number of future steps.
            decoder_hidden_dim: Noise-conditioned decoder dimension.
            noise_dim: Latent-noise dimension.
            noise_type: ``gaussian`` or ``uniform``.
            noise_mix_type: ``global`` per batch item or ``ped`` per agent.

        Returns:
            None.
        """
        super().__init__(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            pred_len=pred_len,
            decoder_hidden_dim=decoder_hidden_dim,
            noise_dim=noise_dim,
            noise_type=noise_type,
            noise_mix_type=noise_mix_type,
        )
        self.decoder = DirectMLPDecoder(
            input_dim=self.decoder_hidden_dim,
            feature_dim=self.decoder_hidden_dim,
            pred_len=self.pred_len,
            num_modes=1,
            hidden_dim=self.decoder_hidden_dim,
            num_layers=1,
            dropout=0.0,
        )
        self.decoder_activation = nn.ReLU()

    def forward(
        self,
        inputs,
        trajectory_embedding,
        user_noise=None,
    ):
        """Generate one complete future without recurrent feedback.

        Args:
            inputs: Model inputs containing displacement histories and masks.
            trajectory_embedding: Encoded histories shaped ``[B,N,D]``.
            user_noise: Optional deterministic latent noise.

        Returns:
            Future displacements shaped ``[B,N,pred_len,2]``.
        """
        _, agent_mask, conditioned_state = self._condition(
            inputs,
            trajectory_embedding,
            user_noise,
        )
        features = self.decoder_activation(self.decoder(conditioned_state)).squeeze(-3)
        displacements = self.prediction_head(features)
        return torch.where(
            agent_mask.unsqueeze(-1).unsqueeze(-1),
            displacements,
            torch.zeros_like(displacements),
        )
