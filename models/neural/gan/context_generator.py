#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scene-context generator for ContextGAN."""

import math

import torch
import torch.nn as nn

from models.components.trajectory import AutoregressiveLSTMDecoder, DirectMLPDecoder


class ContextGenerator(nn.Module):
    """Generate futures from motion, optional context, and latent noise."""

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        map_encoder,
        interaction_encoder,
        pred_len,
        decoder_hidden_dim,
        noise_dim,
        noise_type,
        noise_mix_type,
        autoregressive,
    ):
        """Initialize encoders, context fusion, noise, and decoder.

        Args:
            prediction_head: Point displacement projection.
            trajectory_encoder: Observed-history encoder.
            map_encoder: Optional map-token encoder.
            interaction_encoder: Optional per-agent interaction encoder.
            pred_len: Prediction horizon.
            decoder_hidden_dim: Decoder state dimension.
            noise_dim: Latent-noise dimension.
            noise_type: Gaussian or uniform noise.
            noise_mix_type: Scene-global or per-agent noise.
            autoregressive: Whether to recurrently decode the future.

        Returns:
            None.
        """
        super().__init__()
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.map_encoder = map_encoder
        self.interaction_encoder = interaction_encoder
        self.pred_len = int(pred_len)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.noise_dim = int(noise_dim)
        self.noise_type = str(noise_type)
        self.noise_mix_type = str(noise_mix_type)
        self.autoregressive = bool(autoregressive)
        self.motion_dim = int(self.trajectory_encoder.embedding_dim)
        self.map_dim = 0 if map_encoder is None else int(map_encoder.embedding_dim)
        self.interaction_dim = (
            0 if interaction_encoder is None else int(interaction_encoder.embedding_dim)
        )
        self._validate_parameters()
        self.map_query = (
            None if map_encoder is None else nn.Linear(self.motion_dim, self.map_dim)
        )
        self.map_key = (
            None if map_encoder is None else nn.Linear(self.map_dim + 2, self.map_dim)
        )
        context_dim = self.motion_dim + self.map_dim + self.interaction_dim
        self.context_projection = nn.Sequential(
            nn.Linear(context_dim, self.decoder_hidden_dim - self.noise_dim),
            nn.ReLU(),
        )
        if self.autoregressive:
            self.decoder = AutoregressiveLSTMDecoder(
                input_dim=2,
                input_embedding_dim=2,
                hidden_dim=self.decoder_hidden_dim,
                num_layers=1,
                dropout=0.0,
                embed_input=False,
            )
        else:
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

    def _validate_parameters(self):
        """Validate generator and component contracts.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None or int(self.prediction_head.output_dim) != 2:
            raise ValueError("ContextGAN generator requires the point head.")
        if self.trajectory_encoder is None:
            raise ValueError("ContextGAN requires a trajectory_encoder.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.noise_dim <= 0 or self.noise_dim >= self.decoder_hidden_dim:
            raise ValueError(
                "noise_dim must be positive and smaller than decoder_hidden_dim."
            )
        if self.noise_type not in {"gaussian", "uniform"}:
            raise ValueError("noise_type must be gaussian or uniform.")
        if self.noise_mix_type not in {"global", "ped"}:
            raise ValueError("noise_mix_type must be global or ped.")

    def _sample_noise(self, reference, agent_mask, user_noise):
        """Create or validate latent noise for one generated sample.

        Args:
            reference: Tensor providing device and dtype.
            agent_mask: Valid agents ``[B,N]``.
            user_noise: Optional deterministic latent tensor.

        Returns:
            Noise tensor ``[B,N,Z]``.
        """
        batch_size, num_agents = agent_mask.shape
        shape = (
            (batch_size, 1, self.noise_dim)
            if self.noise_mix_type == "global"
            else (batch_size, num_agents, self.noise_dim)
        )
        if user_noise is not None:
            noise = torch.as_tensor(
                user_noise, dtype=reference.dtype, device=reference.device
            )
            if tuple(noise.shape) != shape:
                raise ValueError(f"user_noise must have shape {shape}.")
        elif self.noise_type == "gaussian":
            noise = reference.new_empty(shape).normal_()
        else:
            noise = reference.new_empty(shape).uniform_(-1.0, 1.0)
        if self.noise_mix_type == "global":
            noise = noise.expand(batch_size, num_agents, self.noise_dim)
        return noise

    def _encode_map(self, motion, inputs):
        """Pool optional map tokens with motion-conditioned attention.

        Args:
            motion: Motion features ``[B,N,D]``.
            inputs: Model inputs containing optional map features.

        Returns:
            Map context ``[B,N,map_dim]`` or ``None``.
        """
        if self.map_encoder is None:
            return None
        tokens, map_mask, positions = self.map_encoder(**inputs["map_features"])
        map_mask = map_mask.to(dtype=torch.bool) & inputs["agent_mask"].unsqueeze(-1)
        query = self.map_query(motion).unsqueeze(-2)
        keys = self.map_key(torch.cat([tokens, positions.to(tokens.dtype)], dim=-1))
        scores = (query * keys).sum(-1) / math.sqrt(self.map_dim)
        scores = scores.masked_fill(~map_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * map_mask.to(scores.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.0)
        return torch.nan_to_num((weights.unsqueeze(-1) * tokens).sum(-2))

    def _encode_interaction(self, inputs):
        """Encode optional per-agent interaction features.

        Args:
            inputs: Model inputs containing optional interaction features.

        Returns:
            Interaction context or ``None``.
        """
        if self.interaction_encoder is None:
            return None
        return self.interaction_encoder(inputs["interaction_features"])

    def forward(self, inputs, user_noise=None):
        """Generate one future displacement trajectory per valid agent.

        Args:
            inputs: Preprocessed scene observations and optional context.
            user_noise: Optional deterministic latent noise.

        Returns:
            Displacements ``[B,N,pred_len,2]``.
        """
        obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
        step_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        motion = self.trajectory_encoder(inputs["obs_disp"], step_mask)
        features = [motion]
        map_context = self._encode_map(motion, inputs)
        interaction = self._encode_interaction(inputs)
        if map_context is not None:
            features.append(map_context)
        if interaction is not None:
            features.append(interaction)
        agent_mask = inputs["agent_mask"]
        context = self.context_projection(torch.cat(features, dim=-1))
        noise = self._sample_noise(inputs["obs_disp"], agent_mask, user_noise)
        state = torch.cat([context, noise], dim=-1)
        state = torch.where(agent_mask.unsqueeze(-1), state, torch.zeros_like(state))
        if self.autoregressive:
            return self.decoder(
                initial_input=inputs["obs_disp"][:, :, -1],
                initial_hidden=state.reshape(1, -1, self.decoder_hidden_dim),
                initial_cell=None,
                pred_len=self.pred_len,
                prediction_head=self.prediction_head,
                valid_mask=agent_mask,
            )
        decoded = self.decoder_activation(self.decoder(state)).squeeze(-3)
        raw = self.prediction_head(decoded)
        return torch.where(
            agent_mask.unsqueeze(-1).unsqueeze(-1), raw, torch.zeros_like(raw)
        )
