#!/usr/bin/env python3
"""MATF-GAN trajectory generator."""

import torch
import torch.nn as nn


class MATFGenerator(nn.Module):
    """Encode, spatially fuse, and autoregressively decode joint futures."""

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        map_encoder,
        fusion_encoder,
        pred_len,
        decoder_hidden_dim,
        noise_dim,
    ):
        """Initialize MATF generator components.

        Args:
            prediction_head: Point displacement projection.
            trajectory_encoder: Shared per-agent observed-history encoder.
            map_encoder: Optional global semantic-raster encoder.
            fusion_encoder: Multi-agent tensor fusion encoder.
            pred_len: Prediction horizon.
            decoder_hidden_dim: Autoregressive LSTM hidden width.
            noise_dim: Scene-global Gaussian latent width.

        Returns:
            None.
        """
        super().__init__()
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.map_encoder = map_encoder
        self.fusion_encoder = fusion_encoder
        self.pred_len = int(pred_len)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.noise_dim = int(noise_dim)
        self._validate_parameters()
        self.displacement_embedding = nn.Linear(2, self.decoder_hidden_dim)
        self.decoder = nn.LSTM(
            input_size=self.decoder_hidden_dim,
            hidden_size=self.decoder_hidden_dim,
            num_layers=1,
            batch_first=True,
        )

    def _validate_parameters(self):
        """Validate generator components and dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None or self.prediction_head.output_dim != 2:
            raise ValueError("MATF-GAN requires the point prediction head.")
        if self.trajectory_encoder is None or self.fusion_encoder is None:
            raise ValueError("MATF-GAN requires trajectory and fusion encoders.")
        if self.trajectory_encoder.embedding_dim != self.fusion_encoder.agent_dim:
            raise ValueError(
                "Trajectory and MATF fusion embedding dimensions must match."
            )
        expected_map_dim = (
            0 if self.map_encoder is None else self.map_encoder.embedding_dim
        )
        if expected_map_dim != self.fusion_encoder.map_dim:
            raise ValueError("MATF fusion map_dim does not match map encoder.")
        if self.pred_len <= 0 or self.decoder_hidden_dim <= 0:
            raise ValueError("Prediction and decoder dimensions must be positive.")
        if self.noise_dim <= 0:
            raise ValueError("noise_dim must be positive.")
        expected_hidden_dim = self.fusion_encoder.embedding_dim + self.noise_dim
        if self.decoder_hidden_dim != expected_hidden_dim:
            raise ValueError(
                "decoder_hidden_dim must equal MATF embedding_dim + noise_dim "
                f"({expected_hidden_dim})."
            )

    def _noise(self, embedding, sample_noise, user_noise):
        """Create one coherent scene-global latent for every agent.

        Args:
            embedding: Fused agent vectors ``[B,N,D]``.
            sample_noise: Whether to sample Gaussian noise or use zeros.
            user_noise: Optional explicit noise ``[B,1,Z]`` or ``[B,N,Z]``.

        Returns:
            Noise expanded to ``[B,N,Z]``.
        """
        batch_size, num_agents = embedding.shape[:2]
        if user_noise is not None:
            noise = torch.as_tensor(
                user_noise,
                dtype=embedding.dtype,
                device=embedding.device,
            )
            if tuple(noise.shape) not in {
                (batch_size, 1, self.noise_dim),
                (batch_size, num_agents, self.noise_dim),
            }:
                raise ValueError("user_noise must have shape [B,1,Z] or [B,N,Z].")
        elif sample_noise:
            noise = embedding.new_empty(batch_size, 1, self.noise_dim).normal_()
        else:
            noise = embedding.new_zeros(batch_size, 1, self.noise_dim)
        if noise.size(1) == 1:
            noise = noise.expand(batch_size, num_agents, self.noise_dim)
        return noise

    def encode_context(self, inputs, trajectory):
        """Encode optional map context and run MATF spatial fusion.

        Args:
            inputs: Model inputs containing spatial and optional map features.
            trajectory: Per-agent trajectory embeddings ``[B,N,D]``.

        Returns:
            Fused per-agent vectors ``[B,N,D]``.
        """
        map_features = None
        if self.map_encoder is not None:
            features = inputs["map_features"]
            map_features = self.map_encoder(features["raster"], features["map_mask"])
        spatial = inputs["spatial_features"]
        return self.fusion_encoder(
            trajectory,
            spatial["cell_index"],
            spatial["cell_mask"],
            map_features,
        )

    def forward(self, inputs, sample_noise=False, user_noise=None):
        """Generate one autoregressive joint displacement future.

        Args:
            inputs: Preprocessed MATF model inputs.
            sample_noise: Whether to sample a Gaussian scene latent.
            user_noise: Optional explicit latent tensor.

        Returns:
            Future displacements shaped ``[B,N,T,2]``.
        """
        obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
        displacement_mask = torch.cat(
            [
                obs_mask[..., :1],
                obs_mask[..., 1:] & obs_mask[..., :-1],
            ],
            dim=-1,
        )
        trajectory = self.trajectory_encoder(inputs["obs_disp"], displacement_mask)
        fused = self.encode_context(inputs, trajectory)
        noise = self._noise(fused, sample_noise, user_noise)
        condition = torch.cat([fused, noise], dim=-1)
        batch_size, num_agents = condition.shape[:2]
        hidden = condition.reshape(1, batch_size * num_agents, -1)
        cell = torch.zeros_like(hidden)
        agent_mask = inputs["agent_mask"] & inputs["spatial_features"]["cell_mask"]
        flat_mask = agent_mask.reshape(-1, 1)
        decoder_input = inputs["obs_disp"][:, :, -1].reshape(-1, 2)
        predictions = []
        for _ in range(self.pred_len):
            embedded = self.displacement_embedding(decoder_input).unsqueeze(1)
            features, (updated_hidden, updated_cell) = self.decoder(
                embedded, (hidden, cell)
            )
            state_mask = flat_mask.unsqueeze(0)
            hidden = torch.where(state_mask, updated_hidden, hidden)
            cell = torch.where(state_mask, updated_cell, cell)
            raw = self.prediction_head(features[:, 0])
            raw = torch.where(flat_mask, raw, torch.zeros_like(raw))
            predictions.append(raw)
            decoder_input = self.prediction_head.position(raw)
        return torch.stack(predictions, dim=1).reshape(
            batch_size, num_agents, self.pred_len, -1
        )
