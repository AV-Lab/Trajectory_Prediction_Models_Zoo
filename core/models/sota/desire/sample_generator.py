#!/usr/bin/env python3
"""CVAE sample-generation components used by DESIRE."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class TemporalConvGRUEncoder(nn.Module):
    """Encode trajectories with a temporal convolution followed by a GRU.

    Valid sequence values are compacted before convolution so left-padded
    observations and right-padded futures follow the same recurrent contract.
    Separate instances are used for past and future trajectories.
    """

    def __init__(self, input_dim, convolution_dim, kernel_size, hidden_dim):
        """Initialize the temporal convolution and recurrent encoder.

        Args:
            input_dim: Coordinate dimension of each trajectory point.
            convolution_dim: Temporal-convolution output width.
            kernel_size: Number of adjacent points in each temporal window.
            hidden_dim: Final GRU representation width.

        Returns:
            None.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.convolution_dim = int(convolution_dim)
        self.kernel_size = int(kernel_size)
        self.hidden_dim = int(hidden_dim)
        self._validate_parameters()
        self.temporal_convolution = nn.Conv1d(
            self.input_dim,
            self.convolution_dim,
            kernel_size=self.kernel_size,
        )
        self.encoder = nn.GRU(
            self.convolution_dim,
            self.hidden_dim,
            batch_first=True,
        )

    def _validate_parameters(self):
        """Validate configured encoder dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if min(
            self.input_dim,
            self.convolution_dim,
            self.kernel_size,
            self.hidden_dim,
        ) <= 0:
            raise ValueError("DESIRE encoder dimensions must be positive.")

    def forward(self, sequence, mask):
        """Encode every valid agent sequence independently.

        Args:
            sequence: Trajectories shaped ``[B,N,T,input_dim]``.
            mask: Valid trajectory points shaped ``[B,N,T]``.

        Returns:
            Encodings shaped ``[B,N,hidden_dim]``. Rows shorter than the
            temporal kernel are returned as zeros.
        """
        if sequence.dim() != 4 or sequence.size(-1) != self.input_dim:
            raise ValueError(
                "DESIRE encoder sequence must have shape [B,N,T,input_dim]."
            )
        if mask.shape != sequence.shape[:3]:
            raise ValueError("DESIRE encoder mask must have shape [B,N,T].")
        mask = mask.to(device=sequence.device, dtype=torch.bool)
        batch_size, num_agents, steps = sequence.shape[:3]
        flat_sequence = sequence.reshape(-1, steps, self.input_dim)
        flat_mask = mask.reshape(-1, steps)
        lengths = flat_mask.sum(dim=-1)
        valid = lengths >= self.kernel_size
        encoded = sequence.new_zeros(flat_sequence.size(0), self.hidden_dim)
        if not valid.any():
            return encoded.view(batch_size, num_agents, self.hidden_dim)

        indices = valid.nonzero(as_tuple=False).squeeze(-1)
        selected_lengths = lengths[indices]
        max_length = int(selected_lengths.max().item())
        compact = sequence.new_zeros(
            indices.numel(), max_length, self.input_dim
        )
        for destination, source in enumerate(indices.tolist()):
            values = flat_sequence[source][flat_mask[source]]
            compact[destination, : values.size(0)] = values

        features = torch.relu(
            self.temporal_convolution(compact.transpose(1, 2))
        ).transpose(1, 2)
        feature_lengths = selected_lengths - self.kernel_size + 1
        packed = pack_padded_sequence(
            features,
            feature_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        encoded = encoded.index_copy(0, indices, hidden[-1])
        return encoded.view(batch_size, num_agents, self.hidden_dim)


class GuidedLatentMask(nn.Module):
    """Apply DESIRE's latent-conditioned soft mask to past encodings."""

    def __init__(self, latent_dim, hidden_dim):
        """Initialize the latent-to-mask projection.

        Args:
            latent_dim: Latent Gaussian dimension.
            hidden_dim: Past-encoding and mask width.

        Returns:
            None.
        """
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        if self.latent_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("DESIRE guided-mask dimensions must be positive.")
        self.projection = nn.Linear(self.latent_dim, self.hidden_dim)

    def forward(self, past_encoding, latent):
        """Mask a past encoding independently for every latent sample.

        Args:
            past_encoding: Past features shaped ``[B,N,H]``.
            latent: Latent samples shaped ``[B,N,K,Z]``.

        Returns:
            Guided features shaped ``[B,N,K,H]``.
        """
        if past_encoding.shape[:2] != latent.shape[:2]:
            raise ValueError("DESIRE past and latent agent axes must match.")
        if past_encoding.size(-1) != self.hidden_dim:
            raise ValueError("DESIRE past encoding has the wrong width.")
        if latent.size(-1) != self.latent_dim:
            raise ValueError("DESIRE latent sample has the wrong width.")
        beta = torch.softmax(self.projection(latent), dim=-1)
        return past_encoding.unsqueeze(2) * beta


class AutoregressiveGRUSampleDecoder(nn.Module):
    """Decode guided DESIRE features into relative-position trajectories."""

    def __init__(
        self,
        prediction_head,
        input_dim,
        input_embedding_dim,
        hidden_dim,
        pred_len,
    ):
        """Initialize the autoregressive GRU decoder.

        Args:
            prediction_head: Point projection from decoder hidden features.
            input_dim: Coordinate dimension of decoder feedback.
            input_embedding_dim: Embedded feedback width.
            hidden_dim: GRU hidden width.
            pred_len: Number of future positions to generate.

        Returns:
            None.
        """
        super().__init__()
        self.prediction_head = prediction_head
        self.input_dim = int(input_dim)
        self.input_embedding_dim = int(input_embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.pred_len = int(pred_len)
        self._validate_parameters()
        self.input_embedding = nn.Linear(
            self.input_dim, self.input_embedding_dim
        )
        self.decoder = nn.GRUCell(self.input_embedding_dim, self.hidden_dim)

    def _validate_parameters(self):
        """Validate decoder dimensions and point-head compatibility.

        Args:
            None.

        Returns:
            None.
        """
        if min(
            self.input_dim,
            self.input_embedding_dim,
            self.hidden_dim,
            self.pred_len,
        ) <= 0:
            raise ValueError("DESIRE decoder dimensions must be positive.")
        if self.prediction_head is None or self.prediction_head.output_dim != 2:
            raise ValueError("DESIRE requires a point prediction head.")
        if int(self.prediction_head.input_dim) != self.hidden_dim:
            raise ValueError("DESIRE point head must consume decoder hidden_dim.")

    def forward(self, guided_encoding, initial_position, agent_mask):
        """Autoregressively generate every candidate trajectory.

        Args:
            guided_encoding: Initial hidden states ``[B,N,K,H]``.
            initial_position: Last relative observation ``[B,N,2]``.
            agent_mask: Valid-agent mask ``[B,N]``.

        Returns:
            Relative positions shaped ``[B,N,K,pred_len,2]``.
        """
        batch_size, num_agents, num_samples = guided_encoding.shape[:3]
        hidden = guided_encoding.reshape(-1, self.hidden_dim)
        position = initial_position.unsqueeze(2).expand(
            -1, -1, num_samples, -1
        ).reshape(-1, self.input_dim)
        valid = agent_mask.unsqueeze(-1).expand(
            -1, -1, num_samples
        ).reshape(-1, 1)
        outputs = []
        for _ in range(self.pred_len):
            updated = self.decoder(
                torch.relu(self.input_embedding(position)), hidden
            )
            hidden = torch.where(valid, updated, hidden)
            raw = self.prediction_head(hidden)
            position = torch.where(valid, raw, torch.zeros_like(raw))
            outputs.append(position)
        trajectory = torch.stack(outputs, dim=1)
        return trajectory.view(
            batch_size,
            num_agents,
            num_samples,
            self.pred_len,
            self.input_dim,
        )


class DESIRESampleGenerator(nn.Module):
    """Generate DESIRE candidates from posterior or standard-normal prior."""

    def __init__(
        self,
        prediction_head,
        input_dim,
        temporal_convolution_dim,
        temporal_kernel_size,
        hidden_dim,
        latent_hidden_dim,
        latent_dim,
        decoder_input_dim,
        pred_len,
        min_latent_log_variance,
        max_latent_log_variance,
    ):
        """Initialize independent encoders, latent network, mask, and decoder.

        Args:
            prediction_head: Point head used by Decoder1.
            input_dim: Coordinate dimension.
            temporal_convolution_dim: Temporal-convolution feature width.
            temporal_kernel_size: Adjacent points per convolution window.
            hidden_dim: Past/future encoder and decoder hidden width.
            latent_hidden_dim: Posterior hidden-layer width.
            latent_dim: Gaussian latent dimension.
            decoder_input_dim: Decoder feedback-embedding width.
            pred_len: Number of future positions.
            min_latent_log_variance: Posterior log-variance lower clamp.
            max_latent_log_variance: Posterior log-variance upper clamp.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_hidden_dim = int(latent_hidden_dim)
        self.latent_dim = int(latent_dim)
        self.min_latent_log_variance = float(min_latent_log_variance)
        self.max_latent_log_variance = float(max_latent_log_variance)
        self._validate_parameters()
        encoder_args = (
            input_dim,
            temporal_convolution_dim,
            temporal_kernel_size,
            hidden_dim,
        )
        self.past_encoder = TemporalConvGRUEncoder(*encoder_args)
        self.future_encoder = TemporalConvGRUEncoder(*encoder_args)
        self.posterior_hidden = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.latent_hidden_dim),
            nn.ReLU(),
        )
        self.posterior_mean = nn.Linear(
            self.latent_hidden_dim, self.latent_dim
        )
        self.posterior_log_variance = nn.Linear(
            self.latent_hidden_dim, self.latent_dim
        )
        self.guided_mask = GuidedLatentMask(self.latent_dim, self.hidden_dim)
        self.decoder = AutoregressiveGRUSampleDecoder(
            prediction_head=prediction_head,
            input_dim=input_dim,
            input_embedding_dim=decoder_input_dim,
            hidden_dim=hidden_dim,
            pred_len=pred_len,
        )

    def _validate_parameters(self):
        """Validate latent dimensions and variance bounds.

        Args:
            None.

        Returns:
            None.
        """
        if min(self.hidden_dim, self.latent_hidden_dim, self.latent_dim) <= 0:
            raise ValueError("DESIRE latent dimensions must be positive.")
        if self.min_latent_log_variance > self.max_latent_log_variance:
            raise ValueError(
                "min_latent_log_variance must not exceed max_latent_log_variance."
            )

    def forward(
        self,
        obs_traj,
        obs_mask,
        agent_mask,
        num_samples,
        future_traj=None,
        future_mask=None,
        use_posterior=False,
    ):
        """Encode motion and generate independent samples for every agent.

        Args:
            obs_traj: Relative observations ``[B,N,To,2]``.
            obs_mask: Observation validity ``[B,N,To]``.
            agent_mask: Valid agents ``[B,N]``.
            num_samples: Number of candidates K.
            future_traj: Optional relative ground-truth future ``[B,N,Tf,2]``.
            future_mask: Optional future validity ``[B,N,Tf]``.
            use_posterior: Whether to condition latent sampling on the future.

        Returns:
            Dictionary containing candidate trajectories, past encodings, and
            posterior/prior Gaussian parameters.
        """
        num_samples = int(num_samples)
        if num_samples <= 0:
            raise ValueError("DESIRE num_samples must be positive.")
        past = self.past_encoder(obs_traj, obs_mask)
        prior_mean = past.new_zeros(*past.shape[:2], self.latent_dim)
        prior_log_variance = torch.zeros_like(prior_mean)
        posterior_mean = None
        posterior_log_variance = None
        sampling_mean = prior_mean
        sampling_log_variance = prior_log_variance
        if use_posterior:
            if future_traj is None or future_mask is None:
                raise ValueError("DESIRE posterior sampling requires future data.")
            future = self.future_encoder(future_traj, future_mask)
            posterior = self.posterior_hidden(torch.cat([past, future], dim=-1))
            posterior_mean = self.posterior_mean(posterior)
            posterior_log_variance = self.posterior_log_variance(
                posterior
            ).clamp(
                min=self.min_latent_log_variance,
                max=self.max_latent_log_variance,
            )
            posterior_valid = future_mask.any(dim=-1) & agent_mask
            sampling_mean = torch.where(
                posterior_valid.unsqueeze(-1), posterior_mean, prior_mean
            )
            sampling_log_variance = torch.where(
                posterior_valid.unsqueeze(-1),
                posterior_log_variance,
                prior_log_variance,
            )

        epsilon = torch.randn(
            *sampling_mean.shape[:2],
            num_samples,
            self.latent_dim,
            dtype=sampling_mean.dtype,
            device=sampling_mean.device,
        )
        latent = sampling_mean.unsqueeze(2) + torch.exp(
            0.5 * sampling_log_variance
        ).unsqueeze(2) * epsilon
        guided = self.guided_mask(past, latent)
        samples = self.decoder(
            guided,
            obs_traj[..., -1, :],
            agent_mask,
        )
        return {
            "samples": samples,
            "past_encoding": past,
            "latent": {
                "posterior_mean": posterior_mean,
                "posterior_log_variance": posterior_log_variance,
                "prior_mean": prior_mean,
                "prior_log_variance": prior_log_variance,
            },
        }
