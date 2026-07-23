#!/usr/bin/env python3

from abc import abstractmethod

import torch
import torch.nn as nn

from models.neural.lstm.lstm import _BaseTrajectoryLSTM, _make_mlp


class BaseCVAE(_BaseTrajectoryLSTM):
    """Shared conditional latent-variable encoder and prediction contract."""

    def __init__(
        self,
        *args,
        latent_dim=16,
        num_modes=6,
        min_latent_log_variance=-10.0,
        max_latent_log_variance=10.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.latent_dim = int(latent_dim)
        self.num_modes = int(num_modes)
        self.min_latent_log_variance = float(min_latent_log_variance)
        self.max_latent_log_variance = float(max_latent_log_variance)
        if self.latent_dim < 1 or self.num_modes < 1:
            raise ValueError("latent_dim and num_modes must be positive.")

        self.future_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.future_encoder = nn.LSTM(
            self.embedding_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.prior_projection = nn.Linear(self.hidden_dim, 2 * self.latent_dim)
        self.posterior_projection = nn.Linear(
            2 * self.hidden_dim, 2 * self.latent_dim
        )

    def preprocess(self, batch):
        model_batch = super().preprocess(batch)
        model_batch["input"]["future_disp"] = model_batch["output"]["future_disp"]
        model_batch["input"]["future_mask"] = model_batch["output"]["future_mask"]
        return model_batch

    def _distribution(self, projection, features):
        mean, log_variance = projection(features).chunk(2, dim=-1)
        return mean, log_variance.clamp(
            self.min_latent_log_variance,
            self.max_latent_log_variance,
        )

    @staticmethod
    def _sample(mean, log_variance):
        return mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)

    def _encode_condition(self, obs_input):
        hidden, _ = self._encode(obs_input)
        return hidden[-1]

    def _latent_parameters(self, condition, future_disp=None):
        prior_mean, prior_log_variance = self._distribution(
            self.prior_projection, condition
        )
        if future_disp is None:
            return prior_mean, prior_log_variance, None, None
        embedded = self.future_embedding(future_disp)
        _, (future_hidden, _) = self.future_encoder(embedded)
        posterior_mean, posterior_log_variance = self._distribution(
            self.posterior_projection,
            torch.cat([condition, future_hidden[-1]], dim=-1),
        )
        return (
            prior_mean,
            prior_log_variance,
            posterior_mean,
            posterior_log_variance,
        )

    def forward(self, inputs):
        obs_input, pred_len = self._read_inputs(inputs)
        if pred_len != self.pred_len:
            raise ValueError("CVAE pred_len must match its configured horizon.")
        condition = self._encode_condition(obs_input)
        latent = self._latent_parameters(condition, inputs.get("future_disp"))
        prior_mean, prior_log_variance, posterior_mean, posterior_log_variance = latent
        if posterior_mean is None:
            z = prior_mean
        elif self.training:
            z = self._sample(posterior_mean, posterior_log_variance)
        else:
            z = posterior_mean
        reconstruction = self._decode(
            condition, z, pred_len, obs_input[:, -1, :]
        )
        return {
            "reconstruction": reconstruction,
            "latent": {
                "prior_mean": prior_mean,
                "prior_log_variance": prior_log_variance,
                "posterior_mean": posterior_mean,
                "posterior_log_variance": posterior_log_variance,
            },
        }

    @torch.no_grad()
    def predict(self, samples):
        trajectories = self._normalize_prediction_samples(samples)
        processed_samples = []
        for index, trajectory in enumerate(trajectories):
            processed = self.preprocessor.process(
                past_traj=trajectory,
                current_state=None,
                future_traj=None,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                raise ValueError(
                    f"Prediction trajectory at index {index} needs at least two points."
                )
            processed_samples.append(processed)

        device = next(self.parameters()).device
        obs_input = torch.stack(
            [sample["obs_disp"] for sample in processed_samples]
        ).to(device)
        last_position = torch.stack(
            [sample["last_position"] for sample in processed_samples]
        ).to(device)
        condition = self._encode_condition(obs_input)
        prior_mean, prior_log_variance, _, _ = self._latent_parameters(condition)

        batch_size = condition.size(0)
        means = prior_mean.unsqueeze(1)
        if self.num_modes > 1:
            sampled = self._sample(
                prior_mean[:, None, :].expand(-1, self.num_modes - 1, -1),
                prior_log_variance[:, None, :].expand(-1, self.num_modes - 1, -1),
            )
            latents = torch.cat([means, sampled], dim=1)
        else:
            latents = means
        flat_condition = condition[:, None, :].expand(
            -1, self.num_modes, -1
        ).reshape(batch_size * self.num_modes, -1)
        flat_latents = latents.reshape(batch_size * self.num_modes, -1)
        flat_last_disp = obs_input[:, -1, :][:, None, :].expand(
            -1, self.num_modes, -1
        ).reshape(batch_size * self.num_modes, -1)
        raw = self._decode(
            flat_condition, flat_latents, self.pred_len, flat_last_disp
        ).reshape(batch_size, self.num_modes, self.pred_len, self.output_dim)
        absolute = self.postprocessor.process(raw, last_position)
        trajectories = absolute[..., :2]
        covariances = self._position_covariances(raw)
        probabilities = torch.full(
            (batch_size, self.num_modes),
            1.0 / self.num_modes,
            device=raw.device,
            dtype=raw.dtype,
        )
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": covariances,
        }

    def postprocess(self, raw_output, model_input):
        reconstruction = (
            raw_output["reconstruction"]
            if isinstance(raw_output, dict)
            else raw_output
        )
        return self.postprocessor.process(
            reconstruction, model_input["last_position"]
        )

    @staticmethod
    def _position_covariances(raw):
        if raw.size(-1) == 2:
            return None
        if raw.size(-1) == 4:
            variance = torch.exp(raw[..., 2:4].clamp(-20.0, 20.0))
            return torch.cumsum(torch.diag_embed(variance), dim=-3)
        scale_x = torch.exp(raw[..., 2].clamp(-20.0, 20.0))
        scale_y = torch.exp(raw[..., 3].clamp(-20.0, 20.0))
        rho = torch.tanh(raw[..., 4])
        covariance = torch.stack(
            [
                scale_x.square(),
                rho * scale_x * scale_y,
                rho * scale_x * scale_y,
                scale_y.square(),
            ],
            dim=-1,
        ).reshape(*raw.shape[:-1], 2, 2)
        return torch.cumsum(covariance, dim=-3)

    @abstractmethod
    def _decode(self, condition, latent, pred_len, last_displacement):
        raise NotImplementedError


class DirectCVAE(BaseCVAE):
    """CVAE with one direct decoder pass for the complete future."""

    def __init__(
        self,
        *args,
        decoder_hidden_dim=None,
        decoder_num_layers=2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.decoder = _make_mlp(
            self.hidden_dim + self.latent_dim,
            self.pred_len * self.hidden_dim,
            hidden_dim=decoder_hidden_dim or self.hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        features = self.decoder(torch.cat([condition, latent], dim=-1))
        features = features.view(condition.size(0), pred_len, self.hidden_dim)
        return self.prediction_head(features)


class AutoregressiveCVAE(BaseCVAE):
    """CVAE with a recurrent displacement decoder."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        decoder_state_dim = self.num_layers * self.hidden_dim
        self.hidden_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.cell_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.decoder_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.decoder = nn.LSTM(
            self.embedding_dim,
            self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        combined = torch.cat([condition, latent], dim=-1)
        batch_size = combined.size(0)
        hidden = self.hidden_projection(combined).view(
            batch_size, self.num_layers, self.hidden_dim
        ).transpose(0, 1).contiguous()
        cell = self.cell_projection(combined).view(
            batch_size, self.num_layers, self.hidden_dim
        ).transpose(0, 1).contiguous()
        decoder_input = last_displacement
        predictions = []
        for _ in range(pred_len):
            embedded = self.decoder_embedding(decoder_input).unsqueeze(1)
            feature, (hidden, cell) = self.decoder(embedded, (hidden, cell))
            raw = self.prediction_head(feature.squeeze(1))
            predictions.append(raw)
            decoder_input = self.prediction_head.position(raw)
        return torch.stack(predictions, dim=-2)
