#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Track-level conditional variational trajectory predictor."""

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import LSTMTrajectoryEncoder, MLPDecoder
from utils.neural import build_mlp


class CVAE(BaseModel):
    """Learn a conditional latent distribution over future trajectories.

    A registered trajectory encoder produces a condition from the observed
    trajectory. The learned prior ``p(z | past)`` is available during training
    and inference. During training, a future encoder also constructs the
    posterior ``q(z | past, future)`` used for reconstruction and KL loss.
    The sampled latent and condition are decoded into the complete future in
    one MLP pass.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        future_embedding_dim,
        hidden_dim,
        future_num_layers,
        dropout,
        latent_dim,
        num_samples,
        gmm_num_modes,
        min_latent_log_variance,
        max_latent_log_variance,
        decoder_hidden_dim,
        decoder_num_layers,
        preprocessor,
        postprocessor,
    ):
        """Initialize the observed, future, latent, and decoder modules."""
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.future_embedding_dim = int(future_embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.future_num_layers = int(future_num_layers)
        self.dropout = float(dropout)
        self.latent_dim = int(latent_dim)
        self.num_samples = int(num_samples)
        self.gmm_num_modes = int(gmm_num_modes)
        self.min_latent_log_variance = float(min_latent_log_variance)
        self.max_latent_log_variance = float(max_latent_log_variance)
        self.trajectory_level_head = bool(
            getattr(self.prediction_head, "trajectory_level", False)
        )
        self._validate_parameters()

        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.motion_projection = (
            nn.Identity()
            if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )
        self.future_encoder = LSTMTrajectoryEncoder(
            input_dim=self.input_dim,
            input_embedding_dim=self.future_embedding_dim,
            embedding_dim=self.hidden_dim,
            num_layers=self.future_num_layers,
            dropout=self.dropout,
            input_activation="relu",
        )
        self.prior_projection = nn.Linear(
            self.hidden_dim,
            2 * self.latent_dim,
        )
        self.posterior_projection = nn.Linear(
            2 * self.hidden_dim,
            2 * self.latent_dim,
        )
        decoder_input_dim = self.hidden_dim + self.latent_dim
        if self.trajectory_level_head:
            self.decoder = build_mlp(
                input_dim=decoder_input_dim,
                output_dim=self.hidden_dim,
                hidden_dim=decoder_hidden_dim,
                num_layers=decoder_num_layers,
                dropout=self.dropout,
            )
        else:
            self.decoder = MLPDecoder(
                input_dim=decoder_input_dim,
                feature_dim=self.hidden_dim,
                pred_len=self.pred_len,
                num_modes=1,
                hidden_dim=decoder_hidden_dim,
                num_layers=decoder_num_layers,
                dropout=self.dropout,
            )

    @property
    def num_modes(self):
        """Expose latent sample count through the public prediction API name."""
        return self.num_samples

    @num_modes.setter
    def num_modes(self, value):
        """Set the number of Monte Carlo samples returned during inference."""
        value = int(value)
        if value <= 0:
            raise ValueError("num_modes must be positive.")
        self.num_samples = value

    def set_num_modes(self, num_modes):
        """Support runtime mode-count selection used by evaluation."""
        self.num_modes = num_modes

    def _validate_parameters(self):
        """Validate the CVAE architecture and composed components."""
        if self.prediction_head is None:
            raise ValueError("CVAE requires a prediction_head.")
        if self.trajectory_level_head:
            if self.input_dim != 2:
                raise ValueError("GMM head requires CVAE input_dim=2.")
            if int(self.prediction_head.pred_len) != self.pred_len:
                raise ValueError("GMM head pred_len must match CVAE pred_len.")
            if int(self.prediction_head.num_modes) != self.gmm_num_modes:
                raise ValueError(
                    "GMM head num_modes must match CVAE gmm_num_modes."
                )
        else:
            if not callable(getattr(self.prediction_head, "position", None)):
                raise TypeError("CVAE prediction_head must expose position().")
            if not callable(getattr(self.prediction_head, "covariance", None)):
                raise TypeError("CVAE prediction_head must expose covariance().")
        if self.trajectory_encoder is None:
            raise ValueError("CVAE requires a trajectory_encoder.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("CVAE requires trajectory pre- and postprocessors.")
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least two.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.input_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if self.future_embedding_dim <= 0 or self.future_num_layers <= 0:
            raise ValueError(
                "future_embedding_dim and future_num_layers must be positive."
            )
        if (
            self.latent_dim <= 0
            or self.num_samples <= 0
            or self.gmm_num_modes <= 0
        ):
            raise ValueError(
                "latent_dim, num_samples, and gmm_num_modes must be positive."
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.min_latent_log_variance > self.max_latent_log_variance:
            raise ValueError(
                "min_latent_log_variance must not exceed "
                "max_latent_log_variance."
            )
        if int(self.trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError("trajectory_encoder.input_dim must match input_dim.")
        encoder_obs_len = getattr(self.trajectory_encoder, "obs_len", None)
        expected_obs_len = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        if (
            encoder_obs_len is not None
            and int(encoder_obs_len) != expected_obs_len
        ):
            raise ValueError(
                "trajectory_encoder.obs_len does not match preprocessing."
            )

    def prepare_batch(self, samples):
        """Convert public inputs into a raw track-layout batch."""
        if isinstance(samples, dict):
            if samples.get("layout") == "track":
                return samples
            objects = samples.get("objects")
            if not isinstance(objects, (list, tuple)):
                raise TypeError("A dataset sample must contain an objects list.")
            objects = [
                obj
                for obj in objects
                if "use_as_past" not in obj or bool(obj["use_as_past"])
            ]
            if not objects:
                raise ValueError("The dataset sample contains no usable objects.")
            return {"layout": "track", "objects": objects}

        if torch.is_tensor(samples):
            if samples.dim() == 2:
                trajectories = [samples]
            elif samples.dim() == 3:
                trajectories = list(samples)
            else:
                raise ValueError(
                    "Trajectory tensors must have shape [T,D] or [N,T,D]."
                )
        elif isinstance(samples, (list, tuple)):
            if not samples:
                raise ValueError("Prediction received no trajectories.")
            first = torch.as_tensor(samples[0])
            trajectories = [samples] if first.dim() == 1 else list(samples)
        else:
            raise TypeError(
                "CVAE prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError(
                    f"Each trajectory must have shape [T,{self.input_dim}]."
                )
            objects.append({
                "track_id": None,
                "use_as_past": True,
                "past_traj": trajectory.tolist(),
                "current_state": None,
                "future_traj": None,
            })
        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Extract only tensors needed by the track-level CVAE."""
        if not isinstance(batch, dict):
            raise TypeError("CVAE.preprocess expects a batch dictionary.")
        if batch.get("layout") != "track":
            raise ValueError("CVAE expects the track dataloader layout.")

        observations = []
        observation_masks = []
        futures = []
        future_masks = []
        anchors = []
        track_ids = []
        for obj in batch.get("objects", []):
            if "use_as_past" in obj and not bool(obj["use_as_past"]):
                continue
            processed = self.preprocessor.process(
                past_traj=obj.get("past_traj", []),
                current_state=obj.get("current_state"),
                future_traj=obj.get("future_traj"),
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if processed is None:
                continue

            observation = processed[self.preprocessor.observation_field]
            observation_mask = processed["obs_mask"]
            if observation.size(0) != observation_mask.size(0):
                observation_mask = observation_mask[1:] & observation_mask[:-1]
            observations.append(observation)
            observation_masks.append(observation_mask)
            anchors.append(processed["last_position"])

            target_field = self.preprocessor.target_field
            if target_field in processed:
                futures.append(processed[target_field])
                future_masks.append(processed["future_mask"])
            else:
                futures.append(torch.zeros(self.pred_len, self.input_dim))
                future_masks.append(
                    torch.zeros(self.pred_len, dtype=torch.bool)
                )
            track_ids.append(obj.get("track_id"))

        if not observations:
            raise ValueError("CVAE received no usable trajectories.")
        future = torch.stack(futures)
        future_mask = torch.stack(future_masks)
        model_input = {
            "observation": torch.stack(observations),
            "observation_mask": torch.stack(observation_masks),
            "last_position": torch.stack(anchors),
        }
        if future_mask.any():
            model_input["future"] = future
            model_input["future_mask"] = future_mask
        return {
            "input": model_input,
            "output": {
                "target": future,
                "mask": future_mask,
            },
            "metadata": {"track_ids": track_ids},
        }

    def _encode_motion(self, observation, observation_mask):
        """Encode observed trajectories into conditioning features."""
        encoded = self.trajectory_encoder(
            observation.unsqueeze(0),
            observation_mask.unsqueeze(0),
        ).squeeze(0)
        return self.motion_projection(encoded)

    def _encode_future(self, future, future_mask):
        """Encode future targets for the training posterior."""
        return self.future_encoder(
            future.unsqueeze(0),
            future_mask.unsqueeze(0),
        ).squeeze(0)

    def _project_latent_distribution(self, projection, features):
        """Project features into diagonal-Gaussian latent parameters."""
        mean, log_variance = projection(features).chunk(2, dim=-1)
        return mean, log_variance.clamp(
            self.min_latent_log_variance,
            self.max_latent_log_variance,
        )

    @staticmethod
    def _sample_latent(mean, log_variance):
        """Draw a differentiable diagonal-Gaussian latent sample."""
        return mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)

    def _latent_distributions(self, condition, future=None, future_mask=None):
        """Compute the learned prior and optional future-informed posterior."""
        prior_mean, prior_log_variance = self._project_latent_distribution(
            self.prior_projection,
            condition,
        )
        if future is None:
            return prior_mean, prior_log_variance, None, None
        future_feature = self._encode_future(future, future_mask)
        posterior_mean, posterior_log_variance = (
            self._project_latent_distribution(
                self.posterior_projection,
                torch.cat([condition, future_feature], dim=-1),
            )
        )
        return (
            prior_mean,
            prior_log_variance,
            posterior_mean,
            posterior_log_variance,
        )

    def _decode(self, condition, latent):
        """Decode one complete future per condition-latent pair."""
        features = self.decoder(torch.cat([condition, latent], dim=-1))
        if not self.trajectory_level_head:
            features = features.squeeze(-3)
        return self.prediction_head(features)

    def forward(self, inputs):
        """Reconstruct futures and return loss-facing latent parameters."""
        if not isinstance(inputs, dict):
            raise TypeError("CVAE.forward expects an input dictionary.")
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"].to(dtype=torch.bool)
        if observation.dim() != 3 or observation.size(-1) != self.input_dim:
            raise ValueError("observation must have shape [N,T,input_dim].")
        if observation_mask.shape != observation.shape[:-1]:
            raise ValueError("observation_mask must align with observation.")

        condition = self._encode_motion(observation, observation_mask)
        future = inputs.get("future")
        future_mask = inputs.get("future_mask")
        distributions = self._latent_distributions(
            condition,
            future,
            future_mask,
        )
        (
            prior_mean,
            prior_log_variance,
            posterior_mean,
            posterior_log_variance,
        ) = distributions

        if posterior_mean is None:
            latent = prior_mean
            latent_mask = torch.ones(
                prior_mean.shape[0],
                dtype=torch.bool,
                device=prior_mean.device,
            )
        else:
            latent_mask = future_mask.to(
                device=prior_mean.device,
                dtype=torch.bool,
            ).any(dim=-1)
            posterior_latent = (
                self._sample_latent(
                    posterior_mean,
                    posterior_log_variance,
                )
                if self.training
                else posterior_mean
            )
            latent = torch.where(
                latent_mask.unsqueeze(-1),
                posterior_latent,
                prior_mean,
            )

        reconstruction = self._decode(condition, latent)
        return {
            "reconstruction": reconstruction,
            "latent": {
                "prior_mean": prior_mean[latent_mask],
                "prior_log_variance": prior_log_variance[latent_mask],
                "posterior_mean": (
                    None
                    if posterior_mean is None
                    else posterior_mean[latent_mask]
                ),
                "posterior_log_variance": (
                    None
                    if posterior_log_variance is None
                    else posterior_log_variance[latent_mask]
                ),
            },
        }

    def _sample_prior(self, prior_mean, prior_log_variance):
        """Return the prior mean followed by independent prior samples."""
        mean = prior_mean.unsqueeze(1)
        if self.num_samples == 1:
            return mean
        samples = self._sample_latent(
            prior_mean.unsqueeze(1).expand(-1, self.num_samples - 1, -1),
            prior_log_variance.unsqueeze(1).expand(
                -1,
                self.num_samples - 1,
                -1,
            ),
        )
        return torch.cat([mean, samples], dim=1)

    def _decode_prior_samples(self, condition, latent_samples):
        """Decode every prior sample for every input trajectory."""
        conditions = condition.unsqueeze(1).expand(
            -1,
            self.num_samples,
            -1,
        )
        return self._decode(conditions, latent_samples)

    def _prediction_from_raw(self, raw, probabilities):
        """Convert head output into the unified prediction dictionary."""
        if self.trajectory_level_head:
            return {
                "trajectories": raw["mode_means"],
                "probabilities": raw["mode_probabilities"],
                "covariances": raw["mode_covariances"],
            }
        return {
            "trajectories": self.prediction_head.position(raw),
            "probabilities": probabilities,
            "covariances": self.prediction_head.covariance(raw),
        }

    def _prediction_from_prior_raw(self, raw):
        """Marginalize sampled prior latents into prediction modes."""
        if not self.trajectory_level_head:
            probabilities = (
                None
                if self.num_samples == 1
                else torch.full(
                    raw.shape[:2],
                    1.0 / self.num_samples,
                    device=raw.device,
                    dtype=raw.dtype,
                )
            )
            return self._prediction_from_raw(raw, probabilities)

        means = raw["mode_means"]
        covariances = raw["mode_covariances"]
        probabilities = raw["mode_probabilities"] / self.num_samples
        batch_size = means.size(0)
        total_modes = self.num_samples * self.gmm_num_modes
        return {
            "trajectories": means.reshape(
                batch_size,
                total_modes,
                self.pred_len,
                self.input_dim,
            ),
            "probabilities": probabilities.reshape(batch_size, total_modes),
            "covariances": covariances.reshape(
                batch_size,
                total_modes,
                self.pred_len,
                self.input_dim,
                self.input_dim,
            ),
        }

    def postprocess(self, raw_output, model_input):
        """Convert reconstructed outputs into absolute distributions."""
        raw = (
            raw_output["reconstruction"]
            if isinstance(raw_output, dict)
            else raw_output
        )
        prediction = self._prediction_from_raw(
            raw if self.trajectory_level_head else raw.unsqueeze(-3),
            probabilities=None,
        )
        return self.postprocessor.process(
            prediction,
            model_input["last_position"],
        )

    @torch.no_grad()
    def predict(self, samples):
        """Predict prior-sampled futures from public trajectory inputs."""
        batch = self.prepare_batch(samples)
        prepared = self.preprocess(batch)
        device = next(self.parameters()).device
        inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in prepared["input"].items()
            if key not in {"future", "future_mask"}
        }

        was_training = self.training
        self.eval()
        try:
            condition = self._encode_motion(
                inputs["observation"],
                inputs["observation_mask"],
            )
            prior_mean, prior_log_variance, _, _ = (
                self._latent_distributions(condition)
            )
            raw = self._decode_prior_samples(
                condition,
                self._sample_prior(prior_mean, prior_log_variance),
            )
            prediction = self.postprocessor.process(
                self._prediction_from_prior_raw(raw),
                inputs["last_position"],
            )
            prediction["track_ids"] = prepared["metadata"]["track_ids"]
            return prediction
        finally:
            self.train(was_training)
