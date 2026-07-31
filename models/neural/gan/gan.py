#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct and autoregressive GANs for multimodal trajectory prediction.

Raw frame-to-frame displacements are supplied to a registered generator
trajectory encoder and to the discriminator LSTM. The model contains no map
or interaction branch.

The adversarial training design is adapted from
https://github.com/agrimgupta92/sgan.

The MIT License (MIT)

Copyright (c) 2018 Agrim Gupta, Justin Johnson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import (
    AutoregressiveLSTMDecoder,
    DirectMLPDecoder,
)


def _build_classifier(input_dim, hidden_dim, batch_norm, dropout):
    """Build the discriminator's binary classifier.

    Args:
        input_dim: Recurrent feature dimension.
        hidden_dim: Classifier hidden dimension.
        batch_norm: Whether to normalize linear outputs.
        dropout: Hidden-layer dropout probability.

    Returns:
        Sequential module producing one real/fake logit.
    """
    layers = [nn.Linear(int(input_dim), int(hidden_dim))]
    if batch_norm:
        layers.append(nn.BatchNorm1d(int(hidden_dim)))
    layers.append(nn.ReLU())
    if float(dropout) > 0.0:
        layers.append(nn.Dropout(float(dropout)))
    layers.append(nn.Linear(int(hidden_dim), 1))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """Encode displacement sequences directly with an LSTM cell."""

    def __init__(self, hidden_dim):
        """Initialize the raw-displacement encoder.

        Args:
            hidden_dim: Recurrent hidden and cell-state dimension.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self._validate_parameters()
        self.recurrent_cell = nn.LSTMCell(2, self.hidden_dim)

    def _validate_parameters(self):
        """Validate encoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")

    def forward(self, displacements, step_mask):
        """Encode padded displacement histories.

        Args:
            displacements: Displacements shaped ``[B,N,T,2]``.
            step_mask: Valid steps shaped ``[B,N,T]``.

        Returns:
            Final hidden states shaped ``[B,N,H]``.
        """
        batch_size, num_agents, sequence_length = displacements.shape[:3]
        hidden = displacements.new_zeros(
            batch_size, num_agents, self.hidden_dim
        )
        cell = torch.zeros_like(hidden)
        for timestep in range(sequence_length):
            updated_hidden, updated_cell = self.recurrent_cell(
                displacements[:, :, timestep].reshape(-1, 2),
                (
                    hidden.reshape(-1, self.hidden_dim),
                    cell.reshape(-1, self.hidden_dim),
                ),
            )
            updated_hidden = updated_hidden.view(
                batch_size, num_agents, self.hidden_dim
            )
            updated_cell = updated_cell.view(
                batch_size, num_agents, self.hidden_dim
            )
            update = step_mask[:, :, timestep].unsqueeze(-1)
            hidden = torch.where(update, updated_hidden, hidden)
            cell = torch.where(update, updated_cell, cell)
        return hidden


class _BaseGenerator(nn.Module):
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


class _AutoregressiveGenerator(_BaseGenerator):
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
            initial_hidden=conditioned_state.reshape(
                1, -1, self.decoder_hidden_dim
            ),
            initial_cell=None,
            pred_len=self.pred_len,
            prediction_head=self.prediction_head,
            valid_mask=agent_mask,
        )


class _DirectGenerator(_BaseGenerator):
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
        features = self.decoder_activation(
            self.decoder(conditioned_state)
        ).squeeze(-3)
        displacements = self.prediction_head(features)
        return torch.where(
            agent_mask.unsqueeze(-1).unsqueeze(-1),
            displacements,
            torch.zeros_like(displacements),
        )


class _Discriminator(nn.Module):
    """Score complete trajectories using raw displacement sequences."""

    def __init__(self, hidden_dim, mlp_dim, batch_norm, dropout):
        """Initialize the plain GAN discriminator.

        Args:
            hidden_dim: Recurrent hidden dimension.
            mlp_dim: Binary-classifier hidden dimension.
            batch_norm: Whether classifier features are normalized.
            dropout: Classifier dropout probability.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.dropout = float(dropout)
        self._validate_parameters()
        self.encoder = Encoder(self.hidden_dim)
        self.classifier = _build_classifier(
            self.hidden_dim, self.mlp_dim, batch_norm, self.dropout
        )

    def _validate_parameters(self):
        """Validate discriminator parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.mlp_dim <= 0:
            raise ValueError("mlp_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def forward(self, displacements, step_mask):
        """Score observed-plus-future displacement sequences.

        Args:
            displacements: Complete sequences shaped ``[B,N,T,2]``.
            step_mask: Valid steps shaped ``[B,N,T]``.

        Returns:
            Per-agent real/fake logits shaped ``[B,N]``.
        """
        hidden = self.encoder(displacements, step_mask)
        return self.classifier(hidden.reshape(-1, self.hidden_dim)).view(
            hidden.size(0), hidden.size(1)
        )


class BaseGAN(BaseModel):
    """Shared contract for independent-track trajectory GAN variants.

    Both variants compose a registered history encoder, condition the decoded
    future on latent noise, use the same per-track discriminator, and obtain
    multiple hypotheses through repeated noise samples. Subclasses select
    either a direct or autoregressive generator.
    """

    scene_joint_evaluation = False

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        decoder_hidden_dim,
        discriminator_hidden_dim,
        mlp_dim,
        noise_dim,
        noise_type,
        noise_mix_type,
        batch_norm,
        dropout,
        num_samples,
        preprocessor,
        postprocessor,
    ):
        """Initialize shared GAN functionality.

        Args:
            prediction_head: Point displacement projection.
            trajectory_encoder: Registered generator history encoder.
            obs_len: Number of observed positions.
            pred_len: Number of future positions.
            input_dim: Coordinate dimension; must be two.
            decoder_hidden_dim: Generator decoder dimension.
            discriminator_hidden_dim: Discriminator LSTM dimension.
            mlp_dim: Discriminator classifier dimension.
            noise_dim: Latent-noise dimension.
            noise_type: ``gaussian`` or ``uniform``.
            noise_mix_type: ``global`` or ``ped``.
            batch_norm: Whether the discriminator MLP uses batch normalization.
            dropout: Discriminator MLP dropout probability.
            num_samples: Number of futures returned by ``predict``.
            preprocessor: Displacement preprocessor.
            postprocessor: Absolute-trajectory postprocessor.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.prediction_head = prediction_head
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.discriminator_hidden_dim = int(discriminator_hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.noise_dim = int(noise_dim)
        self.noise_type = str(noise_type)
        self.noise_mix_type = str(noise_mix_type)
        self.batch_norm = bool(batch_norm)
        self.dropout = float(dropout)
        self.num_samples = int(num_samples)
        self._validate_parameters(trajectory_encoder)
        self.generator = self._build_generator(trajectory_encoder)
        self.discriminator = _Discriminator(
            hidden_dim=self.discriminator_hidden_dim,
            mlp_dim=self.mlp_dim,
            batch_norm=self.batch_norm,
            dropout=self.dropout,
        )

    def _build_generator(self, trajectory_encoder):
        """Construct the generator selected by a concrete GAN variant.

        Args:
            trajectory_encoder: Registered observed-history encoder.

        Returns:
            Configured generator module.
        """
        raise NotImplementedError

    def _validate_parameters(self, trajectory_encoder):
        """Validate model parameters and composed components.

        Args:
            trajectory_encoder: Registered observed-history encoder.

        Returns:
            None.
        """
        if self.preprocessor is None:
            raise ValueError("GAN requires a displacement preprocessor.")
        if self.postprocessor is None:
            raise ValueError("GAN requires an absolute postprocessor.")
        if self.prediction_head is None:
            raise ValueError("GAN requires a point prediction head.")
        if int(self.prediction_head.output_dim) != 2:
            raise ValueError("GAN supports only the point head.")
        if trajectory_encoder is None:
            raise ValueError("GAN requires a trajectory_encoder.")
        if int(trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError(
                "trajectory_encoder.input_dim must match model input_dim."
            )
        encoder_obs_len = getattr(
            trajectory_encoder,
            "obs_len",
            None,
        )
        if (
            encoder_obs_len is not None
            and int(encoder_obs_len) != self.obs_len - 1
        ):
            raise ValueError(
                "trajectory_encoder.obs_len must equal model obs_len - 1."
            )
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least two.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.input_dim != 2:
            raise ValueError("GAN requires input_dim=2.")
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive.")

    @property
    def trajectory_encoder(self):
        """Return the generator-owned trajectory encoder.

        Args:
            None.

        Returns:
            The registered history encoder optimized with the generator.
        """
        return self.generator.trajectory_encoder

    def preprocess(self, batch):
        """Convert a track-layout batch to displacement tensors.

        Args:
            batch: Raw track-layout dictionary containing a flat object list.

        Returns:
            Batch containing model input, training output, and metadata.
        """
        if not isinstance(batch, dict):
            raise TypeError("GAN preprocess expects a batch dictionary.")
        if batch.get("layout") != "track":
            raise ValueError("GAN requires the track dataloader layout.")
        objects = batch.get("objects", [])
        tensors, retained_indices = self._collect_track_tensors(objects)
        training_mask = (
            tensors["future_mask"]
            & tensors["target_agent"].unsqueeze(-1)
            & tensors["agent_mask"].unsqueeze(-1)
        )
        model_batch = dict(batch)
        model_batch["input"] = {
            "obs_traj": tensors["obs_traj"],
            "obs_disp": tensors["obs_disp"],
            "obs_mask": tensors["obs_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "context_mask": tensors["context_mask"],
            "pred_len": self.pred_len,
        }
        model_batch["output"] = {
            "target": tensors["future_traj"],
            "target_disp": tensors["future_disp"],
            "mask": training_mask,
            "future_mask": tensors["future_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "target_agent": tensors["target_agent"],
        }
        model_batch["metadata"] = self._build_metadata(
            batch, objects, retained_indices
        )
        return model_batch

    def _collect_track_tensors(self, objects):
        """Collect independent tracks with a singleton agent dimension.

        Args:
            objects: Flat object list from the track dataloader.

        Returns:
            Tuple containing model tensors and retained source indices.
        """
        records = []
        retained_indices = []
        for object_index, obj in enumerate(objects):
            if not bool(obj.get("use_as_past", True)):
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
            records.append((obj, processed))
            retained_indices.append(object_index)

        num_tracks = len(records)
        tensors = {
            "obs_traj": torch.zeros(num_tracks, 1, self.obs_len, 2),
            "obs_disp": torch.zeros(
                num_tracks,
                1,
                self.obs_len - 1,
                2,
            ),
            "obs_mask": torch.zeros(
                num_tracks, 1, self.obs_len, dtype=torch.bool
            ),
            "future_traj": torch.zeros(
                num_tracks, 1, self.pred_len, 2
            ),
            "future_disp": torch.zeros(
                num_tracks, 1, self.pred_len, 2
            ),
            "future_mask": torch.zeros(
                num_tracks, 1, self.pred_len, dtype=torch.bool
            ),
            "last_position": torch.zeros(num_tracks, 1, 2),
            "agent_mask": torch.ones(num_tracks, 1, dtype=torch.bool),
            "context_mask": torch.ones(num_tracks, 1, dtype=torch.bool),
            "target_agent": torch.zeros(
                num_tracks, 1, dtype=torch.bool
            ),
        }
        for track_index, (obj, processed) in enumerate(records):
            tensors["target_agent"][track_index, 0] = bool(
                obj.get("target_agent", True)
            )
            tensors["obs_traj"][track_index, 0] = processed["obs_traj"]
            tensors["obs_disp"][track_index, 0] = processed["obs_disp"]
            tensors["obs_mask"][track_index, 0] = processed["obs_mask"]
            tensors["last_position"][track_index, 0] = processed[
                "last_position"
            ]
            if "future_traj" in processed:
                tensors["future_traj"][track_index, 0] = processed[
                    "future_traj"
                ]
                tensors["future_disp"][track_index, 0] = processed[
                    "future_disp"
                ]
                tensors["future_mask"][track_index, 0] = processed[
                    "future_mask"
                ]
        return tensors, retained_indices

    @staticmethod
    def _build_metadata(batch, objects, retained_indices):
        """Build loader-to-model alignment metadata.

        Args:
            batch: Original track-layout batch.
            objects: Flat source object list.
            retained_indices: Source indices retained after preprocessing.

        Returns:
            Dictionary of track identifiers and source indices.
        """
        return {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [
                objects[index].get("track_id")
                for index in retained_indices
            ],
            "class_names": [
                objects[index].get("agent_class")
                for index in retained_indices
            ],
            "selected_indices": retained_indices,
            "num_objects": len(objects),
        }

    def forward(self, inputs, num_samples=1, user_noise=None):
        """Generate one or more future displacement samples.

        Args:
            inputs: Model-input dictionary produced by ``preprocess``.
            num_samples: Number of independent latent draws.
            user_noise: Optional tensor or sequence of tensors.

        Returns:
            Displacements shaped ``[B,N,K,pred_len,2]``.
        """
        if not isinstance(inputs, dict):
            raise TypeError("GAN forward expects an input dictionary.")
        num_samples = int(num_samples)
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if user_noise is None:
            noises = [None] * num_samples
        elif num_samples == 1 and torch.is_tensor(user_noise):
            noises = [user_noise]
        else:
            noises = list(user_noise)
            if len(noises) != num_samples:
                raise ValueError(
                    "user_noise must provide one tensor per sample."
                )
        obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
        obs_disp_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        trajectory_embedding = self.trajectory_encoder(
            inputs["obs_disp"],
            obs_disp_mask,
        )
        return torch.stack(
            [
                self.generator(
                    inputs,
                    trajectory_embedding,
                    user_noise=noise,
                )
                for noise in noises
            ],
            dim=2,
        )

    def discriminate(self, inputs, future_displacements, future_mask):
        """Score real or generated future displacements.

        Args:
            inputs: Model inputs containing observations and masks.
            future_displacements: Futures shaped ``[B,N,T,2]``.
            future_mask: Valid future steps shaped ``[B,N,T]``.

        Returns:
            Per-agent discriminator logits shaped ``[B,N]``.
        """
        complete = torch.cat(
            [inputs["obs_disp"], future_displacements], dim=2
        )
        obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
        obs_disp_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        complete_mask = torch.cat(
            [obs_disp_mask, future_mask], dim=2
        )
        return self.discriminator(complete, complete_mask)

    def postprocess(self, raw_output, model_input):
        """Integrate displacement samples into world trajectories.

        Args:
            raw_output: Displacements shaped ``[B,N,K,T,2]``.
            model_input: Inputs containing each agent's final position.

        Returns:
            Absolute trajectories shaped ``[B,N,K,T,2]``.
        """
        return self.postprocessor.process(
            raw_output, model_input["last_position"]
        )

    @classmethod
    def _move_to_device(cls, value, device):
        """Move a nested input structure to a device.

        Args:
            value: Tensor or nested container.
            device: Destination device.

        Returns:
            Matching structure with tensors moved to ``device``.
        """
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: cls._move_to_device(item, device)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._move_to_device(item, device) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._move_to_device(item, device) for item in value)
        return value

    @torch.no_grad()
    def predict(self, samples):
        """Predict multiple world-frame futures for independent tracks.

        Args:
            samples: One ``[T,2]`` trajectory, a dense trajectory batch, or
                a collection of variable-length trajectories.

        Returns:
            Prediction dictionary with trajectories, probabilities, and
            no covariance.
        """
        if isinstance(samples, dict):
            raise TypeError(
                "GAN prediction expects trajectory coordinates, "
                "not a dataset dictionary."
            )
        try:
            dense = torch.as_tensor(samples, dtype=torch.float32)
        except (TypeError, ValueError):
            dense = None
        if dense is not None and dense.dim() == 2:
            trajectories = [dense]
        elif dense is not None and dense.dim() == 3:
            trajectories = list(dense)
        elif isinstance(samples, (list, tuple)):
            trajectories = [
                torch.as_tensor(item, dtype=torch.float32)
                for item in samples
            ]
        else:
            raise TypeError(
                "Expected one [T,2] trajectory or a collection of them."
            )
        if not trajectories:
            raise ValueError("GAN prediction received no trajectories.")

        processed = []
        for index, trajectory in enumerate(trajectories):
            if trajectory.dim() != 2 or trajectory.size(-1) != 2:
                raise ValueError(
                    f"Trajectory at index {index} must have shape [T,2]."
                )
            item = self.preprocessor.process(
                past_traj=trajectory,
                current_state=None,
                future_traj=None,
                obs_len=self.obs_len,
                pred_len=self.pred_len,
            )
            if item is None:
                raise ValueError(
                    f"Trajectory at index {index} needs at least two points."
                )
            processed.append(item)

        device = next(self.parameters()).device
        num_tracks = len(processed)
        model_input = {
            "obs_traj": torch.stack(
                [item["obs_traj"] for item in processed]
            ).unsqueeze(1).to(device),
            "obs_disp": torch.stack(
                [item["obs_disp"] for item in processed]
            ).unsqueeze(1).to(device),
            "obs_mask": torch.stack(
                [item["obs_mask"] for item in processed]
            ).unsqueeze(1).to(device),
            "last_position": torch.stack(
                [item["last_position"] for item in processed]
            ).unsqueeze(1).to(device),
            "agent_mask": torch.ones(
                num_tracks, 1, dtype=torch.bool, device=device
            ),
            "context_mask": torch.ones(
                num_tracks, 1, dtype=torch.bool, device=device
            ),
            "pred_len": self.pred_len,
        }
        was_training = self.training
        self.eval()
        displacements = self.forward(
            model_input, num_samples=self.num_samples
        )
        trajectories = self.postprocess(
            displacements, model_input
        ).squeeze(1)
        self.train(was_training)
        probabilities = torch.full(
            trajectories.shape[:-2],
            1.0 / self.num_samples,
            dtype=trajectories.dtype,
            device=trajectories.device,
        )
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": None,
        }


class AutoregressiveGAN(BaseGAN):
    """GAN that predicts and feeds back one displacement at a time."""

    def _build_generator(self, trajectory_encoder):
        """Construct the autoregressive generator.

        Args:
            trajectory_encoder: Registered observed-history encoder.

        Returns:
            Generator with a recurrent future decoder.
        """
        return _AutoregressiveGenerator(
            prediction_head=self.prediction_head,
            trajectory_encoder=trajectory_encoder,
            pred_len=self.pred_len,
            decoder_hidden_dim=self.decoder_hidden_dim,
            noise_dim=self.noise_dim,
            noise_type=self.noise_type,
            noise_mix_type=self.noise_mix_type,
        )


class DirectGAN(BaseGAN):
    """GAN that predicts the complete displacement horizon simultaneously."""

    def _build_generator(self, trajectory_encoder):
        """Construct the direct generator.

        Args:
            trajectory_encoder: Registered observed-history encoder.

        Returns:
            Generator with an all-at-once future decoder.
        """
        return _DirectGenerator(
            prediction_head=self.prediction_head,
            trajectory_encoder=trajectory_encoder,
            pred_len=self.pred_len,
            decoder_hidden_dim=self.decoder_hidden_dim,
            noise_dim=self.noise_dim,
            noise_type=self.noise_type,
            noise_mix_type=self.noise_mix_type,
        )
