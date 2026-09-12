#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Track-centered LSTM trajectory predictor."""

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import MLPDecoder
from utils.neural import build_mlp


class LSTM(BaseModel):
    """Encode observed motion and decode the full future horizon directly.

    A registered trajectory encoder converts observed displacements into one
    embedding per track. An MLP decoder produces all future steps and
    modes at once. The configured prediction head converts decoder features
    into point, Gaussian, or bivariate-Gaussian outputs.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        hidden_dim,
        dropout,
        num_modes,
        decoder_hidden_dim,
        decoder_num_layers,
        preprocessor,
        postprocessor,
    ):
        """Initialize the trajectory encoder and decoder.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Encodes masked observed displacements into one
                vector per track.
            obs_len: Number of observed trajectory states.
            pred_len: Number of future states to predict.
            input_dim: Coordinate or displacement feature dimension.
            hidden_dim: Decoder feature dimension supplied to the head.
            dropout: Hidden-layer decoder dropout probability.
            num_modes: Number of hypotheses produced by per-step heads.
            decoder_hidden_dim: Hidden dimension of decoder MLPs.
            decoder_num_layers: Number of linear layers in decoder MLPs.
            preprocessor: Converts raw trajectories into fixed-size tensors.
            postprocessor: Converts predicted displacements to trajectories.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.input_dim = int(input_dim)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.requested_num_modes = int(num_modes)
        self.output_dim = (
            None if prediction_head is None else prediction_head.output_dim
        )
        self.trajectory_level_head = bool(
            getattr(self.prediction_head, "trajectory_level", False)
        )
        self.single_mode_head = bool(
            getattr(self.prediction_head, "requires_single_mode", False)
        )
        self.num_modes = int(
            self.prediction_head.num_modes
            if self.trajectory_level_head
            else self.requested_num_modes
        )
        self._validate_parameters()

        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.encoder_projection = (
            nn.Identity()
            if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )
        if self.trajectory_level_head:
            self.decoder = None
            self.confidence_head = None
        else:
            self.decoder = MLPDecoder(
                input_dim=self.hidden_dim,
                feature_dim=self.hidden_dim,
                pred_len=self.pred_len,
                num_modes=self.num_modes,
                hidden_dim=decoder_hidden_dim,
                num_layers=decoder_num_layers,
                dropout=self.dropout,
            )
            self.confidence_head = (
                build_mlp(
                    input_dim=self.hidden_dim,
                    output_dim=self.num_modes,
                    hidden_dim=decoder_hidden_dim,
                    num_layers=decoder_num_layers,
                    dropout=self.dropout,
                )
                if self.num_modes > 1
                else None
            )

    def _validate_parameters(self):
        """Validate the encoder, decoder, and output configuration.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError(f"{type(self).__name__} requires a prediction_head.")
        if self.trajectory_encoder is None:
            raise ValueError(f"{type(self).__name__} requires a trajectory_encoder.")
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least 2.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive.")
        fixed_observation_dim = getattr(
            self.preprocessor,
            "observation_dim",
            None,
        )
        observation_dim = (
            int(fixed_observation_dim)
            if fixed_observation_dim is not None
            else self.input_dim + int(
                getattr(self.preprocessor, "observation_dim_offset", 0)
            )
        )
        if int(self.trajectory_encoder.input_dim) != observation_dim:
            raise ValueError(
                "trajectory_encoder.input_dim must match the preprocessor "
                "observation dimension."
            )
        encoder_obs_len = getattr(self.trajectory_encoder, "obs_len", None)
        expected_encoder_obs_len = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        if (
            encoder_obs_len is not None
            and int(encoder_obs_len) != expected_encoder_obs_len
        ):
            raise ValueError(
                "trajectory_encoder.obs_len does not match the selected "
                "trajectory representation."
            )
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.single_mode_head and self.requested_num_modes != 1:
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")

    def prepare_batch(self, samples):
        """Convert public inputs into a raw track-layout batch.

        Args:
            samples: A track-layout batch, one canonical dataset sample, one
                trajectory ``[T,D]``, or a dense/variable trajectory collection.

        Returns:
            A track-layout dictionary containing aligned objects.
        """
        if isinstance(samples, dict):
            if samples.get("layout") == "track":
                return samples
            objects = samples.get("objects")
            if not isinstance(objects, (list, tuple)):
                raise TypeError("A dataset sample must contain an objects list.")
            objects = [obj for obj in objects if bool(obj["use_as_past"])]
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
                "LSTM prediction expects a dataset sample, one trajectory, "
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
        """Extract only the tensors required by the trajectory-only LSTM.

        Args:
            batch: Track-layout dictionary containing an ``objects`` list.

        Returns:
            Model input, supervised target, mask, and aligned track IDs.
        """
        if self.preprocessor is None:
            raise ValueError("LSTM requires a trajectory preprocessor.")
        if not isinstance(batch, dict):
            raise TypeError("LSTM.preprocess expects a batch dictionary.")
        if batch.get("layout") != "track":
            raise ValueError("LSTM expects the track dataloader layout.")

        observations, observation_masks, anchors = [], [], []
        targets, target_masks, track_ids = [], [], []
        for obj in batch["objects"]:
            if not bool(obj["use_as_past"]):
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
                targets.append(processed[target_field])
                target_masks.append(processed["future_mask"])
            else:
                targets.append(torch.zeros(self.pred_len, self.input_dim))
                target_masks.append(torch.zeros(self.pred_len, dtype=torch.bool))
            track_ids.append(obj.get("track_id"))
        if not observations:
            raise ValueError("LSTM received no usable trajectories.")
        return {
            "input": {
                "observation": torch.stack(observations),
                "observation_mask": torch.stack(observation_masks),
                "last_position": torch.stack(anchors),
            },
            "output": {
                "target": torch.stack(targets),
                "mask": torch.stack(target_masks),
            },
            "metadata": {"track_ids": track_ids},
        }

    @torch.no_grad()
    def predict(self, samples):
        """Predict from a canonical sample or observed trajectories.

        The public inference input is a raw ``[T, input_dim]`` trajectory, a
        dense batch, or a variable-length collection. The returned dictionary
        contains trajectories, probabilities, and optional covariances.

        Args:
            samples: Canonical sample, track-layout batch, one
                ``[T,input_dim]`` trajectory, dense trajectory batch, or a
                collection of variable-length trajectories.

        Returns:
            A dictionary containing absolute trajectory hypotheses,
            probabilities, optional covariance matrices, and track IDs.
        """
        batch = self.prepare_batch(samples)
        prepared = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in prepared["input"].items()
        }

        raw_output = self.forward(model_input)
        prediction = self.postprocess(raw_output, model_input)
        prediction["track_ids"] = prepared["metadata"]["track_ids"]
        return prediction

    def postprocess(self, raw_output, model_input):
        """Convert head output into absolute trajectory distributions.

        Args:
            raw_output: Tensor or prediction dictionary returned by ``forward``.
            model_input: Preprocessed input containing ``last_position``.

        Returns:
            Absolute trajectories, probabilities, and optional covariances.
        """
        if self.postprocessor is None:
            raise ValueError("LSTM requires a trajectory postprocessor.")
        if isinstance(raw_output, dict) and "mode_means" in raw_output:
            prediction = {
                "trajectories": raw_output["mode_means"],
                "probabilities": raw_output["mode_probabilities"],
                "covariances": raw_output["mode_covariances"],
            }
        elif isinstance(raw_output, dict):
            prediction = {
                "trajectories": raw_output["pred_trajs"],
                "probabilities": raw_output["confidences"],
                "covariances": None,
            }
        else:
            trajectories = raw_output[..., : self.input_dim].unsqueeze(-3)
            covariances = None
            if raw_output.size(-1) == 4:
                variance = torch.exp(raw_output[..., 2:4])
                covariances = torch.diag_embed(variance).unsqueeze(-4)
            elif raw_output.size(-1) == 5:
                variance_x = torch.exp(raw_output[..., 2])
                variance_y = torch.exp(raw_output[..., 3])
                correlation = raw_output[..., 4]
                covariance_xy = correlation * torch.sqrt(
                    variance_x * variance_y
                )
                covariances = torch.stack(
                    [
                        variance_x,
                        covariance_xy,
                        covariance_xy,
                        variance_y,
                    ],
                    dim=-1,
                ).reshape(*raw_output.shape[:-1], 2, 2).unsqueeze(-4)
            elif raw_output.size(-1) != self.input_dim:
                raise ValueError("LSTM output has an unsupported channel dimension.")
            prediction = {
                "trajectories": trajectories,
                "probabilities": torch.ones(
                    trajectories.shape[:-2],
                    device=trajectories.device,
                    dtype=trajectories.dtype,
                ),
                "covariances": covariances,
            }

        return self.postprocessor.process(
            prediction,
            model_input["last_position"],
        )

    def _collect_trajectory_inputs(self, inputs):
        """Collect the selected trajectory representation and validity mask.

        Args:
            inputs: Model-input dictionary containing ``observation`` shaped
                ``[N,T,input_dim]`` and ``observation_mask`` shaped ``[N,T]``.

        Returns:
            The observation representation and its aligned Boolean mask.

        Raises:
            KeyError: If a required observation field is absent.
            ValueError: If the observation tensors do not follow the model
                contract.
        """
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"]
        observation_dim = int(self.trajectory_encoder.input_dim)
        if observation.dim() != 3 or observation.size(-1) != observation_dim:
            raise ValueError(
                "observation must have shape [N,T,trajectory_encoder.input_dim]."
            )
        if observation_mask.shape != observation.shape[:-1]:
            raise ValueError("observation_mask must have shape [N,T].")
        return observation, observation_mask.to(dtype=torch.bool)

    def _encode_trajectory(self, observation, observation_mask):
        """Encode track-layout histories with the composed trajectory encoder.

        Args:
            observation: Displacement or relative-position history shaped
                ``[N,T,input_dim]``.
            observation_mask: Boolean validity mask shaped ``[N,T]``.

        Returns:
            Agent embeddings with shape
            ``[N, trajectory_encoder.embedding_dim]``.
        """
        return self.trajectory_encoder(
            observation.unsqueeze(0),
            observation_mask.unsqueeze(0),
        ).squeeze(0)

    def forward(self, inputs):
        """Decode the complete configured prediction horizon directly.

        Args:
            inputs: Model-input dictionary produced by ``preprocess``.

        Returns:
            A trajectory-level head dictionary or trajectory output.
        """
        if not isinstance(inputs, dict):
            raise TypeError("LSTM.forward expects an input dictionary.")
        obs_input, obs_input_mask = self._collect_trajectory_inputs(inputs)

        latent = self.encoder_projection(
            self._encode_trajectory(obs_input, obs_input_mask)
        )
        if self.trajectory_level_head:
            return self.prediction_head(latent)

        features = self.decoder(latent)
        pred_trajs = self.prediction_head(features)
        if self.num_modes == 1:
            return pred_trajs.squeeze(-3)

        conf_logits = self.confidence_head(latent)
        return {
            "pred_trajs": pred_trajs,
            "conf_logits": conf_logits,
            "confidences": torch.softmax(conf_logits, dim=-1),
        }
