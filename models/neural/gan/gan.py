#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Track-level trajectory GAN."""

import torch

from models.base_model import BaseModel
from .base import Generator, TrajectoryDiscriminator


class GAN(BaseModel):
    """Noise-conditioned direct GAN for independent trajectory tracks."""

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
        decoder_type,
        batch_norm,
        dropout,
        num_samples,
        preprocessor,
        postprocessor,
    ):
        """Initialize shared GAN functionality.

        Args:
            prediction_head: Registered trajectory-output projection.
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
            decoder_type: Direct ``mlp`` or non-autoregressive ``lstm``.
            batch_norm: Whether the discriminator MLP uses batch normalization.
            dropout: Discriminator MLP dropout probability.
            num_samples: Number of futures returned by ``predict``.
            preprocessor: Selected trajectory-representation preprocessor.
            postprocessor: Matching world-trajectory postprocessor.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.discriminator_hidden_dim = int(discriminator_hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.noise_dim = int(noise_dim)
        self.noise_type = str(noise_type)
        self.noise_mix_type = str(noise_mix_type)
        self.decoder_type = str(decoder_type)
        self.batch_norm = bool(batch_norm)
        self.dropout = float(dropout)
        self.num_samples = int(num_samples)
        self._validate_parameters(prediction_head, trajectory_encoder)
        self.generator = Generator(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            pred_len=self.pred_len,
            decoder_hidden_dim=self.decoder_hidden_dim,
            noise_dim=self.noise_dim,
            noise_type=self.noise_type,
            noise_mix_type=self.noise_mix_type,
            decoder_type=self.decoder_type,
        )
        self.discriminator = TrajectoryDiscriminator(
            hidden_dim=self.discriminator_hidden_dim,
            mlp_dim=self.mlp_dim,
            batch_norm=self.batch_norm,
            dropout=self.dropout,
        )

    def _validate_parameters(self, prediction_head, trajectory_encoder):
        """Validate model parameters and composed components.

        Args:
            prediction_head: Registered trajectory-output projection.
            trajectory_encoder: Registered observed-history encoder.

        Returns:
            None.
        """
        if self.preprocessor is None:
            raise ValueError("GAN requires a trajectory preprocessor.")
        if self.postprocessor is None:
            raise ValueError("GAN requires a trajectory postprocessor.")
        if prediction_head is None:
            raise ValueError("GAN requires a prediction head.")
        if int(prediction_head.output_dim) not in {2, 4, 5}:
            raise ValueError(
                "GAN supports point, Gaussian, and bivariate Gaussian heads."
            )
        if not callable(getattr(prediction_head, "position", None)):
            raise TypeError("GAN prediction_head must expose position().")
        if not callable(getattr(prediction_head, "covariance", None)):
            raise TypeError("GAN prediction_head must expose covariance().")
        if trajectory_encoder is None:
            raise ValueError("GAN requires a trajectory_encoder.")
        if int(trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError("trajectory_encoder.input_dim must match model input_dim.")
        encoder_obs_len = getattr(
            trajectory_encoder,
            "obs_len",
            None,
        )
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
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least two.")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive.")
        if self.input_dim != 2:
            raise ValueError("GAN requires input_dim=2.")
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if self.decoder_type not in {"mlp", "lstm"}:
            raise ValueError("decoder_type must be mlp or lstm.")

    @property
    def prediction_head(self):
        """Return the generator-owned trajectory prediction head."""
        return self.generator.prediction_head

    @property
    def trajectory_encoder(self):
        """Return the generator-owned trajectory encoder.

        Args:
            None.

        Returns:
            The registered history encoder optimized with the generator.
        """
        return self.generator.trajectory_encoder

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load current or legacy checkpoints with duplicated head keys."""
        compatible_state = state_dict.copy()
        if hasattr(state_dict, "_metadata"):
            compatible_state._metadata = state_dict._metadata
        legacy_prefix = "prediction_head."
        for key in list(compatible_state):
            if not key.startswith(legacy_prefix):
                continue
            generator_key = f"generator.{key}"
            if generator_key not in compatible_state:
                compatible_state[generator_key] = compatible_state[key]
            del compatible_state[key]
        return super().load_state_dict(
            compatible_state,
            strict=strict,
            assign=assign,
        )

    def prepare_batch(self, samples):
        """Convert public inputs into a track-layout batch.

        Args:
            samples: A track-layout batch, one canonical dataset sample, one
                trajectory ``[T,2]``, or a trajectory collection.

        Returns:
            Track-layout dictionary containing independent trajectory objects.
        """
        if isinstance(samples, dict):
            if samples.get("layout") == "track":
                return samples
            objects = samples["objects"]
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
                    "Trajectory tensors must have shape [T,2] or [N,T,2]."
                )
        elif isinstance(samples, (list, tuple)):
            if not samples:
                raise ValueError("GAN prediction received no trajectories.")
            first = torch.as_tensor(samples[0])
            trajectories = [samples] if first.dim() == 1 else list(samples)
        else:
            raise TypeError(
                "GAN prediction expects a dataset sample, one trajectory, "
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
                "target_agent": True,
                "use_as_past": True,
                "past_traj": trajectory.tolist(),
                "current_state": None,
                "future_traj": None,
            })
        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Convert a track batch into the selected trajectory representation.

        Args:
            batch: Raw track-layout dictionary containing a flat object list.

        Returns:
            Batch containing model input, training output, and metadata.
        """
        if batch["layout"] != "track":
            raise ValueError("GAN requires the track dataloader layout.")
        objects = batch["objects"]
        tensors, retained_indices = self._collect_track_tensors(objects)
        training_mask = (
            tensors["future_mask"]
            & tensors["target_agent"].unsqueeze(-1)
            & tensors["agent_mask"].unsqueeze(-1)
        )
        return {
            "input": {
                "observation": tensors["observation"],
                "observation_mask": tensors["observation_mask"],
                "last_position": tensors["last_position"],
                "agent_mask": tensors["agent_mask"],
            },
            "output": {
                "target": tensors["target"],
                "mask": training_mask,
                "future_mask": tensors["future_mask"],
            },
            "metadata": {
                "track_ids": [
                    objects[index]["track_id"] for index in retained_indices
                ],
            },
        }

    def _collect_track_tensors(self, objects):
        """Collect represented tracks with a singleton agent dimension.

        Args:
            objects: Flat object list from the track dataloader.

        Returns:
            Tuple containing model tensors and retained source indices.
        """
        records = []
        retained_indices = []
        for object_index, obj in enumerate(objects):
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
            records.append((obj, processed))
            retained_indices.append(object_index)

        num_tracks = len(records)
        observation_length = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        tensors = {
            "observation": torch.zeros(
                num_tracks,
                1,
                observation_length,
                2,
            ),
            "observation_mask": torch.zeros(
                num_tracks,
                1,
                observation_length,
                dtype=torch.bool,
            ),
            "target": torch.zeros(num_tracks, 1, self.pred_len, 2),
            "future_mask": torch.zeros(num_tracks, 1, self.pred_len, dtype=torch.bool),
            "last_position": torch.zeros(num_tracks, 1, 2),
            "agent_mask": torch.ones(num_tracks, 1, dtype=torch.bool),
            "target_agent": torch.zeros(num_tracks, 1, dtype=torch.bool),
        }
        for track_index, (obj, processed) in enumerate(records):
            tensors["target_agent"][track_index, 0] = bool(
                obj["target_agent"]
            )
            observation = processed[self.preprocessor.observation_field]
            observation_mask = processed["obs_mask"]
            if observation.size(0) != observation_mask.size(0):
                observation_mask = (
                    observation_mask[1:] & observation_mask[:-1]
                )
            tensors["observation"][track_index, 0] = observation
            tensors["observation_mask"][track_index, 0] = observation_mask
            tensors["last_position"][track_index, 0] = processed["last_position"]
            target_field = self.preprocessor.target_field
            if target_field in processed:
                tensors["target"][track_index, 0] = processed[target_field]
                tensors["future_mask"][track_index, 0] = processed["future_mask"]
        return tensors, retained_indices

    def forward(self, inputs, num_samples=1, user_noise=None):
        """Generate one or more future trajectory outputs.

        Args:
            inputs: Model-input dictionary produced by ``preprocess``.
            num_samples: Number of independent latent draws.
            user_noise: Optional tensor or sequence of tensors.

        Returns:
            Raw head outputs shaped ``[B,N,K,pred_len,C]``.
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
                raise ValueError("user_noise must provide one tensor per sample.")
        observation_mask = inputs["observation_mask"].to(dtype=torch.bool)
        trajectory_embedding = self.trajectory_encoder(
            inputs["observation"],
            observation_mask,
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

    def discriminate(self, inputs, future_trajectory, future_mask):
        """Score real or generated futures in the selected representation.

        Args:
            inputs: Model inputs containing observations and masks.
            future_trajectory: Futures shaped ``[B,N,T,2]``.
            future_mask: Valid future steps shaped ``[B,N,T]``.

        Returns:
            Per-agent discriminator logits shaped ``[B,N]``.
        """
        complete = torch.cat(
            [inputs["observation"], future_trajectory],
            dim=2,
        )
        observation_mask = inputs["observation_mask"].to(dtype=torch.bool)
        complete_mask = torch.cat([observation_mask, future_mask], dim=2)
        return self.discriminator(complete, complete_mask)

    def postprocess(self, raw_output, model_input):
        """Convert raw trajectory distributions into world trajectories.

        Args:
            raw_output: Head outputs shaped ``[B,N,K,T,C]``.
            model_input: Inputs containing each agent's final position.

        Returns:
            Unified prediction dictionary in world coordinates.
        """
        trajectories = self.prediction_head.position(raw_output)
        covariances = self.prediction_head.covariance(raw_output)
        prediction = {
            "trajectories": trajectories,
            "probabilities": None,
            "covariances": covariances,
        }
        return self.postprocessor.process(
            prediction,
            model_input["last_position"],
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
                key: cls._move_to_device(item, device) for key, item in value.items()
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
            Prediction dictionary with unranked trajectory means, no mode
            probabilities, and optional covariance.
        """
        batch = self.preprocess(self.prepare_batch(samples))
        device = next(self.parameters()).device
        model_input = self._move_to_device(batch["input"], device)
        was_training = self.training
        self.eval()
        raw_output = self.forward(model_input, num_samples=self.num_samples)
        prediction = self.postprocess(raw_output, model_input)
        self.train(was_training)
        return {
            "trajectories": prediction["trajectories"].squeeze(1).detach().cpu(),
            "probabilities": None,
            "covariances": (
                None
                if prediction["covariances"] is None
                else prediction["covariances"].squeeze(1).detach().cpu()
            ),
            "track_ids": batch["metadata"]["track_ids"],
        }
