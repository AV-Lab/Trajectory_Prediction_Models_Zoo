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
        self.generator = Generator(
            prediction_head=self.prediction_head,
            trajectory_encoder=trajectory_encoder,
            pred_len=self.pred_len,
            decoder_hidden_dim=self.decoder_hidden_dim,
            noise_dim=self.noise_dim,
            noise_type=self.noise_type,
            noise_mix_type=self.noise_mix_type,
        )
        self.discriminator = TrajectoryDiscriminator(
            hidden_dim=self.discriminator_hidden_dim,
            mlp_dim=self.mlp_dim,
            batch_norm=self.batch_norm,
            dropout=self.dropout,
        )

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
            raise ValueError("trajectory_encoder.input_dim must match model input_dim.")
        encoder_obs_len = getattr(
            trajectory_encoder,
            "obs_len",
            None,
        )
        if encoder_obs_len is not None and int(encoder_obs_len) != self.obs_len - 1:
            raise ValueError("trajectory_encoder.obs_len must equal model obs_len - 1.")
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
        """Convert a track-layout batch to displacement tensors.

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
                "obs_disp": tensors["obs_disp"],
                "obs_mask": tensors["obs_mask"],
                "last_position": tensors["last_position"],
                "agent_mask": tensors["agent_mask"],
            },
            "output": {
                "target_disp": tensors["future_disp"],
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
        """Collect independent tracks with a singleton agent dimension.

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
        tensors = {
            "obs_disp": torch.zeros(
                num_tracks,
                1,
                self.obs_len - 1,
                2,
            ),
            "obs_mask": torch.zeros(num_tracks, 1, self.obs_len, dtype=torch.bool),
            "future_disp": torch.zeros(num_tracks, 1, self.pred_len, 2),
            "future_mask": torch.zeros(num_tracks, 1, self.pred_len, dtype=torch.bool),
            "last_position": torch.zeros(num_tracks, 1, 2),
            "agent_mask": torch.ones(num_tracks, 1, dtype=torch.bool),
            "target_agent": torch.zeros(num_tracks, 1, dtype=torch.bool),
        }
        for track_index, (obj, processed) in enumerate(records):
            tensors["target_agent"][track_index, 0] = bool(
                obj["target_agent"]
            )
            tensors["obs_disp"][track_index, 0] = processed["obs_disp"]
            tensors["obs_mask"][track_index, 0] = processed["obs_mask"]
            tensors["last_position"][track_index, 0] = processed["last_position"]
            if "future_disp" in processed:
                tensors["future_disp"][track_index, 0] = processed["future_disp"]
                tensors["future_mask"][track_index, 0] = processed["future_mask"]
        return tensors, retained_indices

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
                raise ValueError("user_noise must provide one tensor per sample.")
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
        complete = torch.cat([inputs["obs_disp"], future_displacements], dim=2)
        obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
        obs_disp_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        complete_mask = torch.cat([obs_disp_mask, future_mask], dim=2)
        return self.discriminator(complete, complete_mask)

    def postprocess(self, raw_output, model_input):
        """Integrate displacement samples into world trajectories.

        Args:
            raw_output: Displacements shaped ``[B,N,K,T,2]``.
            model_input: Inputs containing each agent's final position.

        Returns:
            Absolute trajectories shaped ``[B,N,K,T,2]``.
        """
        prediction = {
            "trajectories": raw_output,
            "probabilities": None,
            "covariances": None,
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
            Prediction dictionary with trajectories, probabilities, and
            no covariance.
        """
        batch = self.preprocess(self.prepare_batch(samples))
        device = next(self.parameters()).device
        model_input = self._move_to_device(batch["input"], device)
        was_training = self.training
        self.eval()
        displacements = self.forward(model_input, num_samples=self.num_samples)
        prediction = self.postprocess(displacements, model_input)
        self.train(was_training)
        return {
            "trajectories": prediction["trajectories"].squeeze(1).detach().cpu(),
            "probabilities": None,
            "covariances": None,
            "track_ids": batch["metadata"]["track_ids"],
        }
