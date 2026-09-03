#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GAN with optional map and interaction context."""

import math
import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import LSTMDecoder, MLPDecoder
from .base import TrajectoryDiscriminator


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
        decoder_type,
    ):
        """Initialize encoders, context fusion, noise, and decoder."""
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
        self.decoder_type = str(decoder_type)
        self.motion_dim = int(self.trajectory_encoder.embedding_dim)
        self.map_dim = 0 if map_encoder is None else int(map_encoder.embedding_dim)
        self.interaction_dim = (
            0
            if interaction_encoder is None
            else int(interaction_encoder.embedding_dim)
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
        if self.decoder_type == "mlp":
            self.decoder = MLPDecoder(
                input_dim=self.decoder_hidden_dim,
                feature_dim=self.decoder_hidden_dim,
                pred_len=self.pred_len,
                num_modes=1,
                hidden_dim=self.decoder_hidden_dim,
                num_layers=1,
                dropout=0.0,
            )
            self.decoder_activation = nn.ReLU()
        else:
            self.decoder = LSTMDecoder(
                input_dim=2,
                input_embedding_dim=self.decoder_hidden_dim,
                hidden_dim=self.decoder_hidden_dim,
                num_layers=1,
                dropout=0.0,
                embed_input=True,
            )
            self.decoder_activation = None

    def _validate_parameters(self):
        """Validate generator and component contracts."""
        if (
            self.prediction_head is None
            or int(self.prediction_head.output_dim) not in {2, 4, 5}
        ):
            raise ValueError(
                "ContextGAN generator supports point, Gaussian, and "
                "bivariate Gaussian heads."
            )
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
        if self.decoder_type not in {"mlp", "lstm"}:
            raise ValueError("decoder_type must be mlp or lstm.")

    def _sample_noise(self, reference, agent_mask, user_noise):
        """Create or validate latent noise for one generated sample."""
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
        """Pool optional map tokens with motion-conditioned attention."""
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
        """Encode optional per-agent interaction features."""
        if self.interaction_encoder is None:
            return None
        return self.interaction_encoder(inputs["interaction_features"])

    def forward(self, inputs, user_noise=None):
        """Generate one future trajectory per valid agent."""
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"].to(dtype=torch.bool)
        motion = self.trajectory_encoder(observation, observation_mask)
        features = [motion]
        map_context = self._encode_map(motion, inputs)
        interaction = self._encode_interaction(inputs)
        if map_context is not None:
            features.append(map_context)
        if interaction is not None:
            features.append(interaction)
        agent_mask = inputs["agent_mask"]
        context = self.context_projection(torch.cat(features, dim=-1))
        noise = self._sample_noise(observation, agent_mask, user_noise)
        state = torch.cat([context, noise], dim=-1)
        state = torch.where(agent_mask.unsqueeze(-1), state, torch.zeros_like(state))
        if self.decoder_type == "mlp":
            decoded = self.decoder_activation(self.decoder(state)).squeeze(-3)
            raw = self.prediction_head(decoded)
        else:
            raw = self.decoder(
                conditioning_input=observation[..., -1, :],
                initial_hidden=state.reshape(1, -1, self.decoder_hidden_dim),
                initial_cell=None,
                pred_len=self.pred_len,
                prediction_head=self.prediction_head,
                valid_mask=agent_mask,
            )
        return torch.where(
            agent_mask.unsqueeze(-1).unsqueeze(-1), raw, torch.zeros_like(raw)
        )


class ContextGAN(BaseModel):
    """Scene GAN with selectable decoding and optional context.

    The generator owns all learned motion, map, and interaction encoders so
    adversarial generator optimization updates every conditioning branch. The
    discriminator sees only observed-plus-future motion, avoiding privileged
    context and retaining the existing adversarial trainer contract.
    """

    scene_joint_evaluation = True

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
        map_preprocessor=None,
        map_encoder=None,
        interaction_preprocessor=None,
        interaction_encoder=None,
    ):
        """Initialize the contextual generator and trajectory discriminator.

        Args:
            prediction_head: Registered trajectory-output projection.
            trajectory_encoder: Generator history encoder.
            obs_len: Number of observed positions.
            pred_len: Number of predicted positions.
            input_dim: Coordinate dimension, required to be two.
            decoder_hidden_dim: Generator decoder dimension.
            discriminator_hidden_dim: Discriminator recurrent dimension.
            mlp_dim: Discriminator classifier width.
            noise_dim: Generator latent dimension.
            noise_type: Gaussian or uniform noise.
            noise_mix_type: Scene-global or per-agent noise.
            decoder_type: Direct ``mlp`` or non-autoregressive ``lstm``.
            batch_norm: Whether discriminator classifier uses normalization.
            dropout: Discriminator classifier dropout.
            num_samples: Number of futures returned by prediction.
            preprocessor: Selected trajectory-representation preprocessor.
            postprocessor: Matching world-trajectory postprocessor.
            map_preprocessor: Optional map preprocessor.
            map_encoder: Optional map encoder.
            interaction_preprocessor: Optional interaction preprocessor.
            interaction_encoder: Optional interaction encoder.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.map_preprocessor = map_preprocessor
        self.interaction_preprocessor = interaction_preprocessor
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
        self._validate_parameters(
            prediction_head, trajectory_encoder, map_encoder, interaction_encoder
        )
        self.generator = ContextGenerator(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            map_encoder=map_encoder,
            interaction_encoder=interaction_encoder,
            pred_len=self.pred_len,
            decoder_hidden_dim=self.decoder_hidden_dim,
            noise_dim=self.noise_dim,
            noise_type=self.noise_type,
            noise_mix_type=self.noise_mix_type,
            decoder_type=self.decoder_type,
        )
        self.discriminator = TrajectoryDiscriminator(
            self.discriminator_hidden_dim,
            self.mlp_dim,
            self.batch_norm,
            self.dropout,
        )

    def _validate_parameters(
        self, prediction_head, trajectory_encoder, map_encoder, interaction_encoder
    ):
        """Validate model dimensions and optional component pairs.

        Args:
            prediction_head: Configured output head.
            trajectory_encoder: Configured history encoder.
            map_encoder: Optional map encoder.
            interaction_encoder: Optional interaction encoder.

        Returns:
            None.
        """
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("ContextGAN requires trajectory processors.")
        if (
            prediction_head is None
            or int(prediction_head.output_dim) not in {2, 4, 5}
        ):
            raise ValueError(
                "ContextGAN supports point, Gaussian, and bivariate Gaussian heads."
            )
        if not callable(getattr(prediction_head, "position", None)):
            raise TypeError("ContextGAN prediction_head must expose position().")
        if not callable(getattr(prediction_head, "covariance", None)):
            raise TypeError("ContextGAN prediction_head must expose covariance().")
        if trajectory_encoder is None:
            raise ValueError("ContextGAN requires a trajectory_encoder.")
        if int(trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError("trajectory_encoder.input_dim must match input_dim.")
        encoder_obs_len = getattr(trajectory_encoder, "obs_len", None)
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
        if (self.map_preprocessor is None) != (map_encoder is None):
            raise ValueError(
                "Map preprocessor and encoder must be configured together."
            )
        if (self.interaction_preprocessor is None) != (interaction_encoder is None):
            raise ValueError("Interaction components must be configured together.")
        if self.obs_len < 2 or self.pred_len <= 0 or self.input_dim != 2:
            raise ValueError("ContextGAN requires obs_len>=2, pred_len>0, input_dim=2.")
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if self.decoder_type not in {"mlp", "lstm"}:
            raise ValueError("decoder_type must be mlp or lstm.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")

    @property
    def prediction_head(self):
        """Expose the generator-owned trajectory prediction head."""
        return self.generator.prediction_head

    @property
    def trajectory_encoder(self):
        """Expose the generator-owned trajectory encoder.

        Args:
            None.

        Returns:
            Registered trajectory encoder.
        """
        return self.generator.trajectory_encoder

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample.

        Args:
            samples: Scene-layout batch or canonical scene dictionary.

        Returns:
            Scene-layout batch preserving agent grouping and source indices.
        """
        if not isinstance(samples, dict):
            raise TypeError(
                "ContextGAN expects a scene-layout batch or canonical sample."
            )
        if samples.get("layout") == "scene":
            return samples

        objects = samples["objects"]
        selected_indices = [
            index
            for index, obj in enumerate(objects)
            if bool(obj["use_as_past"])
        ]
        selected_objects = [objects[index] for index in selected_indices]
        if not selected_objects:
            raise ValueError("The canonical sample contains no usable objects.")

        sample_id = (
            samples["sample_id"]
            if "sample_id" in samples
            else samples["scenario_id"]
        )
        return {
            "layout": "scene",
            "samples": [samples],
            "objects": [selected_objects],
            "selected_indices": [selected_indices],
            "num_objects": [len(objects)],
            "sample_ids": [sample_id],
            "scene_ids": [samples["scene_id"] if "scene_id" in samples else None],
        }

    def _prepare_scene_objects(self, batch):
        """Filter unusable agents and preserve canonical object alignment."""
        scenes = []
        processed_scenes = []
        selected_indices = []
        for scene_index, objects in enumerate(batch["objects"]):
            scene = []
            processed_scene = []
            source_indices = []
            for object_index, obj in enumerate(objects):
                if not bool(obj["use_as_past"]):
                    continue
                processed = self.preprocessor.process(
                    past_traj=obj["past_traj"],
                    current_state=obj["current_state"],
                    future_traj=obj["future_traj"],
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue
                scene.append(obj)
                processed_scene.append(processed)
                source_indices.append(
                    batch["selected_indices"][scene_index][object_index]
                )
            scenes.append(scene)
            processed_scenes.append(processed_scene)
            selected_indices.append(source_indices)
        if not any(scenes):
            raise ValueError("ContextGAN received no usable trajectories.")
        return scenes, processed_scenes, selected_indices

    def _collect_agent_tensors(
        self,
        scenes,
        processed_scenes,
        batch_size,
        max_agents,
    ):
        """Preprocess selected agents into padded scene tensors.

        Args:
            scenes: Selected objects grouped by scene.
            batch_size: Number of scenes.
            max_agents: Padded agent dimension.

        Returns:
            Dictionary of trajectory tensors and masks.
        """
        observation_length = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        tensors = {
            "observation": torch.zeros(
                batch_size, max_agents, observation_length, 2
            ),
            "observation_mask": torch.zeros(
                batch_size, max_agents, observation_length, dtype=torch.bool
            ),
            "last_position": torch.zeros(batch_size, max_agents, 2),
            "last_displacement": torch.zeros(batch_size, max_agents, 2),
            "target": torch.zeros(batch_size, max_agents, self.pred_len, 2),
            "future_mask": torch.zeros(
                batch_size, max_agents, self.pred_len, dtype=torch.bool
            ),
            "agent_mask": torch.zeros(batch_size, max_agents, dtype=torch.bool),
            "target_agent": torch.zeros(batch_size, max_agents, dtype=torch.bool),
        }
        for scene_index, objects in enumerate(scenes):
            for agent_index, (obj, processed) in enumerate(
                zip(objects, processed_scenes[scene_index])
            ):
                observation = processed[self.preprocessor.observation_field]
                observation_mask = processed["obs_mask"]
                if observation.size(0) != observation_mask.size(0):
                    observation_mask = (
                        observation_mask[1:] & observation_mask[:-1]
                    )
                tensors["observation"][scene_index, agent_index] = observation
                tensors["observation_mask"][scene_index, agent_index] = (
                    observation_mask
                )
                tensors["last_position"][scene_index, agent_index] = processed[
                    "last_position"
                ]
                if "obs_disp" in processed:
                    last_displacement = processed["obs_disp"][-1]
                else:
                    valid_observation = observation[observation_mask]
                    last_displacement = (
                        valid_observation[-1] - valid_observation[-2]
                    )
                tensors["last_displacement"][scene_index, agent_index] = (
                    last_displacement
                )
                target_field = self.preprocessor.target_field
                if target_field in processed:
                    tensors["target"][scene_index, agent_index] = processed[
                        target_field
                    ]
                    tensors["future_mask"][scene_index, agent_index] = processed[
                        "future_mask"
                    ]
                tensors["agent_mask"][scene_index, agent_index] = True
                tensors["target_agent"][scene_index, agent_index] = bool(
                    obj["target_agent"]
                )
        return tensors

    @staticmethod
    def _batch_features(per_scene, max_agents, label):
        """Pad and stack per-scene feature dictionaries.

        Args:
            per_scene: Per-scene tensor dictionaries.
            max_agents: Padded agent dimension.
            label: Feature family used in errors.

        Returns:
            Batched tensor dictionary.
        """
        keys = tuple(sorted(per_scene[0]))
        result = {}
        for key in keys:
            reference = per_scene[0][key]
            output = torch.zeros(
                len(per_scene),
                max_agents,
                *reference.shape[1:],
                dtype=reference.dtype,
                device=reference.device,
            )
            for scene_index, features in enumerate(per_scene):
                if tuple(sorted(features)) != keys:
                    raise ValueError(f"{label} keys must match across scenes.")
                value = features[key]
                if value.shape[1:] != reference.shape[1:]:
                    raise ValueError(f"{label} feature shape mismatch for {key!r}.")
                count = min(max_agents, int(value.shape[0]))
                output[scene_index, :count] = value[:count]
            result[key] = output
        return result

    def _prepare_map_features(self, scenes, batch, max_agents):
        """Build optional per-agent map features.

        Args:
            scenes: Selected object lists.
            batch: Scene batch containing raw samples and stable identities.
            max_agents: Padded agent dimension.

        Returns:
            Batched map features or ``None``.
        """
        if self.map_preprocessor is None:
            return None
        samples = batch.get("samples", [])
        namespace = batch.get("cache_namespace")
        per_scene = []
        for scene_index, objects in enumerate(scenes):
            sample = samples[scene_index] if scene_index < len(samples) else {}
            stable_sample_id = (
                sample.get("sample_id") if isinstance(sample, dict) else None
            )
            track_ids = [obj.get("track_id") for obj in objects]
            cache_identity = None
            if (
                namespace is not None
                and stable_sample_id is not None
                and all(track_id is not None for track_id in track_ids)
            ):
                cache_identity = {
                    "namespace": namespace,
                    "sample_id": stable_sample_id,
                    "scene_id": sample.get("scene_id"),
                    "track_ids": track_ids,
                }
            features = self.map_preprocessor.process_sample(
                sample if isinstance(sample, dict) else {},
                objects=objects,
                cache_identity=cache_identity,
            )
            tensors = {
                key: value for key, value in features.items() if torch.is_tensor(value)
            }
            tensors.pop("target_headings", None)
            per_scene.append(tensors)
        return self._batch_features(per_scene, max_agents, "Map")

    def _prepare_interaction_features(self, tensors, num_agents):
        """Build optional interaction features for every scene.

        Args:
            tensors: Padded agent trajectory tensors.
            num_agents: Unpadded selected-agent counts.

        Returns:
            Batched interaction features or ``None``.
        """
        if self.interaction_preprocessor is None:
            return None
        per_scene = []
        for scene_index, count in enumerate(num_agents):
            features = self.interaction_preprocessor(
                positions=tensors["last_position"][scene_index, :count],
                agent_mask=tensors["agent_mask"][scene_index, :count],
                displacements=tensors["last_displacement"][scene_index, :count],
            )
            per_scene.append(
                {
                    key: value
                    for key, value in features.items()
                    if torch.is_tensor(value)
                }
            )
        return self._batch_features(
            per_scene, tensors["agent_mask"].size(1), "Interaction"
        )

    @staticmethod
    def _build_metadata(batch, scenes, selected_indices, num_agents):
        """Build scene-to-object prediction alignment metadata.

        Args:
            batch: Original loader batch.
            scenes: Selected object lists.
            selected_indices: Selected original indices.
            num_agents: Selected-agent counts.

        Returns:
            Metadata dictionary.
        """
        return {
            "sample_ids": batch["sample_ids"],
            "scene_ids": batch["scene_ids"],
            "track_ids": [[obj["track_id"] for obj in scene] for scene in scenes],
            "class_names": [
                [obj["agent_class"] for obj in scene]
                for scene in scenes
            ],
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": batch["num_objects"],
        }

    def preprocess(self, batch):
        """Convert a scene-layout batch into GAN inputs and targets.

        Args:
            batch: Raw scene-layout batch.

        Returns:
            Batch copy containing input, output, and metadata dictionaries.
        """
        if not isinstance(batch, dict):
            raise TypeError("ContextGAN.preprocess expects a batch dictionary.")
        if batch["layout"] != "scene":
            raise ValueError("ContextGAN expects a scene-layout dictionary.")
        scenes, processed_scenes, selected_indices = self._prepare_scene_objects(
            batch
        )
        batch_size = len(scenes)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        tensors = self._collect_agent_tensors(
            scenes,
            processed_scenes,
            batch_size,
            max_agents,
        )
        num_agents = [len(scene) for scene in scenes]
        model_input = {
            "observation": tensors["observation"],
            "observation_mask": tensors["observation_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
        }
        map_features = self._prepare_map_features(
            scenes, batch, max_agents
        )
        interaction = self._prepare_interaction_features(tensors, num_agents)
        if map_features is not None:
            model_input["map_features"] = map_features
        if interaction is not None:
            model_input["interaction_features"] = interaction
        training_mask = (
            tensors["future_mask"]
            & tensors["agent_mask"].unsqueeze(-1)
            & tensors["target_agent"].unsqueeze(-1)
        )
        return {
            "input": model_input,
            "output": {
                "target": tensors["target"],
                "mask": training_mask,
                "future_mask": tensors["future_mask"],
            },
            "metadata": self._build_metadata(
                batch,
                scenes,
                selected_indices,
                num_agents,
            ),
        }

    def forward(self, inputs, num_samples=1, user_noise=None):
        """Generate one or more raw future trajectory outputs.

        Args:
            inputs: Preprocessed model inputs.
            num_samples: Number of independent latent draws.
            user_noise: Optional tensor or sequence of tensors.

        Returns:
            Raw head outputs ``[B,N,K,pred_len,C]``, where ``C`` is defined
            by the configured prediction head.
        """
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
        return torch.stack(
            [self.generator(inputs, user_noise=noise) for noise in noises], dim=2
        )

    def discriminate(self, inputs, future_trajectory, future_mask):
        """Score real or generated observed-plus-future trajectories.

        Args:
            inputs: Inputs containing observations and masks.
            future_trajectory: Future representation ``[B,N,T,2]``.
            future_mask: Valid future steps ``[B,N,T]``.

        Returns:
            Per-agent logits ``[B,N]``.
        """
        complete = torch.cat(
            [inputs["observation"], future_trajectory], dim=2
        )
        complete_mask = torch.cat(
            [inputs["observation_mask"].to(dtype=torch.bool), future_mask],
            dim=2,
        )
        return self.discriminator(complete, complete_mask)

    def postprocess(self, raw_output, model_input):
        """Convert raw head outputs into world trajectories.

        Args:
            raw_output: Head outputs ``[B,N,K,T,C]``.
            model_input: Inputs containing final observed positions.

        Returns:
            Unified prediction dictionary in world coordinates.
        """
        prediction = {
            "trajectories": self.prediction_head.position(raw_output),
            "probabilities": None,
            "covariances": self.prediction_head.covariance(raw_output),
        }
        return self.postprocessor.process(
            prediction,
            model_input["last_position"],
        )

    @classmethod
    def _move_to_device(cls, value, device):
        """Move nested input tensors to a device.

        Args:
            value: Tensor or nested container.
            device: Destination device.

        Returns:
            Device-moved value.
        """
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: cls._move_to_device(item, device) for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._move_to_device(item, device) for item in value]
        return value

    @torch.no_grad()
    def predict(self, samples):
        """Predict sampled futures for a scene batch or canonical sample.

        Args:
            samples: SceneLoader batch or canonical scene sample.

        Returns:
            Public scene prediction dictionary.
        """
        model_batch = self.preprocess(self.prepare_batch(samples))
        inputs = self._move_to_device(
            model_batch["input"],
            next(self.parameters()).device,
        )
        was_training = self.training
        self.eval()
        raw_output = self.forward(inputs, num_samples=self.num_samples)
        output = self.postprocess(raw_output, inputs)
        self.train(was_training)
        valid_agents = inputs["agent_mask"]
        prediction = {
            "trajectories": output["trajectories"][valid_agents],
            "probabilities": None,
            "covariances": (
                None
                if output["covariances"] is None
                else output["covariances"][valid_agents]
            ),
            "track_ids": [
                track_id
                for scene_track_ids in model_batch["metadata"]["track_ids"]
                for track_id in scene_track_ids
            ],
        }
        return self._move_to_device(prediction, torch.device("cpu"))
