#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Direct and autoregressive GANs with optional scene context."""

import math

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import AutoregressiveLSTMDecoder, DirectMLPDecoder


def _classifier(input_dim, hidden_dim, batch_norm, dropout):
    """Build a real/fake logit classifier.

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden feature dimension.
        batch_norm: Whether to normalize hidden features.
        dropout: Hidden dropout probability.

    Returns:
        Sequential binary-logit classifier.
    """
    layers = [nn.Linear(int(input_dim), int(hidden_dim))]
    if batch_norm:
        layers.append(nn.BatchNorm1d(int(hidden_dim)))
    layers.append(nn.ReLU())
    if float(dropout) > 0.0:
        layers.append(nn.Dropout(float(dropout)))
    layers.append(nn.Linear(int(hidden_dim), 1))
    return nn.Sequential(*layers)


class _SequenceEncoder(nn.Module):
    """Encode masked two-dimensional displacement sequences."""

    def __init__(self, hidden_dim):
        """Initialize the recurrent encoder.

        Args:
            hidden_dim: Recurrent hidden dimension.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self._validate_parameters()
        self.cell = nn.LSTMCell(2, self.hidden_dim)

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
        """Encode a padded sequence while ignoring invalid steps.

        Args:
            displacements: Tensor ``[B,N,T,2]``.
            step_mask: Boolean tensor ``[B,N,T]``.

        Returns:
            Final hidden states ``[B,N,H]``.
        """
        batch_size, num_agents, steps = displacements.shape[:3]
        hidden = displacements.new_zeros(batch_size, num_agents, self.hidden_dim)
        cell = torch.zeros_like(hidden)
        for timestep in range(steps):
            next_hidden, next_cell = self.cell(
                displacements[:, :, timestep].reshape(-1, 2),
                (hidden.reshape(-1, self.hidden_dim), cell.reshape(-1, self.hidden_dim)),
            )
            next_hidden = next_hidden.view(batch_size, num_agents, self.hidden_dim)
            next_cell = next_cell.view(batch_size, num_agents, self.hidden_dim)
            update = step_mask[:, :, timestep].unsqueeze(-1)
            hidden = torch.where(update, next_hidden, hidden)
            cell = torch.where(update, next_cell, cell)
        return hidden


class _ContextGenerator(nn.Module):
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
            raise ValueError("noise_dim must be positive and smaller than decoder_hidden_dim.")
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
            noise = torch.as_tensor(user_noise, dtype=reference.dtype, device=reference.device)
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


class _ContextDiscriminator(nn.Module):
    """Classify complete trajectories without privileged scene context."""

    def __init__(self, hidden_dim, mlp_dim, batch_norm, dropout):
        """Initialize recurrent sequence encoder and classifier.

        Args:
            hidden_dim: Recurrent hidden dimension.
            mlp_dim: Classifier hidden dimension.
            batch_norm: Whether to normalize classifier features.
            dropout: Classifier dropout probability.

        Returns:
            None.
        """
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.encoder = _SequenceEncoder(self.hidden_dim)
        self.classifier = _classifier(self.hidden_dim, mlp_dim, batch_norm, dropout)

    def forward(self, displacements, step_mask):
        """Produce per-agent real/fake logits.

        Args:
            displacements: Complete displacement sequences ``[B,N,T,2]``.
            step_mask: Valid sequence steps ``[B,N,T]``.

        Returns:
            Logits ``[B,N]``.
        """
        hidden = self.encoder(displacements, step_mask)
        valid = step_mask.any(dim=-1)
        logits = hidden.new_zeros(hidden.shape[:2])
        if valid.any():
            logits[valid] = self.classifier(hidden[valid]).squeeze(-1)
        return logits


class _ContextGANBase(BaseModel):
    """Shared scene contract for sibling direct and autoregressive ContextGANs.

    The generator owns all learned motion, map, and interaction encoders so
    adversarial generator optimization updates every conditioning branch. The
    discriminator sees only observed-plus-future motion, avoiding privileged
    context and retaining the existing adversarial trainer contract.
    """

    scene_joint_evaluation = True
    autoregressive = False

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
        map_preprocessor=None,
        map_encoder=None,
        interaction_preprocessor=None,
        interaction_encoder=None,
    ):
        """Initialize the contextual generator and trajectory discriminator.

        Args:
            prediction_head: Point displacement head.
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
            batch_norm: Whether discriminator classifier uses normalization.
            dropout: Discriminator classifier dropout.
            num_samples: Number of futures returned by prediction.
            preprocessor: Displacement preprocessor.
            postprocessor: Absolute-trajectory postprocessor.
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
        self.batch_norm = bool(batch_norm)
        self.dropout = float(dropout)
        self.num_samples = int(num_samples)
        self._validate_parameters(
            prediction_head, trajectory_encoder, map_encoder, interaction_encoder
        )
        self.generator = _ContextGenerator(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            map_encoder=map_encoder,
            interaction_encoder=interaction_encoder,
            pred_len=self.pred_len,
            decoder_hidden_dim=self.decoder_hidden_dim,
            noise_dim=self.noise_dim,
            noise_type=self.noise_type,
            noise_mix_type=self.noise_mix_type,
            autoregressive=self.autoregressive,
        )
        self.discriminator = _ContextDiscriminator(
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
        if prediction_head is None or int(prediction_head.output_dim) != 2:
            raise ValueError("ContextGAN supports only the point head.")
        if trajectory_encoder is None:
            raise ValueError("ContextGAN requires a trajectory_encoder.")
        if int(trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError("trajectory_encoder.input_dim must match input_dim.")
        if (self.map_preprocessor is None) != (map_encoder is None):
            raise ValueError("Map preprocessor and encoder must be configured together.")
        if (self.interaction_preprocessor is None) != (interaction_encoder is None):
            raise ValueError("Interaction components must be configured together.")
        if self.obs_len < 2 or self.pred_len <= 0 or self.input_dim != 2:
            raise ValueError("ContextGAN requires obs_len>=2, pred_len>0, input_dim=2.")
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")

    @property
    def trajectory_encoder(self):
        """Expose the generator-owned trajectory encoder.

        Args:
            None.

        Returns:
            Registered trajectory encoder.
        """
        return self.generator.trajectory_encoder

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect selected objects and original scene indices.

        Args:
            batch: Scene-layout loader batch.

        Returns:
            Tuple ``(raw_scenes, scenes, selected_indices)``.
        """
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        raw = [sample.get("objects", []) if isinstance(sample, dict) else [] for sample in samples]
        if len(raw) != len(scenes):
            raw = scenes
        selected = batch.get("selected_indices")
        if selected is None:
            selected = [list(range(len(scene))) for scene in scenes]
        return raw, scenes, selected

    def _collect_agent_tensors(self, scenes, batch_size, max_agents):
        """Preprocess selected agents into padded scene tensors.

        Args:
            scenes: Selected objects grouped by scene.
            batch_size: Number of scenes.
            max_agents: Padded agent dimension.

        Returns:
            Dictionary of trajectory tensors and masks.
        """
        tensors = {
            "obs_disp": torch.zeros(batch_size, max_agents, self.obs_len - 1, 2),
            "obs_mask": torch.zeros(batch_size, max_agents, self.obs_len, dtype=torch.bool),
            "last_position": torch.zeros(batch_size, max_agents, 2),
            "future_traj": torch.zeros(batch_size, max_agents, self.pred_len, 2),
            "future_disp": torch.zeros(batch_size, max_agents, self.pred_len, 2),
            "future_mask": torch.zeros(batch_size, max_agents, self.pred_len, dtype=torch.bool),
            "agent_mask": torch.zeros(batch_size, max_agents, dtype=torch.bool),
            "target_agent": torch.zeros(batch_size, max_agents, dtype=torch.bool),
        }
        for scene_index, objects in enumerate(scenes):
            for agent_index, obj in enumerate(objects):
                processed = self.preprocessor.process(
                    past_traj=obj.get("past_traj", []),
                    current_state=obj.get("current_state"),
                    future_traj=obj.get("future_traj"),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue
                for key in ("obs_disp", "obs_mask", "last_position"):
                    tensors[key][scene_index, agent_index] = processed[key]
                if "future_disp" in processed:
                    for key in ("future_traj", "future_disp", "future_mask"):
                        tensors[key][scene_index, agent_index] = processed[key]
                tensors["agent_mask"][scene_index, agent_index] = True
                tensors["target_agent"][scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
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
                len(per_scene), max_agents, *reference.shape[1:],
                dtype=reference.dtype, device=reference.device,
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

    def _prepare_map_features(self, scenes, samples, max_agents):
        """Build optional per-agent map features.

        Args:
            scenes: Selected object lists.
            samples: Raw scene samples.
            max_agents: Padded agent dimension.

        Returns:
            Batched map features or ``None``.
        """
        if self.map_preprocessor is None:
            return None
        per_scene = []
        for scene_index, objects in enumerate(scenes):
            sample = samples[scene_index] if scene_index < len(samples) else {}
            features = self.map_preprocessor.process_sample(
                sample if isinstance(sample, dict) else {}, objects=objects
            )
            tensors = {key: value for key, value in features.items() if torch.is_tensor(value)}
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
                displacements=tensors["obs_disp"][scene_index, :count, -1],
            )
            per_scene.append({key: value for key, value in features.items() if torch.is_tensor(value)})
        return self._batch_features(per_scene, tensors["agent_mask"].size(1), "Interaction")

    @staticmethod
    def _build_metadata(batch, raw, scenes, selected, num_agents):
        """Build scene-to-object prediction alignment metadata.

        Args:
            batch: Original loader batch.
            raw: Original scene object lists.
            scenes: Selected object lists.
            selected: Selected original indices.
            num_agents: Selected-agent counts.

        Returns:
            Metadata dictionary.
        """
        return {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [[obj.get("track_id") for obj in scene] for scene in scenes],
            "class_names": [[obj.get("agent_class", obj.get("class", "unknown")) for obj in scene] for scene in scenes],
            "selected_indices": selected,
            "num_agents": num_agents,
            "num_objects": [len(scene) for scene in raw],
        }

    def preprocess(self, batch):
        """Convert a scene-layout batch into GAN inputs and targets.

        Args:
            batch: Raw scene-layout batch.

        Returns:
            Batch copy containing input, output, and metadata dictionaries.
        """
        if not isinstance(batch, dict) or batch.get("layout") != "scene":
            raise ValueError("ContextGAN expects a scene-layout dictionary.")
        raw, scenes, selected = self._collect_scene_objects(batch)
        batch_size = len(scenes)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        tensors = self._collect_agent_tensors(scenes, batch_size, max_agents)
        num_agents = [len(scene) for scene in scenes]
        model_input = {
            "obs_disp": tensors["obs_disp"],
            "obs_mask": tensors["obs_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "context_mask": tensors["agent_mask"],
            "pred_len": self.pred_len,
        }
        map_features = self._prepare_map_features(
            scenes, batch.get("samples", []), max_agents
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
        result = dict(batch)
        result["input"] = model_input
        result["output"] = {
            "target": tensors["future_traj"],
            "target_disp": tensors["future_disp"],
            "mask": training_mask,
            "future_mask": tensors["future_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": tensors["agent_mask"],
            "target_agent": tensors["target_agent"],
        }
        result["metadata"] = self._build_metadata(
            batch, raw, scenes, selected, num_agents
        )
        return result

    def forward(self, inputs, num_samples=1, user_noise=None):
        """Generate one or more future displacement samples.

        Args:
            inputs: Preprocessed model inputs.
            num_samples: Number of independent latent draws.
            user_noise: Optional tensor or sequence of tensors.

        Returns:
            Displacements ``[B,N,K,pred_len,2]``.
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

    def discriminate(self, inputs, future_displacements, future_mask):
        """Score real or generated observed-plus-future trajectories.

        Args:
            inputs: Inputs containing observations and masks.
            future_displacements: Future displacements ``[B,N,T,2]``.
            future_mask: Valid future steps ``[B,N,T]``.

        Returns:
            Per-agent logits ``[B,N]``.
        """
        obs_mask = inputs["obs_mask"].to(dtype=torch.bool)
        observed_step_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        complete = torch.cat([inputs["obs_disp"], future_displacements], dim=2)
        complete_mask = torch.cat([observed_step_mask, future_mask], dim=2)
        return self.discriminator(complete, complete_mask)

    def postprocess(self, raw_output, model_input):
        """Integrate displacement samples into world trajectories.

        Args:
            raw_output: Displacement samples ``[B,N,K,T,2]``.
            model_input: Inputs containing final observed positions.

        Returns:
            Absolute trajectory samples.
        """
        return self.postprocessor.process(raw_output, model_input["last_position"])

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
            return {key: cls._move_to_device(item, device) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._move_to_device(item, device) for item in value]
        return value

    @torch.no_grad()
    def predict(self, sample):
        """Predict sampled futures for one raw scene dictionary.

        Args:
            sample: Scene containing objects and optional map data.

        Returns:
            Public scene prediction dictionary.
        """
        if not isinstance(sample, dict):
            raise TypeError("ContextGAN.predict expects a scene dictionary.")
        batch = self.preprocess({
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        })
        inputs = self._move_to_device(batch["input"], next(self.parameters()).device)
        was_training = self.training
        self.eval()
        displacements = self.forward(inputs, num_samples=self.num_samples)
        trajectories = self.postprocess(displacements, inputs)
        self.train(was_training)
        mask = inputs["agent_mask"].to(trajectories.dtype)
        trajectories = trajectories * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        probabilities = torch.full(
            trajectories.shape[:-2],
            1.0 / self.num_samples,
            dtype=trajectories.dtype,
            device=trajectories.device,
        ) * mask.unsqueeze(-1)
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": None,
        }


class DirectContextGAN(_ContextGANBase):
    """ContextGAN that predicts every future displacement simultaneously."""


class AutoregressiveContextGAN(_ContextGANBase):
    """ContextGAN that predicts and feeds back one displacement at a time."""

    autoregressive = True
