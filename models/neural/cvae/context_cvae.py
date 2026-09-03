#!/usr/bin/env python3
"""Direct conditional VAE with optional map and interaction context."""

import math

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from models.base_model import BaseModel
from models.components.heads import GMMTrajectoryHead, PointHead
from models.components.trajectory import MLPDecoder
from utils.neural import build_mlp


class ContextCVAE(BaseModel):
    """Direct scene-level CVAE with independently optional context branches.

    A registered trajectory encoder represents each valid agent's past.
    Optional map tokens are pooled with target-conditioned attention, and
    optional interaction features are encoded into one vector per agent. The
    available representations are fused into the condition used by both the
    learned prior ``p(z | context)`` and posterior
    ``q(z | context, future)``.

    Training draws one posterior sample and directly reconstructs the complete
    future sequence. For a point head, public inference draws ``num_modes``
    latent values from the prior. For a GMM head, one latent decode produces
    ``num_modes`` learned mixture components and their probabilities. Map and
    interaction components can each be absent, present alone, or together.

    The model uses the scene dataloader and the configured trajectory
    representation.
    Padded agents and padded sequence steps are masked throughout. Only valid
    target agents contribute reconstruction and KL losses; non-target agents
    remain available as interaction context.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        map_encoder,
        obs_len,
        pred_len,
        input_dim,
        embedding_dim,
        hidden_dim,
        num_layers,
        dropout,
        latent_dim,
        num_modes,
        min_latent_log_variance,
        max_latent_log_variance,
        decoder_hidden_dim,
        decoder_num_layers,
        preprocessor,
        map_preprocessor,
        interaction_preprocessor,
        interaction_encoder,
        postprocessor,
    ):
        """Initialize composed motion, context, latent, and decoder modules.

        Args:
            prediction_head: Converts decoder features to trajectory values.
            trajectory_encoder: Encodes the masked past of each agent.
            map_encoder: Optional encoder returning map tokens and masks.
            obs_len: Number of observed positions.
            pred_len: Number of future positions.
            input_dim: Coordinate or displacement feature dimension.
            embedding_dim: Trajectory input-embedding dimension.
            hidden_dim: Motion, future, fusion, and decoder feature dimension.
            num_layers: Number of stacked trajectory LSTM layers.
            dropout: LSTM and decoder hidden-layer dropout probability.
            latent_dim: Dimension of the conditional latent variable.
            num_modes: Number of prior hypotheses returned during inference.
            min_latent_log_variance: Lower latent log-variance clamp.
            max_latent_log_variance: Upper latent log-variance clamp.
            decoder_hidden_dim: Hidden dimension of the direct decoder MLP.
            decoder_num_layers: Number of direct decoder linear layers.
            preprocessor: Per-agent trajectory preprocessor.
            map_preprocessor: Optional per-scene map feature preprocessor.
            interaction_preprocessor: Optional per-scene interaction builder.
            interaction_encoder: Optional per-agent interaction encoder.
            postprocessor: Converts predictions to absolute trajectories.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.map_encoder = map_encoder
        self.map_preprocessor = map_preprocessor
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.latent_dim = int(latent_dim)
        self.num_modes = int(num_modes)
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

        self.map_dim = (
            0 if self.map_encoder is None else int(self.map_encoder.embedding_dim)
        )
        self.interaction_dim = (
            0
            if self.interaction_encoder is None
            else int(self.interaction_encoder.embedding_dim)
        )
        self.map_query = (
            None
            if self.map_encoder is None
            else nn.Linear(self.hidden_dim, self.map_dim)
        )
        self.map_key = (
            None
            if self.map_encoder is None
            else nn.Linear(self.map_dim + 2, self.map_dim)
        )
        context_dim = self.map_dim + self.interaction_dim
        self.context_fusion = (
            None
            if context_dim == 0
            else nn.Sequential(
                nn.Linear(self.hidden_dim + context_dim, self.hidden_dim),
                nn.ReLU(),
            )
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

    def set_num_modes(self, num_modes):
        """Set point samples or validate GMM top-mode selection."""
        num_modes = int(num_modes)
        if num_modes <= 0:
            raise ValueError("num_modes must be positive.")
        if self.trajectory_level_head:
            if num_modes > self.num_modes:
                raise ValueError(
                    f"num_modes={num_modes} exceeds the {self.num_modes} "
                    "modes learned by the GMM head."
                )
            return
        self.num_modes = num_modes

    def _validate_parameters(self):
        """Validate configured ContextCVAE parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError("ContextCVAE requires a prediction_head.")
        if not isinstance(self.prediction_head, (PointHead, GMMTrajectoryHead)):
            raise TypeError("ContextCVAE supports only point and GMM heads.")
        if self.trajectory_level_head:
            if self.input_dim != 2:
                raise ValueError("GMM head requires ContextCVAE input_dim=2.")
            if int(self.prediction_head.pred_len) != self.pred_len:
                raise ValueError(
                    "GMM head pred_len must match ContextCVAE pred_len."
                )
            if int(self.prediction_head.num_modes) != self.num_modes:
                raise ValueError(
                    "GMM head num_modes must match ContextCVAE num_modes."
                )
        else:
            if not callable(getattr(self.prediction_head, "position", None)):
                raise TypeError(
                    "ContextCVAE prediction_head must expose position()."
                )
            if not callable(getattr(self.prediction_head, "covariance", None)):
                raise TypeError(
                    "ContextCVAE prediction_head must expose covariance()."
                )
        if self.trajectory_encoder is None:
            raise ValueError("ContextCVAE requires a trajectory_encoder.")
        if int(self.trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError(
                "trajectory_encoder.input_dim must match model input_dim."
            )
        encoder_obs_len = getattr(
            self.trajectory_encoder,
            "obs_len",
            None,
        )
        if (
            encoder_obs_len is not None
            and int(encoder_obs_len)
            != self.obs_len + int(self.preprocessor.sequence_length_offset)
        ):
            raise ValueError(
                "trajectory_encoder.obs_len does not match preprocessing."
            )
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError(
                "ContextCVAE requires trajectory pre- and postprocessors."
            )
        if (self.map_encoder is None) != (self.map_preprocessor is None):
            raise ValueError(
                "ContextCVAE map_preprocessor and map_encoder must be "
                "configured together."
            )
        if (self.interaction_encoder is None) != (
            self.interaction_preprocessor is None
        ):
            raise ValueError(
                "ContextCVAE interaction_preprocessor and interaction_encoder "
                "must be configured together."
            )
        if self.latent_dim < 1 or self.num_modes < 1:
            raise ValueError("latent_dim and num_modes must be positive.")
        if self.min_latent_log_variance > self.max_latent_log_variance:
            raise ValueError(
                "min_latent_log_variance must not exceed "
                "max_latent_log_variance."
            )
        if self.map_encoder is None:
            return
        for parameter in ("num_points", "num_routes", "max_segments"):
            encoder_value = getattr(self.map_encoder, parameter, None)
            preprocessor_value = getattr(
                self.map_preprocessor,
                parameter,
                None,
            )
            if (
                encoder_value is not None
                and preprocessor_value is not None
                and int(encoder_value) != int(preprocessor_value)
            ):
                raise ValueError(
                    f"map_encoder.{parameter} must match "
                    f"map_preprocessor.{parameter}."
                )

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample."""
        if not isinstance(samples, dict):
            raise TypeError(
                "ContextCVAE expects a scene-layout batch or one canonical sample."
            )
        if samples.get("layout") == "scene":
            return samples

        objects = samples.get("objects")
        if not isinstance(objects, (list, tuple)):
            raise TypeError("A canonical sample must contain an objects list.")
        selected_indices = [
            index
            for index, obj in enumerate(objects)
            if "use_as_past" not in obj or bool(obj["use_as_past"])
        ]
        selected_objects = [objects[index] for index in selected_indices]
        if not selected_objects:
            raise ValueError("The canonical sample contains no usable objects.")

        sample_id = samples.get("sample_id", samples.get("scenario_id"))
        return {
            "layout": "scene",
            "samples": [samples],
            "objects": [selected_objects],
            "selected_indices": [selected_indices],
            "num_objects": [len(objects)],
            "num_agents": [len(selected_objects)],
            "sample_ids": [sample_id],
            "scenario_ids": [samples.get("scenario_id")],
            "scene_ids": [samples.get("scene_id")],
        }

    def preprocess(self, batch):
        """Convert a scene-layout batch into model and training tensors.

        Args:
            batch: Scene dictionary containing per-scene ``objects`` and
                corresponding raw ``samples``.

        Returns:
            A copy of ``batch`` with ``input``, ``output``, and ``metadata``
            dictionaries.
        """
        if not isinstance(batch, dict):
            raise TypeError("ContextCVAE.preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("ContextCVAE expects the scene layout.")

        raw_scenes, scenes, selected_indices = self._collect_scene_objects(
            batch
        )
        batch_size = len(scenes)
        max_agents = max(
            max((len(objects) for objects in scenes), default=0),
            1,
        )
        tensors, agent_mask, target_agent = self._collect_agent_tensors(
            scenes,
            batch_size,
            max_agents,
        )
        num_agents = [len(objects) for objects in scenes]
        map_features = self._prepare_map_features(
            scenes,
            batch,
            max_agents,
        )
        interaction_features = self._prepare_interaction_features(
            tensors["last_position"],
            tensors["obs_disp"],
            agent_mask,
            num_agents,
        )

        model_input = {
            "obs_traj": tensors["obs_traj"],
            "obs_disp": tensors["obs_disp"],
            "obs_mask": tensors["obs_mask"],
            "observation": tensors[self.preprocessor.observation_field],
            "observation_mask": self._observation_mask(tensors["obs_mask"]),
            "future": tensors[self.preprocessor.target_field],
            "future_mask": tensors["future_mask"],
            "agent_mask": agent_mask,
            "target_agent": target_agent,
            "last_position": tensors["last_position"],
            "pred_len": self.pred_len,
        }
        if map_features is not None:
            model_input["map_features"] = map_features
        if interaction_features is not None:
            model_input["interaction_features"] = interaction_features

        training_mask = (
            tensors["future_mask"]
            & agent_mask.unsqueeze(-1)
            & target_agent.unsqueeze(-1)
        )
        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = {
            "target": tensors[self.preprocessor.target_field],
            "mask": training_mask,
            "future_traj": tensors["future_traj"],
            "future_disp": tensors["future_disp"],
            "future_mask": tensors["future_mask"],
            "last_position": tensors["last_position"],
            "target_agent": target_agent,
            "agent_mask": agent_mask,
        }
        model_batch["metadata"] = self._build_metadata(
            batch,
            raw_scenes,
            scenes,
            selected_indices,
            num_agents,
        )
        return model_batch

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect loader-selected objects and their source indices.

        Args:
            batch: Scene-layout batch.

        Returns:
            ``(raw_scenes, selected_scenes, selected_indices)``.
        """
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        raw_scenes = [
            sample.get("objects", []) if isinstance(sample, dict) else []
            for sample in samples
        ]
        if len(raw_scenes) != len(scenes):
            raw_scenes = scenes
        selected_indices = batch.get("selected_indices")
        if selected_indices is None:
            selected_indices = [
                list(range(len(objects))) for objects in scenes
            ]
        return raw_scenes, scenes, selected_indices

    def _collect_agent_tensors(self, scenes, batch_size, max_agents):
        """Preprocess agents into padded scene tensors.

        Args:
            scenes: Selected object dictionaries grouped by scene.
            batch_size: Number of scenes.
            max_agents: Shared padded agent dimension.

        Returns:
            ``(trajectory_tensors, agent_mask, target_agent_mask)``.
        """
        tensors = {
            "obs_traj": torch.zeros(
                batch_size, max_agents, self.obs_len, self.input_dim
            ),
            "obs_disp": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len - 1,
                self.input_dim,
            ),
            "obs_mask": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len,
                dtype=torch.bool,
            ),
            "last_position": torch.zeros(
                batch_size, max_agents, self.input_dim
            ),
            "future_traj": torch.zeros(
                batch_size, max_agents, self.pred_len, self.input_dim
            ),
            "future_disp": torch.zeros(
                batch_size, max_agents, self.pred_len, self.input_dim
            ),
            "future_mask": torch.zeros(
                batch_size,
                max_agents,
                self.pred_len,
                dtype=torch.bool,
            ),
        }
        agent_mask = torch.zeros(
            batch_size,
            max_agents,
            dtype=torch.bool,
        )
        target_agent = torch.zeros_like(agent_mask)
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
                self._assign_agent_features(
                    tensors,
                    scene_index,
                    agent_index,
                    processed,
                )
                agent_mask[scene_index, agent_index] = True
                target_agent[scene_index, agent_index] = bool(
                    obj["target_agent"]
                )
        return tensors, agent_mask, target_agent

    @staticmethod
    def _assign_agent_features(
        tensors,
        scene_index,
        agent_index,
        processed,
    ):
        """Copy one preprocessed agent into its padded tensor slot.

        Args:
            tensors: Destination trajectory tensor dictionary.
            scene_index: Destination scene index.
            agent_index: Destination agent index.
            processed: Per-agent preprocessor result.

        Returns:
            None.
        """
        for key in ("obs_traj", "obs_mask", "last_position"):
            tensors[key][scene_index, agent_index] = processed[key]
        if "obs_disp" in processed:
            obs_disp = processed["obs_disp"]
        else:
            obs_disp = processed["obs_traj"][1:] - processed["obs_traj"][:-1]
        tensors["obs_disp"][scene_index, agent_index] = obs_disp
        if "future_mask" in processed:
            tensors["future_mask"][scene_index, agent_index] = processed[
                "future_mask"
            ]
            for key in ("future_traj", "future_disp"):
                if key in processed:
                    tensors[key][scene_index, agent_index] = processed[key]

    def _observation_mask(self, position_mask):
        """Return the mask matching the configured observation representation."""
        if int(self.preprocessor.sequence_length_offset) == -1:
            return position_mask[..., 1:] & position_mask[..., :-1]
        return position_mask

    @staticmethod
    def _build_metadata(
        batch,
        raw_scenes,
        scenes,
        selected_indices,
        num_agents,
    ):
        """Build prediction-alignment metadata.

        Args:
            batch: Original scene-layout batch.
            raw_scenes: Original object lists.
            scenes: Loader-selected object lists.
            selected_indices: Selected positions in each original scene.
            num_agents: Selected agent count per scene.

        Returns:
            Metadata containing identifiers and object alignment.
        """
        return {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [
                [obj.get("track_id") for obj in objects]
                for objects in scenes
            ],
            "class_names": [
                [
                    obj.get("agent_class", obj.get("class", "unknown"))
                    for obj in objects
                ]
                for objects in scenes
            ],
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": [len(objects) for objects in raw_scenes],
        }

    @staticmethod
    def _batch_features(per_scene, max_agents, label):
        """Pad and stack per-scene feature dictionaries.

        Args:
            per_scene: Tensor dictionaries with an agent-leading dimension.
            max_agents: Shared padded agent dimension.
            label: Feature family used in error messages.

        Returns:
            Feature dictionary with tensors shaped ``[B, max_agents, ...]``.
        """
        if not per_scene:
            raise ValueError("ContextCVAE cannot batch empty scenes.")
        keys = tuple(sorted(per_scene[0]))
        batched = {}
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
                    raise ValueError(
                        f"{label} tensor keys must match across scenes."
                    )
                value = features[key]
                if value.shape[1:] != reference.shape[1:]:
                    raise ValueError(
                        f"{label} feature {key!r} has inconsistent shape."
                    )
                count = min(max_agents, int(value.shape[0]))
                output[scene_index, :count] = value[:count]
            batched[key] = output
        return batched

    def _prepare_map_features(self, scenes, batch, max_agents):
        """Build optional map features for selected agents.

        Args:
            scenes: Selected object lists.
            batch: Scene batch containing raw samples and stable identities.
            max_agents: Shared padded agent dimension.

        Returns:
            Batched map tensors, or ``None`` when map context is disabled.
        """
        if self.map_preprocessor is None:
            return None
        samples = batch.get("samples", [])
        namespace = batch.get("cache_namespace")
        per_scene = []
        for scene_index, objects in enumerate(scenes):
            sample = (
                samples[scene_index]
                if scene_index < len(samples)
                else {}
            )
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
                key: value
                for key, value in features.items()
                if torch.is_tensor(value)
            }
            tensors.pop("target_headings", None)
            per_scene.append(tensors)
        return self._batch_features(per_scene, max_agents, "Map")

    def _prepare_interaction_features(
        self,
        last_position,
        obs_disp,
        agent_mask,
        num_agents,
    ):
        """Build optional interaction features for selected agents.

        Args:
            last_position: Positions shaped ``[B, N, input_dim]``.
            obs_disp: Observed displacements shaped ``[B, N, T, input_dim]``.
            agent_mask: Valid-agent mask shaped ``[B, N]``.
            num_agents: Unpadded selected-agent counts.

        Returns:
            Batched interaction tensors, or ``None`` when disabled.
        """
        if self.interaction_preprocessor is None:
            return None
        per_scene = []
        for scene_index, count in enumerate(num_agents):
            features = self.interaction_preprocessor(
                positions=last_position[scene_index, :count],
                agent_mask=agent_mask[scene_index, :count],
                displacements=obs_disp[scene_index, :count, -1],
            )
            per_scene.append(
                {
                    key: value
                    for key, value in features.items()
                    if torch.is_tensor(value)
                }
            )
        return self._batch_features(
            per_scene,
            last_position.size(1),
            "Interaction",
        )

    def _encode_sequence(self, sequence, mask, embedding, encoder):
        """Encode masked ``[B, N, T, D]`` sequences per agent.

        Args:
            sequence: Sequence tensor shaped ``[B, N, T, input_dim]``.
            mask: Boolean validity mask shaped ``[B, N, T]``.
            embedding: Per-step embedding module.
            encoder: LSTM sequence encoder.

        Returns:
            Final hidden features shaped ``[B, N, hidden_dim]``.
        """
        if sequence.dim() != 4 or sequence.size(-1) != self.input_dim:
            raise ValueError(
                "ContextCVAE sequence must have shape [B, N, T, input_dim]."
            )
        if mask is None:
            mask = torch.ones(
                sequence.shape[:3],
                dtype=torch.bool,
                device=sequence.device,
            )
        else:
            mask = mask.to(device=sequence.device, dtype=torch.bool)
        if mask.shape != sequence.shape[:3]:
            raise ValueError("ContextCVAE sequence mask has the wrong shape.")

        batch_size, num_agents, steps = sequence.shape[:3]
        flat_sequence = sequence.reshape(
            batch_size * num_agents,
            steps,
            self.input_dim,
        )
        flat_mask = mask.reshape(batch_size * num_agents, steps)
        lengths = flat_mask.sum(dim=-1)
        valid_rows = lengths > 0
        output = sequence.new_zeros(
            batch_size * num_agents,
            self.hidden_dim,
        )
        if not valid_rows.any():
            return output.view(batch_size, num_agents, self.hidden_dim)

        indices = valid_rows.nonzero(as_tuple=False).squeeze(-1)
        selected_sequence = flat_sequence[indices]
        selected_mask = flat_mask[indices]
        selected_lengths = lengths[indices]
        compact = sequence.new_zeros(
            selected_sequence.size(0),
            steps,
            self.input_dim,
        )
        for row_index in range(selected_sequence.size(0)):
            values = selected_sequence[row_index][selected_mask[row_index]]
            compact[row_index, : values.size(0)] = values
        packed = pack_padded_sequence(
            embedding(compact),
            selected_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = encoder(packed)
        output = output.index_copy(0, indices, hidden[-1])
        return output.view(batch_size, num_agents, self.hidden_dim)

    def _encode_motion(self, inputs):
        """Encode valid observed trajectory features per agent.

        Args:
            inputs: Model input with observed trajectories and masks.

        Returns:
            Motion features shaped ``[B, N, hidden_dim]``.
        """
        observation = inputs["observation"]
        observation_mask = inputs.get("observation_mask")
        if observation_mask is None:
            observation_mask = torch.ones(
                observation.shape[:3],
                dtype=torch.bool,
                device=observation.device,
            )
        encoded = self.trajectory_encoder(
            observation,
            observation_mask,
        )
        return self.motion_projection(encoded)

    def _encode_map(self, motion, inputs):
        """Encode and attend to optional map tokens.

        Args:
            motion: Motion features shaped ``[B, N, hidden_dim]``.
            inputs: Model input containing optional map tensors.

        Returns:
            ``(map_context, map_attention)``, or ``(None, None)``.
        """
        if self.map_encoder is None:
            return None, None
        features = inputs.get("map_features")
        if not isinstance(features, dict):
            raise TypeError("inputs['map_features'] must be a dictionary.")
        encoded = self.map_encoder(**features)
        if not isinstance(encoded, tuple) or len(encoded) != 3:
            raise TypeError(
                "Map encoder must return "
                "(map_tokens, map_mask, map_positions)."
            )
        tokens, map_mask, positions = encoded
        agent_mask = inputs.get("agent_mask")
        if agent_mask is not None:
            map_mask = map_mask & agent_mask.to(
                device=map_mask.device,
                dtype=torch.bool,
            ).unsqueeze(-1)
        return self._attend_map(motion, tokens, map_mask, positions)

    def _attend_map(self, motion, tokens, map_mask, positions):
        """Pool map tokens with masked motion-conditioned attention.

        Args:
            motion: Motion queries shaped ``[B, N, hidden_dim]``.
            tokens: Map tokens shaped ``[B, N, P, map_dim]``.
            map_mask: Valid-map mask shaped ``[B, N, P]``.
            positions: Map-token positions shaped ``[B, N, P, 2]``.

        Returns:
            Map context ``[B, N, map_dim]`` and attention ``[B, N, P]``.
        """
        map_mask = map_mask.to(device=tokens.device, dtype=torch.bool)
        positions = positions.to(device=tokens.device, dtype=tokens.dtype)
        query = self.map_query(motion).unsqueeze(-2)
        keys = self.map_key(torch.cat([tokens, positions], dim=-1))
        scores = (query * keys).sum(dim=-1) / math.sqrt(self.map_dim)
        scores = scores.masked_fill(
            ~map_mask,
            torch.finfo(scores.dtype).min,
        )
        weights = torch.softmax(scores, dim=-1)
        weights = weights * map_mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1.0)
        context = (weights.unsqueeze(-1) * tokens).sum(dim=-2)
        return torch.nan_to_num(context), torch.nan_to_num(weights)

    def _encode_interaction(self, inputs, batch_size, num_agents):
        """Encode optional interaction features.

        Args:
            inputs: Model input containing optional interaction tensors.
            batch_size: Number of scenes.
            num_agents: Shared padded agent dimension.

        Returns:
            Features shaped ``[B, N, interaction_dim]``, or ``None``.
        """
        if self.interaction_encoder is None:
            return None
        features = inputs.get("interaction_features")
        if not isinstance(features, dict):
            raise TypeError(
                "inputs['interaction_features'] must be a dictionary."
            )
        context = self.interaction_encoder(features)
        if context.shape != (
            batch_size,
            num_agents,
            self.interaction_dim,
        ):
            raise ValueError(
                "Interaction encoder must return [B, N, interaction_dim]."
            )
        return context

    def _fuse_context(
        self,
        motion,
        map_context,
        interaction_context,
        agent_mask,
    ):
        """Fuse motion with every configured context representation.

        Args:
            motion: Motion features shaped ``[B, N, hidden_dim]``.
            map_context: Optional map features shaped ``[B, N, map_dim]``.
            interaction_context: Optional interaction features.
            agent_mask: Valid-agent mask shaped ``[B, N]``.

        Returns:
            Conditional features shaped ``[B, N, hidden_dim]``.
        """
        features = [motion]
        if map_context is not None:
            features.append(map_context)
        if interaction_context is not None:
            features.append(interaction_context)
        condition = (
            motion
            if self.context_fusion is None
            else self.context_fusion(torch.cat(features, dim=-1))
        )
        if agent_mask is not None:
            condition = condition * agent_mask.to(
                device=condition.device,
                dtype=condition.dtype,
            ).unsqueeze(-1)
        return condition

    def _project_latent_distribution(self, projection, features):
        """Project conditional features to Gaussian latent parameters.

        Args:
            projection: Projection producing mean and log-variance.
            features: Conditional feature tensor.

        Returns:
            ``(mean, clamped_log_variance)``.
        """
        mean, log_variance = projection(features).chunk(2, dim=-1)
        return mean, log_variance.clamp(
            self.min_latent_log_variance,
            self.max_latent_log_variance,
        )

    @staticmethod
    def _sample_latent(mean, log_variance):
        """Draw a differentiable diagonal-Gaussian sample.

        Args:
            mean: Gaussian mean.
            log_variance: Gaussian log-variance matching ``mean``.

        Returns:
            Reparameterized sample matching ``mean`` in shape.
        """
        noise = torch.randn_like(mean)
        return mean + noise * torch.exp(0.5 * log_variance)

    def _compute_latent_distributions(
        self,
        condition,
        future=None,
        future_mask=None,
    ):
        """Compute the conditional prior and optional future posterior.

        Args:
            condition: Fused condition shaped ``[B, N, hidden_dim]``.
            future: Optional future representation ``[B, N, T, D]``.
            future_mask: Optional future validity mask ``[B, N, T]``.

        Returns:
            Prior mean/log-variance and optional posterior mean/log-variance.
        """
        prior_mean, prior_log_variance = (
            self._project_latent_distribution(
                self.prior_projection,
                condition,
            )
        )
        if future is None:
            return prior_mean, prior_log_variance, None, None
        future_feature = self._encode_sequence(
            future,
            future_mask,
            self.future_embedding,
            self.future_encoder,
        )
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
        """Directly decode complete future sequences.

        Args:
            condition: Conditional features ending in ``hidden_dim``.
            latent: Latent values ending in ``latent_dim``.

        Returns:
            Head outputs ending in ``[pred_len, output_dim]``.
        """
        features = self.decoder(
            torch.cat([condition, latent], dim=-1)
        )
        if not self.trajectory_level_head:
            features = features.squeeze(-3)
        return self.prediction_head(features)

    def _encode_condition(self, inputs):
        """Encode and fuse all available past context.

        Args:
            inputs: Model-input dictionary.

        Returns:
            Fused condition and optional map-attention weights.
        """
        motion = self._encode_motion(inputs)
        map_context, map_attention = self._encode_map(motion, inputs)
        interaction = self._encode_interaction(
            inputs,
            motion.size(0),
            motion.size(1),
        )
        condition = self._fuse_context(
            motion,
            map_context,
            interaction,
            inputs.get("agent_mask"),
        )
        return condition, map_attention

    def forward(self, inputs):
        """Reconstruct futures and return loss-facing latent parameters.

        Args:
            inputs: Preprocessed scene inputs including trajectories, masks,
                and optional context features.

        Returns:
            Dictionary containing ``reconstruction``, target-only ``latent``
            parameters, and optional ``map_attention``.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError(
                "ContextCVAE pred_len must match its configured horizon."
            )
        condition, map_attention = self._encode_condition(inputs)
        future = inputs.get("future")
        future_mask = inputs.get("future_mask")
        distributions = self._compute_latent_distributions(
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
        elif self.training:
            posterior_sample = self._sample_latent(
                posterior_mean,
                posterior_log_variance,
            )
            if future_mask is None:
                latent = posterior_sample
            else:
                available = future_mask.any(dim=-1).unsqueeze(-1)
                latent = torch.where(
                    available,
                    posterior_sample,
                    prior_mean,
                )
        else:
            latent = (
                posterior_mean
                if posterior_mean is not None
                else prior_mean
            )

        reconstruction = self._decode(condition, latent)
        agent_mask = inputs.get("agent_mask")
        if agent_mask is not None and torch.is_tensor(reconstruction):
            reconstruction = reconstruction * agent_mask.to(
                device=reconstruction.device,
                dtype=reconstruction.dtype,
            ).unsqueeze(-1).unsqueeze(-1)

        latent_mask = (
            torch.ones(
                prior_mean.shape[:-1],
                dtype=torch.bool,
                device=prior_mean.device,
            )
            if agent_mask is None
            else agent_mask.to(device=prior_mean.device, dtype=torch.bool)
        )
        target_agent = inputs["target_agent"]
        if target_agent is not None:
            latent_mask = latent_mask & target_agent.to(
                device=prior_mean.device,
                dtype=torch.bool,
            )
        if future_mask is not None:
            latent_mask = latent_mask & future_mask.to(
                device=prior_mean.device,
                dtype=torch.bool,
            ).any(dim=-1)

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
            "map_attention": map_attention,
        }

    def postprocess(self, raw_output, model_input):
        """Convert reconstructed outputs into absolute distributions.

        Args:
            raw_output: Forward dictionary or reconstruction tensor.
            model_input: Input dictionary containing ``last_position``.

        Returns:
            Reconstruction in the postprocessed coordinate system.
        """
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

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move nested tensors to a device.

        Args:
            value: Tensor or nested dictionary, list, or tuple.
            device: Destination PyTorch device.

        Returns:
            Value with every contained tensor on ``device``.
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

    def _sample_prior(self, prior_mean, prior_log_variance):
        """Return the prior mean followed by independent prior samples."""
        sample_count = 1 if self.trajectory_level_head else self.num_modes
        mean = prior_mean.unsqueeze(-2)
        if sample_count == 1:
            return mean
        samples = self._sample_latent(
            prior_mean.unsqueeze(-2).expand(
                *prior_mean.shape[:-1], sample_count - 1, self.latent_dim
            ),
            prior_log_variance.unsqueeze(-2).expand(
                *prior_log_variance.shape[:-1],
                sample_count - 1,
                self.latent_dim,
            ),
        )
        return torch.cat([mean, samples], dim=-2)

    def _decode_prior_samples(self, condition, latent_samples):
        """Decode every prior sample for every scene agent."""
        sample_count = latent_samples.size(-2)
        conditions = condition.unsqueeze(-2).expand(
            *condition.shape[:-1], sample_count, self.hidden_dim
        )
        return self._decode(conditions, latent_samples)

    def _prediction_from_prior_raw(self, raw):
        """Convert point samples or one latent-conditioned GMM to modes."""
        if not self.trajectory_level_head:
            return self._prediction_from_raw(raw, probabilities=None)
        if raw["mode_means"].size(-4) != 1:
            raise ValueError("ContextCVAE GMM inference expects one prior latent.")
        return {
            "trajectories": raw["mode_means"].squeeze(-4),
            "probabilities": raw["mode_probabilities"].squeeze(-2),
            "covariances": raw["mode_covariances"].squeeze(-5),
        }

    @torch.no_grad()
    def predict(self, samples):
        """Predict prior-sampled futures for one raw scene.

        Args:
            samples: SceneLoader batch or canonical scene sample.

        Returns:
            Public prediction dictionary shaped ``[1, N, K, pred_len, ...]``.
        """
        batch = self.prepare_batch(samples)
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        inputs = self._move_to_device(model_batch["input"], device)
        was_training = self.training
        self.eval()
        try:
            condition, _ = self._encode_condition(inputs)
            prior_mean, prior_log_variance, _, _ = (
                self._compute_latent_distributions(condition)
            )
            raw = self._decode_prior_samples(
                condition,
                self._sample_prior(prior_mean, prior_log_variance),
            )
            output = self.postprocessor.process(
                self._prediction_from_prior_raw(raw),
                inputs["last_position"],
            )
            valid_agents = inputs["agent_mask"]
            prediction = {
                "trajectories": output["trajectories"][valid_agents],
                "probabilities": (
                    None
                    if output["probabilities"] is None
                    else output["probabilities"][valid_agents]
                ),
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
        finally:
            self.train(was_training)
