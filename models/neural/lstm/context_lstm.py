#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Context-aware LSTM trajectory prediction."""

import math

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.trajectory import MLPDecoder
from utils.neural import build_mlp


class ContextLSTM(BaseModel):
    """Direct LSTM predictor with independently optional scene context.

    A registered trajectory encoder processes every valid agent history. Map
    and interaction branches may be configured independently, together, or
    omitted. Each available context vector contributes through an independently
    gated residual branch before direct decoding over the complete future
    horizon. With no context configured, the motion state reaches the decoder
    unchanged.

    Displacement preprocessing pairs with position postprocessing; relative
    position preprocessing pairs with translation postprocessing. Point,
    Gaussian and bivariate-Gaussian heads follow the
    same contracts as the trajectory-only LSTM.

    Raw input follows the scene layout: ``batch["objects"]`` contains one
    object list per scene and ``batch["samples"]`` contains corresponding map
    data. ``preprocess`` creates padded ``[B, N, ...]`` tensors and masks.
    ``predict`` removes scene padding and returns the unified trajectory,
    probability, covariance, and track-ID dictionary.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        map_encoder,
        obs_len,
        pred_len,
        input_dim,
        hidden_dim,
        dropout,
        num_modes,
        decoder_hidden_dim,
        decoder_num_layers,
        preprocessor,
        map_preprocessor,
        interaction_preprocessor,
        interaction_encoder,
        postprocessor,
    ):
        """Initialize the ContextLSTM components.

        Args:
            prediction_head: Converts decoder features into trajectory values.
            trajectory_encoder: Encodes masked agent histories.
            map_encoder: Encodes preprocessed map features into map tokens.
            obs_len: Number of observed trajectory states.
            pred_len: Number of future states to predict.
            input_dim: Coordinate or displacement feature dimension.
            hidden_dim: Fused-context and decoder dimension.
            dropout: Dropout probability used by the LSTM and decoder MLPs.
            num_modes: Number of trajectory hypotheses per agent.
            decoder_hidden_dim: Hidden dimension of decoder MLPs.
            decoder_num_layers: Number of linear layers in decoder MLPs.
            preprocessor: Converts raw trajectories into model tensors.
            map_preprocessor: Builds per-agent map features from a scene.
            interaction_preprocessor: Optional builder of interaction features.
            interaction_encoder: Optional per-agent interaction encoder.
            postprocessor: Converts predicted displacements to final trajectories.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.requested_num_modes = int(num_modes)
        self.prediction_head = prediction_head
        self.trajectory_encoder = trajectory_encoder
        self.map_encoder = map_encoder
        self.map_preprocessor = map_preprocessor
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.output_dim = (
            None if prediction_head is None else prediction_head.output_dim
        )
        self.single_mode_head = bool(
            getattr(self.prediction_head, "requires_single_mode", False)
        )
        self.num_modes = self.requested_num_modes
        self._validate_parameters()
        self._validate_map_dimensions()

        encoder_dim = int(self.trajectory_encoder.embedding_dim)
        self.motion_projection = (
            nn.Identity()
            if encoder_dim == self.hidden_dim
            else nn.Linear(encoder_dim, self.hidden_dim)
        )
        self.map_dim = (
            0
            if self.map_encoder is None
            else int(getattr(self.map_encoder, "embedding_dim", self.hidden_dim))
        )
        self.interaction_dim = (
            0
            if interaction_encoder is None
            else int(interaction_encoder.embedding_dim)
        )
        self.map_query = (
            None if self.map_dim == 0 else nn.Linear(self.hidden_dim, self.map_dim)
        )
        self.map_key = (
            None if self.map_dim == 0 else nn.Linear(self.map_dim + 2, self.map_dim)
        )
        self.map_context_projection, self.map_context_gate = (
            self._build_context_residual(self.map_dim)
        )
        (
            self.interaction_context_projection,
            self.interaction_context_gate,
        ) = self._build_context_residual(self.interaction_dim)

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
        """Validate model components, dimensions, and optional branch pairs."""
        if self.prediction_head is None:
            raise ValueError("ContextLSTM requires a prediction_head.")
        if self.trajectory_encoder is None:
            raise ValueError("ContextLSTM requires a trajectory_encoder.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("ContextLSTM requires trajectory preprocessing and postprocessing.")
        if (self.map_preprocessor is None) != (self.map_encoder is None):
            raise ValueError("Map preprocessor and encoder must be configured together.")
        if (self.interaction_preprocessor is None) != (self.interaction_encoder is None):
            raise ValueError(
                "Interaction preprocessor and encoder must be configured together."
            )
        if self.obs_len < 2 or self.pred_len < 1:
            raise ValueError("obs_len must be at least 2 and pred_len must be positive.")
        if self.input_dim < 1 or self.hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if int(self.trajectory_encoder.input_dim) != self.input_dim:
            raise ValueError("trajectory_encoder.input_dim must match model input_dim.")
        encoder_obs_len = getattr(self.trajectory_encoder, "obs_len", None)
        expected_obs_len = self.obs_len + int(self.preprocessor.sequence_length_offset)
        if encoder_obs_len is not None and int(encoder_obs_len) != expected_obs_len:
            raise ValueError("trajectory_encoder.obs_len does not match preprocessing.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.single_mode_head and self.requested_num_modes != 1:
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")

    def _validate_map_dimensions(self):
        """Ensure map preprocessing and encoding use compatible dimensions.

        Args:
            None.

        Returns:
            None.
        """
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

    def _build_context_residual(self, context_dim):
        """Build a near-zero gated residual branch for one context family.

        Args:
            context_dim: Width of the context vector, or zero when disabled.

        Returns:
            The residual projection and gate modules, or ``(None, None)``.
        """
        if context_dim == 0:
            return None, None
        joint_dim = self.hidden_dim + context_dim
        projection = nn.Sequential(
            nn.Linear(joint_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        gate = nn.Linear(joint_dim, self.hidden_dim)
        nn.init.zeros_(gate.weight)
        nn.init.constant_(gate.bias, -4.0)
        return projection, gate

    @staticmethod
    def _context_update(motion_hidden, context, projection, gate):
        """Compute one gated residual update from motion and context."""
        joint = torch.cat([motion_hidden, context], dim=-1)
        return torch.sigmoid(gate(joint)) * projection(joint)

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample.

        Args:
            samples: A scene-layout batch or one canonical scene sample.

        Returns:
            A scene-layout batch preserving agent grouping.
        """
        if not isinstance(samples, dict):
            raise TypeError(
                "ContextLSTM expects a scene-layout batch or one canonical sample."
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

        sample_id = (
            samples["sample_id"]
            if "sample_id" in samples
            else samples["scenario_id"]
        )
        scenario_id = samples["scenario_id"] if "scenario_id" in samples else None
        scene_id = samples["scene_id"] if "scene_id" in samples else None
        return {
            "layout": "scene",
            "samples": [samples],
            "objects": [selected_objects],
            "selected_indices": [selected_indices],
            "num_objects": [len(objects)],
            "num_agents": [len(selected_objects)],
            "sample_ids": [sample_id],
            "scenario_ids": [scenario_id],
            "scene_ids": [scene_id],
        }

    def preprocess(self, batch):
        """Convert a scene-layout batch into model tensors.

        Args:
            batch: Scene dictionary containing ``objects`` and ``samples``.

        Returns:
            Minimal ``input``, ``output``, and ``metadata`` dictionaries used
            by the model, losses, and evaluation pipeline.
        """
        if not isinstance(batch, dict):
            raise TypeError("ContextLSTM.preprocess expects a batch dict.")
        if batch["layout"] != "scene":
            raise ValueError("ContextLSTM expects the scene layout.")

        scenes, processed_scenes, selected_indices = self._prepare_scene_objects(
            batch,
        )
        samples = batch["samples"]
        batch_size = len(scenes)
        max_agents = max(
            max((len(objects) for objects in scenes), default=0),
            1,
        )

        tensors, agent_mask, target_agent = self._collect_agent_tensors(
            scenes,
            processed_scenes,
            batch_size,
            max_agents,
        )
        map_features = (
            None
            if self.map_preprocessor is None
            else self._prepare_map_features(scenes, batch, max_agents)
        )
        num_agents = [len(objects) for objects in scenes]
        interaction_features = self._prepare_interaction_features(
            tensors["last_position"],
            tensors["obs_traj"],
            agent_mask,
            num_agents,
        )

        model_input = {
            "observation": tensors["observation"],
            "observation_mask": tensors["observation_mask"],
            "agent_mask": agent_mask,
            "last_position": tensors["last_position"],
            "target_agent": target_agent,
        }
        if map_features is not None:
            model_input["map_features"] = map_features
        if interaction_features is not None:
            model_input["interaction_features"] = interaction_features

        return {
            "input": model_input,
            "output": {
                "target": tensors["target"],
                "mask": tensors["future_mask"] & target_agent.unsqueeze(-1),
                "target_agent": target_agent,
                "agent_mask": agent_mask,
            },
            "metadata": self._build_metadata(
                batch, scenes, selected_indices, num_agents
            ),
        }

    def _prepare_scene_objects(self, batch):
        """Preprocess agents and preserve canonical object alignment.

        Args:
            batch: Scene-layout batch containing per-scene object lists.

        Returns:
            Valid object lists, aligned preprocessor outputs, and canonical
            object indices.
        """
        source_indices = batch["selected_indices"]
        scenes = []
        processed_scenes = []
        selected_indices = []
        for scene_index, objects in enumerate(batch["objects"]):
            valid_objects = []
            valid_processed = []
            valid_indices = []
            for object_index, obj in enumerate(objects):
                processed = self.preprocessor.process(
                    past_traj=obj["past_traj"],
                    current_state=obj["current_state"],
                    future_traj=obj["future_traj"],
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue
                valid_objects.append(obj)
                valid_processed.append(processed)
                valid_indices.append(source_indices[scene_index][object_index])
            scenes.append(valid_objects)
            processed_scenes.append(valid_processed)
            selected_indices.append(valid_indices)
        if not any(scenes):
            raise ValueError("ContextLSTM received no usable trajectories.")
        return scenes, processed_scenes, selected_indices

    def _collect_agent_tensors(
        self,
        scenes,
        processed_scenes,
        batch_size,
        max_agents,
    ):
        """Preprocess agents and place their features in padded tensors.

        Args:
            scenes: Filtered object lists, one list per scene.
            processed_scenes: Preprocessor outputs aligned with ``scenes``.
            batch_size: Number of scenes.
            max_agents: Padded agent dimension shared by all scenes.

        Returns:
            A tuple containing the trajectory tensor dictionary, valid-agent
            mask, and target-agent mask.
        """
        observation_len = self.obs_len + int(
            self.preprocessor.sequence_length_offset
        )
        tensors = {
            "observation": torch.zeros(
                batch_size, max_agents, observation_len, self.input_dim
            ),
            "observation_mask": torch.zeros(
                batch_size, max_agents, observation_len, dtype=torch.bool
            ),
            "obs_traj": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len,
                self.input_dim,
            ),
            "last_position": torch.zeros(
                batch_size,
                max_agents,
                self.input_dim,
            ),
            "target": torch.zeros(
                batch_size,
                max_agents,
                self.pred_len,
                self.input_dim,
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
            for agent_index, (obj, processed) in enumerate(
                zip(objects, processed_scenes[scene_index])
            ):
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

    def _assign_agent_features(
        self,
        tensors,
        scene_index,
        agent_index,
        processed,
    ):
        """Copy one processed agent into its padded batch slot.

        Args:
            tensors: Destination dictionary of padded trajectory tensors.
            scene_index: Destination scene index.
            agent_index: Destination agent index within the scene.
            processed: Trajectory-preprocessor output for one agent.

        Returns:
            None.
        """
        observation = processed[self.preprocessor.observation_field]
        observation_mask = processed["obs_mask"]
        if observation.size(0) != observation_mask.size(0):
            observation_mask = observation_mask[1:] & observation_mask[:-1]
        tensors["observation"][scene_index, agent_index] = observation
        tensors["observation_mask"][scene_index, agent_index] = observation_mask
        tensors["obs_traj"][scene_index, agent_index] = processed["obs_traj"]
        tensors["last_position"][scene_index, agent_index] = processed["last_position"]
        target_field = self.preprocessor.target_field
        if target_field in processed:
            tensors["target"][scene_index, agent_index] = processed[target_field]
            tensors["future_mask"][scene_index, agent_index] = processed["future_mask"]

    @staticmethod
    def _build_metadata(
        batch,
        scenes,
        selected_indices,
        num_agents,
    ):
        """Build identifiers and object-selection metadata.

        Args:
            batch: Original scene-layout batch.
            scenes: Object lists after history-based selection.
            selected_indices: Selected positions within each raw scene.
            num_agents: Number of selected agents in every scene.

        Returns:
            A metadata dictionary for evaluation and result alignment.
        """
        return {
            "sample_ids": batch["sample_ids"],
            "scene_ids": batch["scene_ids"],
            "track_ids": [
                [obj["track_id"] for obj in objects]
                for objects in scenes
            ],
            "class_names": [
                [obj["agent_class"] for obj in objects]
                for objects in scenes
            ],
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": batch["num_objects"],
        }

    @staticmethod
    def _batch_features(per_scene, max_agents, label):
        """Pad and stack per-scene feature dictionaries.

        Args:
            per_scene: List of tensor dictionaries whose first dimension is
                the scene's agent dimension.
            max_agents: Size of the padded agent dimension.
            label: Feature-family name used in validation messages.

        Returns:
            A dictionary with tensors stacked as ``[B, max_agents, ...]``.
        """
        if not per_scene:
            raise ValueError("ContextLSTM cannot batch empty scenes.")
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
        """Build and batch map features for all selected agents.

        Args:
            scenes: Filtered object lists, one list per scene.
            batch: Scene batch containing raw samples and stable identities.
            max_agents: Size of the padded agent dimension.

        Returns:
            A dictionary of batched map tensors consumed by ``map_encoder``.
        """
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
            tensor_features = {
                key: value
                for key, value in features.items()
                if torch.is_tensor(value)
            }
            tensor_features.pop("target_headings", None)
            per_scene.append(tensor_features)

        return self._batch_features(
            per_scene,
            max_agents,
            "Map",
        )

    def _prepare_interaction_features(
        self,
        last_position,
        obs_traj,
        agent_mask,
        num_agents,
    ):
        """Build and batch optional agent-interaction features.

        Args:
            last_position: Agent positions shaped ``[B, N, input_dim]``.
            obs_traj: Observed positions shaped
                ``[B, N, obs_len, input_dim]``.
            agent_mask: Valid-agent mask shaped ``[B, N]``.
            num_agents: Unpadded agent count for each scene.

        Returns:
            Batched interaction tensors, or ``None`` when interaction
            preprocessing is disabled.
        """
        if self.interaction_preprocessor is None:
            return None
        latest_displacement = obs_traj[:, :, -1] - obs_traj[:, :, -2]
        per_scene = []
        for scene_index, count in enumerate(num_agents):
            features = self.interaction_preprocessor(
                positions=last_position[scene_index, :count],
                agent_mask=agent_mask[scene_index, :count],
                displacements=latest_displacement[scene_index, :count],
            )
            per_scene.append({
                key: value
                for key, value in features.items()
                if torch.is_tensor(value)
            })
        return self._batch_features(
            per_scene,
            last_position.size(1),
            "Interaction",
        )

    def _encode_motion(self, inputs):
        """Encode each agent's observed motion sequence.

        Args:
            inputs: Model-input dictionary containing ``observation`` and its
                aligned validity mask.

        Returns:
            Motion embeddings shaped ``[B,N,hidden_dim]``.
        """
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"]
        if observation.dim() != 4 or observation.size(-1) != self.input_dim:
            raise ValueError("observation must have shape [B,N,T,input_dim].")
        if observation_mask.shape != observation.shape[:-1]:
            raise ValueError("observation_mask must have shape [B,N,T].")
        return self.motion_projection(
            self.trajectory_encoder(observation, observation_mask)
        )

    def _encode_map(self, motion_hidden, inputs):
        """Encode map tensors and attend to them from each motion state.

        Args:
            motion_hidden: Per-agent motion states shaped ``[B, N, hidden_dim]``.
            inputs: Model-input dictionary containing map features and the
                optional valid-agent mask.

        Returns:
            A tuple of per-agent map context and map-attention weights.
        """
        if self.map_encoder is None:
            return None, None
        map_features = inputs["map_features"]
        if not isinstance(map_features, dict):
            raise TypeError(
                "inputs['map_features'] must be a tensor dictionary."
            )
        encoded_map = self.map_encoder(**map_features)
        if not isinstance(encoded_map, tuple) or len(encoded_map) != 3:
            raise TypeError(
                "Map encoder must return "
                "(map_tokens, map_mask, map_positions)."
            )
        map_tokens, map_mask, map_positions = encoded_map
        agent_mask = inputs["agent_mask"]
        map_mask = map_mask & agent_mask.to(
            device=map_mask.device,
            dtype=torch.bool,
        ).unsqueeze(-1)
        return self._attend_map(
            motion_hidden,
            map_tokens,
            map_mask,
            map_positions,
        )

    def _attend_map(
        self,
        motion_hidden,
        map_tokens,
        map_mask,
        map_positions,
    ):
        """Compute masked dot-product attention over map tokens.

        Args:
            motion_hidden: Per-agent queries shaped ``[B, N, hidden_dim]``.
            map_tokens: Encoded map tokens shaped ``[B, N, P, map_dim]``.
            map_mask: Valid-token mask shaped ``[B, N, P]``.
            map_positions: Token positions shaped ``[B, N, P, 2]``.

        Returns:
            A tuple containing pooled map context ``[B, N, map_dim]`` and
            attention weights ``[B, N, P]``.
        """
        map_mask = map_mask.to(
            device=map_tokens.device,
            dtype=torch.bool,
        )
        positions = map_positions.to(
            device=map_tokens.device,
            dtype=map_tokens.dtype,
        )
        query = self.map_query(motion_hidden).unsqueeze(-2)
        keys = self.map_key(
            torch.cat([map_tokens, positions], dim=-1)
        )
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
        context = (weights.unsqueeze(-1) * map_tokens).sum(dim=-2)
        return torch.nan_to_num(context), torch.nan_to_num(weights)

    def _encode_interaction(self, inputs, batch_size, num_agents):
        """Encode optional interaction features into one vector per agent.

        Args:
            inputs: Model-input dictionary containing interaction tensors.
            batch_size: Number of scenes.
            num_agents: Padded agent dimension.

        Returns:
            Interaction context shaped ``[B, N, interaction_dim]``, or
            ``None`` when no interaction encoder is configured.
        """
        if self.interaction_encoder is None:
            return None
        interaction_features = inputs["interaction_features"]
        if not isinstance(interaction_features, dict):
            raise TypeError(
                "inputs['interaction_features'] must be a tensor dictionary."
            )
        interaction_context = self.interaction_encoder(
            interaction_features
        )
        if interaction_context.shape != (
            batch_size,
            num_agents,
            self.interaction_dim,
        ):
            raise ValueError(
                "Interaction encoder must return [B, N, D]."
            )
        return interaction_context

    def _fuse_context(self, inputs):
        """Fuse motion with independently optional map and interaction context.

        Args:
            inputs: Preprocessed model-input dictionary.

        Returns:
            Fused agent embeddings and optional map-attention weights.
        """
        motion_hidden = self._encode_motion(inputs)
        batch_size, num_agents = motion_hidden.shape[:2]
        map_context, map_attention = self._encode_map(
            motion_hidden,
            inputs,
        )
        fused = motion_hidden
        if map_context is not None:
            fused = fused + self._context_update(
                motion_hidden,
                map_context,
                self.map_context_projection,
                self.map_context_gate,
            )
        interaction_context = self._encode_interaction(
            inputs,
            batch_size,
            num_agents,
        )
        if interaction_context is not None:
            fused = fused + self._context_update(
                motion_hidden,
                interaction_context,
                self.interaction_context_projection,
                self.interaction_context_gate,
            )
        agent_mask = inputs["agent_mask"]
        fused = fused * agent_mask.to(
            device=fused.device,
            dtype=fused.dtype,
        ).unsqueeze(-1)
        return fused, map_attention

    def postprocess(self, raw_output, model_input):
        """Convert raw predictions to the configured output format.

        Args:
            raw_output: Dictionary returned by ``forward``.
            model_input: Preprocessed input containing agent anchor positions.

        Returns:
            Postprocessed prediction dictionary, or ``raw_output`` when no
            postprocessor is configured.
        """
        if isinstance(raw_output, dict):
            prediction = {
                "trajectories": raw_output["pred_trajs"],
                "probabilities": raw_output["confidences"],
                "covariances": None,
            }
        else:
            trajectories = raw_output[..., : self.input_dim].unsqueeze(-3)
            covariances = None
            if raw_output.size(-1) == 4:
                covariances = torch.diag_embed(
                    torch.exp(raw_output[..., 2:4])
                ).unsqueeze(-4)
            elif raw_output.size(-1) == 5:
                variance_x = torch.exp(raw_output[..., 2])
                variance_y = torch.exp(raw_output[..., 3])
                covariance_xy = raw_output[..., 4] * torch.sqrt(
                    variance_x * variance_y
                )
                covariances = torch.stack(
                    [variance_x, covariance_xy, covariance_xy, variance_y],
                    dim=-1,
                ).reshape(*raw_output.shape[:-1], 2, 2).unsqueeze(-4)
            elif raw_output.size(-1) != self.input_dim:
                raise ValueError(
                    "ContextLSTM output has an unsupported channel dimension."
                )
            prediction = {
                "trajectories": trajectories,
                "probabilities": None,
                "covariances": covariances,
            }
        output = self.postprocessor.process(
            prediction, model_input["last_position"]
        )
        if isinstance(raw_output, dict) and "map_attention" in raw_output:
            output["map_attention"] = raw_output["map_attention"]
        return output

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move tensors in a nested value to a device.

        Args:
            value: Tensor or nested dictionary, list, or tuple.
            device: Destination PyTorch device.

        Returns:
            The value with all contained tensors moved to ``device``.
        """
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: cls._move_to_device(item, device)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                cls._move_to_device(item, device)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                cls._move_to_device(item, device)
                for item in value
            )
        return value

    @torch.no_grad()
    def predict(self, samples):
        """Predict trajectories for a scene batch or canonical sample.

        Args:
            samples: SceneLoader batch or canonical scene sample.

        Returns:
            Absolute trajectory hypotheses, probabilities, optional
            covariances, aligned track IDs, and optional map attention.
        """
        batch = self.prepare_batch(samples)
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = self._move_to_device(
            model_batch["input"],
            device,
        )
        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        valid_agents = model_input["agent_mask"]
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
        if "map_attention" in output and output["map_attention"] is not None:
            prediction["map_attention"] = output["map_attention"][valid_agents]
        return self._move_to_device(prediction, torch.device("cpu"))

    def forward(self, inputs):
        """Decode multimodal trajectories and confidence scores.

        Args:
            inputs: Preprocessed model inputs with trajectory, map, mask, and
                optional interaction tensors.

        Returns:
            One per-step head tensor or a multimodal point prediction with
            confidence scores.
        """
        latent, map_attention = self._fuse_context(inputs)
        features = self.decoder(latent)
        pred_trajs = self.prediction_head(features)
        if self.num_modes == 1:
            return pred_trajs.squeeze(-3)
        conf_logits = self.confidence_head(latent)
        confidences = torch.softmax(conf_logits, dim=-1)
        agent_mask = inputs["agent_mask"]
        trajectory_mask = agent_mask.to(pred_trajs).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        confidence_mask = agent_mask.to(conf_logits).unsqueeze(-1)
        return {
            "pred_trajs": pred_trajs * trajectory_mask,
            "conf_logits": conf_logits * confidence_mask,
            "confidences": confidences * confidence_mask,
            "map_attention": map_attention,
        }
