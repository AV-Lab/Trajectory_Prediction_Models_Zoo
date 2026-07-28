#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Context-aware LSTM trajectory prediction in world coordinates."""

import math

import torch
import torch.nn as nn

from models.base_model import BaseModel


def _make_mlp(
    input_dim,
    output_dim,
    hidden_dim,
    num_layers,
    dropout,
):
    """Build an MLP with ReLU activations and optional hidden dropout.

    Args:
        input_dim: Number of input features.
        output_dim: Number of output features.
        hidden_dim: Number of features in each hidden layer.
        num_layers: Total number of linear layers.
        dropout: Dropout probability after hidden activations.

    Returns:
        A linear layer when ``num_layers`` is one, otherwise an MLP.
    """
    hidden_dim = int(hidden_dim if hidden_dim is not None else input_dim)
    num_layers = int(num_layers)
    if num_layers < 1:
        raise ValueError("decoder_num_layers must be at least 1.")
    if num_layers == 1:
        return nn.Linear(input_dim, output_dim)

    layers = []
    current_dim = input_dim
    for _ in range(num_layers - 1):
        layers.extend([nn.Linear(current_dim, hidden_dim), nn.ReLU()])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class ContextLSTM(BaseModel):
    """Context-aware multimodal trajectory predictor operating in world axes.

    The model processes every valid agent in a scene. A shared LSTM first
    encodes each agent's observed displacement sequence. Map and interaction
    context are independent optional branches. When map components are
    configured, the motion state attends to encoded map tokens. When
    interaction components are configured, their per-agent representation is
    encoded separately. All available representations are fused before
    decoding; with neither optional branch, the motion state is decoded
    directly.

    Trajectories, map geometry, and interaction features remain in the world
    coordinate orientation. The postprocessor anchors predicted displacements
    at each agent's last observed position to produce absolute trajectories.

    Raw input follows the scene layout: ``batch["objects"]`` contains one
    object list per scene and ``batch["samples"]`` contains corresponding map
    data when map context is enabled. ``preprocess`` creates padded
    ``[B, N, ...]`` tensors and masks. ``forward`` returns predictions shaped
    ``[B, N, K, pred_len, output_dim]`` plus mode confidences and map
    attention weights when applicable.
    """

    def __init__(
        self,
        prediction_head,
        map_encoder,
        obs_len,
        pred_len,
        input_dim,
        embedding_dim,
        hidden_dim,
        num_layers,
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
            map_encoder: Optional encoder of map features into map tokens.
            obs_len: Number of observed trajectory states.
            pred_len: Number of future states to predict.
            input_dim: Coordinate or displacement feature dimension.
            embedding_dim: LSTM input-embedding dimension.
            hidden_dim: LSTM and fused-context dimension.
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout probability used by the LSTM and decoder MLPs.
            num_modes: Number of trajectory hypotheses per agent.
            decoder_hidden_dim: Hidden dimension of decoder MLPs.
            decoder_num_layers: Number of linear layers in decoder MLPs.
            preprocessor: Converts raw trajectories into model tensors.
            map_preprocessor: Optional builder of per-agent map features.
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
        if prediction_head is None:
            raise ValueError("ContextLSTM requires a prediction_head.")
        if (map_encoder is None) != (map_preprocessor is None):
            raise ValueError(
                "ContextLSTM map_preprocessor and map_encoder must be "
                "configured together."
            )
        if (interaction_encoder is None) != (
            interaction_preprocessor is None
        ):
            raise ValueError(
                "ContextLSTM interaction_preprocessor and "
                "interaction_encoder must be configured together."
            )

        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.prediction_head = prediction_head
        self.map_encoder = map_encoder
        self.map_preprocessor = map_preprocessor
        if self.map_preprocessor is not None:
            self.map_preprocessor.rotate_to_target_heading = False
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.output_dim = prediction_head.output_dim
        self.trajectory_level_head = bool(
            getattr(self.prediction_head, "trajectory_level", False)
        )
        self.single_mode_head = bool(
            getattr(self.prediction_head, "requires_single_mode", False)
        )
        if self.single_mode_head and int(num_modes) != 1:
            raise ValueError(
                f"{type(self.prediction_head).__name__} requires num_modes=1."
            )
        effective_num_modes = (
            self.prediction_head.num_modes
            if self.trajectory_level_head
            else num_modes
        )
        self.num_modes = int(effective_num_modes)
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")

        self._validate_map_dimensions()

        self.input_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.encoder = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )

        self.map_dim = (
            0
            if map_encoder is None
            else int(map_encoder.embedding_dim)
        )
        self.interaction_dim = (
            0
            if interaction_encoder is None
            else int(interaction_encoder.embedding_dim)
        )
        self.map_query = (
            None
            if map_encoder is None
            else nn.Linear(self.hidden_dim, self.map_dim)
        )
        self.map_key = (
            None
            if map_encoder is None
            else nn.Linear(self.map_dim + 2, self.map_dim)
        )
        context_dim = self.map_dim + self.interaction_dim
        self.context_fusion = (
            None
            if context_dim == 0
            else nn.Sequential(
                nn.Linear(
                    self.hidden_dim + context_dim,
                    self.hidden_dim,
                ),
                nn.ReLU(),
            )
        )

        if self.trajectory_level_head:
            self.direct_decoder = None
            self.confidence_head = None
        else:
            decoder_output_dim = (
                self.num_modes * self.pred_len * self.hidden_dim
            )
            self.direct_decoder = _make_mlp(
                input_dim=self.hidden_dim,
                output_dim=decoder_output_dim,
                hidden_dim=decoder_hidden_dim,
                num_layers=decoder_num_layers,
                dropout=self.dropout,
            )
            self.confidence_head = (
                _make_mlp(
                    input_dim=self.hidden_dim,
                    output_dim=self.num_modes,
                    hidden_dim=decoder_hidden_dim,
                    num_layers=decoder_num_layers,
                    dropout=self.dropout,
                )
                if self.num_modes > 1
                else None
            )

    def _validate_map_dimensions(self):
        """Ensure map preprocessing and encoding use compatible dimensions.

        Args:
            None.

        Returns:
            None.
        """
        if self.map_encoder is None:
            return

        map_num_points = getattr(self.map_encoder, "num_points", None)
        preprocessor_num_points = getattr(
            self.map_preprocessor,
            "num_points",
            None,
        )
        if (
            map_num_points is not None
            and preprocessor_num_points is not None
            and int(map_num_points) != int(preprocessor_num_points)
        ):
            raise ValueError(
                "map_encoder.num_points must match "
                "map_preprocessor.num_points."
            )

        map_num_routes = getattr(self.map_encoder, "num_routes", None)
        preprocessor_num_routes = getattr(
            self.map_preprocessor,
            "num_routes",
            None,
        )
        if (
            map_num_routes is not None
            and preprocessor_num_routes is not None
            and int(map_num_routes) != int(preprocessor_num_routes)
        ):
            raise ValueError(
                "map_encoder.num_routes must match "
                "map_preprocessor.num_routes."
            )

    def preprocess(self, batch):
        """Convert a scene-layout batch into model tensors.

        Args:
            batch: Scene dictionary containing ``objects`` and ``samples``.

        Returns:
            A copy of ``batch`` with ``input``, ``output``, and ``metadata``
            dictionaries used by the model, losses, and evaluation pipeline.
        """
        if not isinstance(batch, dict):
            raise TypeError("ContextLSTM.preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("ContextLSTM expects the scene layout.")

        raw_scenes, scenes, selected_indices = self._collect_scene_objects(
            batch
        )
        samples = batch.get("samples", [])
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
        map_features = self._prepare_map_features(
            scenes,
            samples,
            max_agents,
        )
        num_agents = [len(objects) for objects in scenes]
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
            "agent_mask": agent_mask,
            "last_position": tensors["last_position"],
            "target_agent": target_agent,
            "pred_len": self.pred_len,
        }
        if map_features is not None:
            model_input["map_features"] = map_features
        if interaction_features is not None:
            model_input["interaction_features"] = interaction_features

        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = {
            "target": tensors["future_disp"],
            "mask": tensors["future_mask"],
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
        """Select objects with usable history.

        Args:
            batch: Scene-layout batch containing per-scene object lists.

        Returns:
            A tuple of the original scene lists, filtered scene lists, and the
            selected objects' indices within their original scenes.
        """
        raw_scenes = batch.get("objects", [])
        selected_indices = [
            [
                object_index
                for object_index, obj in enumerate(objects)
                if bool(obj.get("use_as_past", True))
            ]
            for objects in raw_scenes
        ]
        scenes = [
            [objects[index] for index in indices]
            for objects, indices in zip(raw_scenes, selected_indices)
        ]
        return raw_scenes, scenes, selected_indices

    def _collect_agent_tensors(self, scenes, batch_size, max_agents):
        """Preprocess agents and place their features in padded tensors.

        Args:
            scenes: Filtered object lists, one list per scene.
            batch_size: Number of scenes.
            max_agents: Padded agent dimension shared by all scenes.

        Returns:
            A tuple containing the trajectory tensor dictionary, valid-agent
            mask, and target-agent mask.
        """
        tensors = {
            "obs_traj": torch.zeros(
                batch_size,
                max_agents,
                self.obs_len,
                self.input_dim,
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
                batch_size,
                max_agents,
                self.input_dim,
            ),
            "future_disp": torch.zeros(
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
        tensors["future_traj"] = torch.zeros_like(
            tensors["future_disp"]
        )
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
                    obj.get("target_agent", True)
                )
        return tensors, agent_mask, target_agent

    @staticmethod
    def _assign_agent_features(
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
        for key in ("obs_traj", "obs_disp", "obs_mask", "last_position"):
            tensors[key][scene_index, agent_index] = processed[key]
        if "future_disp" in processed:
            for key in ("future_disp", "future_traj", "future_mask"):
                tensors[key][scene_index, agent_index] = processed[key]

    @staticmethod
    def _build_metadata(
        batch,
        raw_scenes,
        scenes,
        selected_indices,
        num_agents,
    ):
        """Build identifiers and object-selection metadata.

        Args:
            batch: Original scene-layout batch.
            raw_scenes: Unfiltered object lists.
            scenes: Object lists after history-based selection.
            selected_indices: Selected positions within each raw scene.
            num_agents: Number of selected agents in every scene.

        Returns:
            A metadata dictionary for evaluation and result alignment.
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
                    obj.get(
                        "agent_class",
                        obj.get("class", "unknown"),
                    )
                    for obj in objects
                ]
                for objects in scenes
            ],
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": [
                len(objects) for objects in raw_scenes
            ],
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

    def _prepare_map_features(self, scenes, samples, max_agents):
        """Build and batch optional map features for all selected agents.

        Args:
            scenes: Filtered object lists, one list per scene.
            samples: Raw scene samples containing map information.
            max_agents: Size of the padded agent dimension.

        Returns:
            Batched map tensors, or ``None`` when map context is disabled.
        """
        if self.map_preprocessor is None:
            return None

        per_scene = []
        for scene_index, objects in enumerate(scenes):
            sample = (
                samples[scene_index]
                if scene_index < len(samples)
                else {}
            )
            features = self.map_preprocessor.process_sample(
                sample if isinstance(sample, dict) else {},
                objects=objects,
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
        obs_disp,
        agent_mask,
        num_agents,
    ):
        """Build and batch optional agent-interaction features.

        Args:
            last_position: Agent positions shaped ``[B, N, input_dim]``.
            obs_disp: Observed displacements shaped
                ``[B, N, obs_len - 1, input_dim]``.
            agent_mask: Valid-agent mask shaped ``[B, N]``.
            num_agents: Unpadded agent count for each scene.

        Returns:
            Batched interaction tensors, or ``None`` when interaction
            preprocessing is disabled.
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
            inputs: Model-input dictionary containing ``obs_disp`` or
                ``obs_traj`` shaped ``[B, N, T, input_dim]``.

        Returns:
            A tuple containing the LSTM hidden-state stack, batch size, and
            padded agent count.
        """
        obs_input = inputs.get("obs_disp")
        if obs_input is None:
            obs_input = inputs["obs_traj"]
        batch_size, num_agents = obs_input.shape[:2]
        flat = obs_input.reshape(
            batch_size * num_agents,
            obs_input.size(2),
            self.input_dim,
        )
        embedded = self.input_embedding(flat)
        _, (hidden, _) = self.encoder(embedded)
        return hidden, batch_size, num_agents

    def _encode_map(self, motion_hidden, inputs):
        """Optionally encode map tensors and attend from each motion state.

        Args:
            motion_hidden: Per-agent motion states shaped ``[B, N, hidden_dim]``.
            inputs: Model-input dictionary containing map features and the
                optional valid-agent mask.

        Returns:
            A tuple of map context and attention weights, or ``(None, None)``
            when map context is disabled.
        """
        if self.map_encoder is None:
            return None, None

        map_features = inputs.get("map_features")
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
        agent_mask = inputs.get("agent_mask")
        if agent_mask is not None:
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
        interaction_features = inputs.get("interaction_features")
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

    def _fuse_context(
        self,
        hidden,
        motion_hidden,
        map_context,
        interaction_context,
        agent_mask,
    ):
        """Fuse already encoded motion, map, and interaction context.

        Args:
            hidden: Full LSTM hidden-state stack.
            motion_hidden: Per-agent motion encoding ``[B, N, hidden_dim]``.
            map_context: Optional map encoding ``[B, N, map_dim]``.
            interaction_context: Optional interaction encoding ``[B, N, D]``.
            agent_mask: Optional valid-agent mask ``[B, N]``.

        Returns:
            The LSTM hidden-state stack with its final layer replaced by the
            fused per-agent representation.
        """
        contexts = [motion_hidden]
        if map_context is not None:
            contexts.append(map_context)
        if interaction_context is not None:
            contexts.append(interaction_context)

        fused = (
            motion_hidden
            if self.context_fusion is None
            else self.context_fusion(torch.cat(contexts, dim=-1))
        )
        if agent_mask is not None:
            fused = fused * agent_mask.to(
                device=fused.device,
                dtype=fused.dtype,
            ).unsqueeze(-1)

        batch_size, num_agents = motion_hidden.shape[:2]
        fused_hidden = hidden.clone()
        fused_hidden[-1] = fused.reshape(
            batch_size * num_agents,
            self.hidden_dim,
        )
        return fused_hidden

    def postprocess(self, raw_output, model_input):
        """Convert raw predictions to the configured output format.

        Args:
            raw_output: Dictionary returned by ``forward``.
            model_input: Preprocessed input containing agent anchor positions.

        Returns:
            Postprocessed prediction dictionary, or ``raw_output`` when no
            postprocessor is configured.
        """
        if self.postprocessor is None:
            return raw_output
        if isinstance(raw_output, dict) and "mode_means" in raw_output:
            postprocessor_input = dict(raw_output)
            postprocessor_input["pred_trajs"] = raw_output["mode_means"]
            processed = self.postprocessor.process(
                postprocessor_input,
                model_input["last_position"],
            )
            absolute_means = processed.pop("pred_trajs")
            probabilities = raw_output["mode_probabilities"]
            top_mode = probabilities.argmax(dim=-1)
            gather_index = (
                top_mode.unsqueeze(-1)
                .unsqueeze(-1)
                .unsqueeze(-1)
                .expand(
                    *top_mode.shape,
                    1,
                    absolute_means.size(-2),
                    absolute_means.size(-1),
                )
            )
            processed["pred_traj"] = absolute_means.gather(
                dim=-3,
                index=gather_index,
            ).squeeze(-3)
            processed["mode_means"] = absolute_means
            processed["mode_covariances"] = torch.cumsum(
                raw_output["mode_covariances"],
                dim=-3,
            )
            return processed
        return self.postprocessor.process(
            raw_output,
            model_input["last_position"],
        )

    @staticmethod
    def _format_gmm_prediction(output):
        """Sort GMM outputs by descending mode probability.

        Args:
            output: Postprocessed GMM dictionary containing mode means,
                probabilities, and covariances.

        Returns:
            Public prediction tensors with consistently reordered modes.
        """
        trajectories = output["mode_means"]
        probabilities = output["mode_probabilities"]
        covariances = output["mode_covariances"]
        sorted_probabilities, indices = probabilities.sort(
            dim=-1,
            descending=True,
        )
        trajectory_index = indices.unsqueeze(-1).unsqueeze(-1).expand(
            *indices.shape,
            trajectories.size(-2),
            trajectories.size(-1),
        )
        covariance_index = (
            indices.unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(
                *indices.shape,
                covariances.size(-3),
                covariances.size(-2),
                covariances.size(-1),
            )
        )
        return {
            "trajectories": trajectories.gather(
                dim=-3,
                index=trajectory_index,
            ),
            "probabilities": sorted_probabilities,
            "covariances": covariances.gather(
                dim=-4,
                index=covariance_index,
            ),
        }

    @staticmethod
    def _format_single_mode_prediction(output):
        """Format point or Gaussian channels as one public prediction mode.

        Args:
            output: Point or Gaussian tensor ending in two, four, or five
                channels.

        Returns:
            A single-mode prediction dictionary with optional cumulative
            position covariances.
        """
        if output.size(-1) not in {2, 4, 5}:
            raise ValueError(
                "ContextLSTM output must end in 2, 4, or 5 channels."
            )

        trajectories = output[..., :2].unsqueeze(-3)
        covariances = None
        if output.size(-1) == 4:
            variance = torch.exp(
                output[..., 2:4].clamp(min=-20.0, max=20.0)
            )
            covariances = torch.cumsum(
                torch.diag_embed(variance),
                dim=-3,
            ).unsqueeze(-4)
        elif output.size(-1) == 5:
            scale_x = torch.exp(
                output[..., 2].clamp(min=-20.0, max=20.0)
            )
            scale_y = torch.exp(
                output[..., 3].clamp(min=-20.0, max=20.0)
            )
            correlation = torch.tanh(output[..., 4])
            step_covariance = torch.stack(
                [
                    scale_x.square(),
                    correlation * scale_x * scale_y,
                    correlation * scale_x * scale_y,
                    scale_y.square(),
                ],
                dim=-1,
            ).reshape(*output.shape[:-1], 2, 2)
            covariances = torch.cumsum(
                step_covariance,
                dim=-3,
            ).unsqueeze(-4)

        return {
            "trajectories": trajectories,
            "probabilities": torch.ones(
                trajectories.shape[:-2],
                device=trajectories.device,
                dtype=trajectories.dtype,
            ),
            "covariances": covariances,
        }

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
    def predict(self, sample):
        """Predict trajectories for one raw scene sample.

        Args:
            sample: Scene dictionary containing objects and map data.

        Returns:
            A dictionary containing absolute trajectory hypotheses,
            probabilities, and optional covariance matrices.
        """
        batch = {
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        }
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = self._move_to_device(
            model_batch["input"],
            device,
        )
        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        if isinstance(output, dict) and "mode_means" in output:
            return self._format_gmm_prediction(output)
        if not isinstance(output, dict):
            return self._format_single_mode_prediction(output)
        return {
            "trajectories": output["pred_trajs"],
            "probabilities": output["confidences"],
            "covariances": None,
        }

    def forward(self, inputs):
        """Decode multimodal trajectories and confidence scores.

        Args:
            inputs: Preprocessed model inputs with trajectory, map, mask, and
                optional interaction tensors.

        Returns:
            A direct multimodal dictionary or trajectory-level GMM dictionary,
            together with map-attention weights.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError(
                "ContextLSTM pred_len must match its configured horizon."
            )

        hidden, batch_size, num_agents = self._encode_motion(inputs)
        motion_hidden = hidden[-1].reshape(
            batch_size,
            num_agents,
            self.hidden_dim,
        )
        map_context, map_attention = self._encode_map(
            motion_hidden,
            inputs,
        )
        interaction_context = self._encode_interaction(
            inputs,
            batch_size,
            num_agents,
        )
        hidden = self._fuse_context(
            hidden,
            motion_hidden,
            map_context,
            interaction_context,
            inputs.get("agent_mask"),
        )
        latent = hidden[-1]
        if self.trajectory_level_head:
            scene_latent = latent.reshape(
                batch_size,
                num_agents,
                self.hidden_dim,
            )
            output = self.prediction_head(scene_latent)
            output["map_attention"] = map_attention
            agent_mask = inputs.get("agent_mask")
            if agent_mask is not None:
                mask = agent_mask.to(
                    device=latent.device,
                    dtype=latent.dtype,
                )
                output["pred_traj"] = (
                    output["pred_traj"]
                    * mask.unsqueeze(-1).unsqueeze(-1)
                )
                output["mode_means"] = (
                    output["mode_means"]
                    * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                )
                output["mode_covariances"] = (
                    output["mode_covariances"]
                    * mask.unsqueeze(-1)
                    .unsqueeze(-1)
                    .unsqueeze(-1)
                    .unsqueeze(-1)
                )
                output["mode_logits"] = (
                    output["mode_logits"] * mask.unsqueeze(-1)
                )
                output["mode_probabilities"] = (
                    output["mode_probabilities"] * mask.unsqueeze(-1)
                )
            return output

        features = self.direct_decoder(latent).view(
            latent.size(0),
            self.num_modes,
            self.pred_len,
            self.hidden_dim,
        )
        pred_trajs = self.prediction_head(features).reshape(
            batch_size,
            num_agents,
            self.num_modes,
            self.pred_len,
            -1,
        )
        agent_mask = inputs.get("agent_mask")
        if self.num_modes == 1:
            single_prediction = pred_trajs.squeeze(-3)
            if agent_mask is not None:
                single_prediction = single_prediction * agent_mask.to(
                    device=single_prediction.device,
                    dtype=single_prediction.dtype,
                ).unsqueeze(-1).unsqueeze(-1)
            return single_prediction

        conf_logits = self.confidence_head(latent).reshape(
            batch_size,
            num_agents,
            self.num_modes,
        )
        confidences = torch.softmax(conf_logits, dim=-1)
        if agent_mask is not None:
            trajectory_mask = agent_mask.to(
                device=pred_trajs.device,
                dtype=pred_trajs.dtype,
            ).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            confidence_mask = agent_mask.to(
                device=conf_logits.device,
                dtype=conf_logits.dtype,
            ).unsqueeze(-1)
            pred_trajs = pred_trajs * trajectory_mask
            conf_logits = conf_logits * confidence_mask
            confidences = confidences * confidence_mask
        return {
            "pred_trajs": pred_trajs,
            "conf_logits": conf_logits,
            "confidences": confidences,
            "map_attention": map_attention,
        }
