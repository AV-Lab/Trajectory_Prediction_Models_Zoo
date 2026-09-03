#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VectorNet trajectory prediction with auxiliary node reconstruction."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base_model import BaseModel
from models.components.interaction.graph import GlobalPolylineAttention
from models.components.trajectory import MLPDecoder
from utils.neural import build_mlp


class VectorNetModel(BaseModel):
    """Predict target trajectories from vectorized agents and map geometry.

    Raw scene objects are converted into target-centered, heading-aligned map
    and agent polylines. A shared local VectorNet encoder produces polyline
    tokens, which are combined with their spatial identifiers and processed by
    a global attention graph. Target-agent tokens are decoded into future
    relative positions. During training, randomly masked scene tokens are also
    reconstructed to provide the auxiliary node-completion objective.

    ``preprocess`` returns padded ``[B, N, ...]`` inputs and target masks.
    ``forward`` returns the head-specific trajectory tensor and the node
    reconstruction payload. ``postprocess`` restores world orientation and
    translates predictions to absolute coordinates.
    """

    def __init__(
        self,
        prediction_head,
        map_preprocessor,
        map_encoder,
        obs_len,
        pred_len,
        hidden_dim,
        num_global_layers,
        decoder_hidden_dim,
        decoder_num_layers,
        decoder_dropout,
        node_mask_probability,
        include_agent_polylines,
        rotate_to_target_heading,
        preprocessor,
        postprocessor,
    ):
        """Initialize the VectorNet predictor.

        Args:
            prediction_head: Projects decoder features to trajectory values.
            map_preprocessor: Builds map and past-agent vector polylines.
            map_encoder: Encodes map and agent polylines into scene tokens.
            obs_len: Number of observed trajectory states.
            pred_len: Number of future states to predict.
            hidden_dim: Token, graph, and decoder feature dimension.
            num_global_layers: Number of global attention layers.
            decoder_hidden_dim: Hidden width of the trajectory decoder.
            decoder_num_layers: Number of trajectory-decoder linear layers.
            decoder_dropout: Dropout after hidden decoder activations.
            node_mask_probability: Training probability of masking a scene node.
            include_agent_polylines: Required VectorNet agent-context invariant.
            rotate_to_target_heading: Required heading-aligned frame invariant.
            preprocessor: Builds relative trajectory targets and anchors.
            postprocessor: Translates relative predictions to absolute positions.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.hidden_dim = int(hidden_dim)
        self.node_mask_probability = float(node_mask_probability)
        self.include_agent_polylines = bool(include_agent_polylines)
        self.rotate_to_target_heading = bool(rotate_to_target_heading)
        self.prediction_head = prediction_head
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self._validate_parameters()
        self.global_input_projection = nn.Linear(
            self.hidden_dim + 2,
            self.hidden_dim,
        )
        self.global_graph = GlobalPolylineAttention(
            hidden_dim=self.hidden_dim,
            num_layers=num_global_layers,
        )
        self.trajectory_decoder = MLPDecoder(
            input_dim=self.hidden_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=1,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_num_layers,
            dropout=decoder_dropout,
        )
        self.node_reconstruction_head = build_mlp(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_layers=2,
        )

    def _validate_parameters(self):
        """Validate configured VectorNet parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError("VectorNetModel requires a prediction_head.")
        if self.map_preprocessor is None or self.map_encoder is None:
            raise ValueError(
                "VectorNetModel requires a map_preprocessor and map_encoder."
            )
        if self.preprocessor is None:
            raise ValueError(
                "VectorNetModel requires the relative-position preprocessor."
            )
        if not self.include_agent_polylines:
            raise ValueError("VectorNet requires agent polylines.")
        if not self.rotate_to_target_heading:
            raise ValueError(
                "VectorNet requires heading-aligned coordinates."
            )
        if not 0.0 <= self.node_mask_probability <= 1.0:
            raise ValueError("node_mask_probability must be in [0, 1].")
        if (
            int(getattr(self.map_encoder, "embedding_dim", -1))
            != self.hidden_dim
        ):
            raise ValueError(
                "map_encoder.embedding_dim must match VectorNet hidden_dim."
            )

    def preprocess(self, batch):
        """Assemble target-relative scene inputs and supervision tensors.

        Args:
            batch: Scene-layout dictionary containing ``objects`` and optional
                corresponding map ``samples``.

        Returns:
            A copy of ``batch`` with ``input``, ``output``, and ``metadata``.
        """
        if not isinstance(batch, dict):
            raise TypeError("VectorNet preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("VectorNet expects the scene dataloader layout.")

        raw_scenes, selected_indices, scenes = (
            self._collect_scene_objects(batch)
        )
        samples = batch.get("samples", [])
        max_agents = max(
            max((len(scene) for scene in scenes), default=0),
            1,
        )
        trajectory_data = self._collect_trajectory_targets(
            scenes,
            max_agents,
        )
        agent_mask = trajectory_data["agent_mask"]
        target_slot_mask = agent_mask & trajectory_data["target_agent"]
        target_indices = torch.arange(max_agents).unsqueeze(0).expand(
            len(scenes),
            -1,
        )
        vector_features = self._prepare_vector_features(
            scenes,
            samples,
            trajectory_data["valid_indices_by_scene"],
            target_slot_mask,
            trajectory_data["future_relative"],
            max_agents,
            cache_namespace=batch.get("cache_namespace"),
        )
        training_mask = (
            trajectory_data["future_mask"]
            & target_slot_mask.unsqueeze(-1)
        )
        local_future = vector_features.pop("future_relative")
        model_input = {
            **vector_features,
            "target_indices": target_indices,
            "target_agent": target_slot_mask,
            "last_position": trajectory_data["last_position"],
        }
        model_output = {
            "target": local_future,
            "mask": training_mask,
            "future_mask": trajectory_data["future_mask"],
            "last_position": trajectory_data["last_position"],
            "target_agent": target_slot_mask,
            "agent_mask": agent_mask,
        }
        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = model_output
        model_batch["metadata"] = self._build_metadata(
            batch,
            scenes,
            selected_indices,
        )
        return model_batch

    @staticmethod
    def _collect_scene_objects(batch):
        """Read the objects already selected by the scene loader.

        Args:
            batch: Scene-layout batch dictionary.

        Returns:
            ``(raw_scenes, selected_indices, scenes)`` preserving the loader's
            mapping from selected objects to their original scene positions.
        """
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        raw_scenes = [
            sample.get("objects", [])
            if isinstance(sample, dict)
            else []
            for sample in samples
        ]
        if len(raw_scenes) != len(scenes):
            raw_scenes = scenes
        selected_indices = batch.get("selected_indices")
        if selected_indices is None:
            selected_indices = [
                list(range(len(objects)))
                for objects in scenes
            ]
        return raw_scenes, selected_indices, scenes

    def _collect_trajectory_targets(self, scenes, max_agents):
        """Preprocess agent anchors, future targets, and validity masks.

        Args:
            scenes: Selected object dictionaries grouped by scene.
            max_agents: Padded agent dimension shared across the batch.

        Returns:
            Dictionary containing anchors, future tensors, agent masks, and
            valid object indices for each scene.
        """
        batch_size = len(scenes)
        last_position = torch.zeros(batch_size, max_agents, 2)
        future_relative = torch.zeros(
            batch_size, max_agents, self.pred_len, 2
        )
        future_mask = torch.zeros(
            batch_size, max_agents, self.pred_len, dtype=torch.bool
        )
        agent_mask = torch.zeros(
            batch_size, max_agents, dtype=torch.bool
        )
        target_agent = torch.zeros_like(agent_mask)
        valid_indices_by_scene = []

        for batch_index, objects in enumerate(scenes):
            valid_indices = []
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
                last_position[batch_index, agent_index] = processed[
                    "last_position"
                ]
                agent_mask[batch_index, agent_index] = True
                target_agent[batch_index, agent_index] = bool(
                    obj["target_agent"]
                )
                if "future_traj" in processed:
                    future_relative[batch_index, agent_index] = processed[
                        "future_traj"
                    ]
                    future_mask[batch_index, agent_index] = processed[
                        "future_mask"
                    ]
                valid_indices.append(agent_index)
            valid_indices_by_scene.append(valid_indices)

        return {
            "last_position": last_position,
            "future_relative": future_relative,
            "future_mask": future_mask,
            "agent_mask": agent_mask,
            "target_agent": target_agent,
            "valid_indices_by_scene": valid_indices_by_scene,
        }

    def _prepare_vector_features(
        self,
        scenes,
        samples,
        valid_indices_by_scene,
        target_slot_mask,
        future_relative,
        max_agents,
        cache_namespace=None,
    ):
        """Build padded map and agent-polyline features for every target.

        Args:
            scenes: Selected object dictionaries grouped by scene.
            samples: Raw sample dictionaries containing map data.
            valid_indices_by_scene: Preprocessor-valid object indices.
            target_slot_mask: Valid target-agent mask ``[B, N]``.
            future_relative: World-axis relative targets ``[B, N, T, 2]``.
            max_agents: Padded agent dimension shared across the batch.
            cache_namespace: Stable dataset and sequence-configuration
                namespace supplied by the scene dataloader. ``None`` safely
                bypasses persistent feature caching.

        Returns:
            Dictionary containing vector features, spatial identifiers, target
            headings, and heading-aligned future targets.
        """
        batch_size = len(scenes)
        map_shape = (
            batch_size,
            max_agents,
            self.map_preprocessor.max_polylines,
            self.map_preprocessor.max_vectors,
        )
        map_vectors = torch.zeros(*map_shape, 4)
        vector_mask = torch.zeros(*map_shape, dtype=torch.bool)
        polyline_mask = torch.zeros(*map_shape[:3], dtype=torch.bool)
        polyline_types = torch.zeros(*map_shape[:3], dtype=torch.long)
        map_positions = torch.zeros(*map_shape[:3], 2)
        target_heading = torch.zeros(batch_size, max_agents)

        agent_shape = (
            batch_size,
            max_agents,
            max_agents,
            self.obs_len - 1,
        )
        agent_vectors = torch.zeros(*agent_shape, 4)
        agent_vector_mask = torch.zeros(*agent_shape, dtype=torch.bool)
        agent_polyline_mask = torch.zeros(
            *agent_shape[:3], dtype=torch.bool
        )
        agent_types = torch.zeros(*agent_shape[:3], dtype=torch.long)
        agent_vector_attributes = torch.zeros(*agent_shape, 2)
        agent_positions = torch.zeros(*agent_shape[:3], 2)

        for batch_index, valid_indices in enumerate(valid_indices_by_scene):
            if not valid_indices:
                continue
            sample = (
                samples[batch_index]
                if batch_index < len(samples)
                else {}
            )
            if not isinstance(sample, dict):
                sample = {}
            valid_objects = [
                scenes[batch_index][index] for index in valid_indices
            ]
            cache_identity = self._map_cache_identity(
                cache_namespace,
                sample,
                valid_objects,
            )
            features = self.map_preprocessor.process_sample(
                sample,
                objects=valid_objects,
                include_agent_polylines=self.include_agent_polylines,
                rotate_to_target_heading=self.rotate_to_target_heading,
                max_agent_vectors=self.obs_len - 1,
                cache_identity=cache_identity,
            )

            for local_index, agent_index in enumerate(valid_indices):
                if not target_slot_mask[batch_index, agent_index]:
                    continue
                heading = features["target_headings"][local_index]
                target_heading[batch_index, agent_index] = heading
                future_relative[
                    batch_index,
                    agent_index,
                ] = self._world_to_local(
                    future_relative[batch_index, agent_index],
                    heading,
                )
                map_vectors[batch_index, agent_index] = features[
                    "map_vectors"
                ][local_index]
                vector_mask[batch_index, agent_index] = features[
                    "vector_mask"
                ][local_index]
                polyline_mask[batch_index, agent_index] = features[
                    "polyline_mask"
                ][local_index]
                polyline_types[batch_index, agent_index] = features[
                    "polyline_types"
                ][local_index]
                map_positions[batch_index, agent_index] = features[
                    "map_positions"
                ][local_index]

                for local_source_index, source_agent_index in enumerate(
                    valid_indices
                ):
                    agent_vectors[
                        batch_index, agent_index, source_agent_index
                    ] = features["agent_vectors"][
                        local_index, local_source_index
                    ]
                    agent_vector_mask[
                        batch_index, agent_index, source_agent_index
                    ] = features["agent_vector_mask"][
                        local_index, local_source_index
                    ]
                    agent_polyline_mask[
                        batch_index, agent_index, source_agent_index
                    ] = features["agent_polyline_mask"][
                        local_index, local_source_index
                    ]
                    agent_types[
                        batch_index, agent_index, source_agent_index
                    ] = features["agent_types"][
                        local_index, local_source_index
                    ]
                    agent_vector_attributes[
                        batch_index, agent_index, source_agent_index
                    ] = features["agent_vector_attributes"][
                        local_index, local_source_index
                    ]
                    agent_positions[
                        batch_index, agent_index, source_agent_index
                    ] = features["agent_positions"][
                        local_index, local_source_index
                    ]

        return {
            "agent_vectors": agent_vectors,
            "agent_vector_mask": agent_vector_mask,
            "agent_polyline_mask": agent_polyline_mask,
            "agent_types": agent_types,
            "agent_vector_attributes": agent_vector_attributes,
            "agent_positions": agent_positions,
            "agent_identifiers": self._minimum_start_coordinates(
                agent_vectors,
                agent_vector_mask,
            ),
            "map_vectors": map_vectors,
            "vector_mask": vector_mask,
            "polyline_mask": polyline_mask,
            "polyline_types": polyline_types,
            "map_positions": map_positions,
            "map_identifiers": self._minimum_start_coordinates(
                map_vectors,
                vector_mask,
            ),
            "target_heading": target_heading,
            "future_relative": future_relative,
        }

    @staticmethod
    def _map_cache_identity(namespace, sample, objects):
        """Build a stable ordered identity for VectorMap feature caching."""
        if namespace is None or not isinstance(sample, dict):
            return None
        sample_id = sample.get("sample_id")
        track_ids = [obj.get("track_id") for obj in objects]
        if sample_id is None or any(track_id is None for track_id in track_ids):
            return None
        return {
            "namespace": namespace,
            "sample_id": sample_id,
            "scene_id": sample.get("scene_id"),
            "track_ids": track_ids,
        }

    @staticmethod
    def _build_metadata(batch, scenes, selected_indices):
        """Build identifiers and object-count metadata for a model batch.

        Args:
            batch: Original scene-layout batch.
            scenes: Object lists selected by the scene loader.
            selected_indices: Original indices retained in each scene.

        Returns:
            Metadata dictionary aligned with the padded model tensors.
        """
        return {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "selected_indices": selected_indices,
            "track_ids": [
                [obj.get("track_id") for obj in scene]
                for scene in scenes
            ],
            "num_agents": [len(scene) for scene in scenes],
        }

    @staticmethod
    def _minimum_start_coordinates(vectors, vector_mask):
        """Return the minimum valid vector-start coordinate per polyline.

        Args:
            vectors: Polyline vectors ending in four start/end coordinates.
            vector_mask: Boolean validity mask matching ``vectors[..., 0]``.

        Returns:
            Spatial identifiers with shape ``vectors.shape[:-2] + (2,)``.
        """
        starts = vectors[..., :2]
        masked = starts.masked_fill(
            ~vector_mask.unsqueeze(-1),
            torch.finfo(starts.dtype).max,
        )
        identifiers = masked.min(dim=-2).values
        valid = vector_mask.any(dim=-1).unsqueeze(-1)
        return torch.where(
            valid,
            identifiers,
            torch.zeros_like(identifiers),
        )

    @staticmethod
    def _world_to_local(points, heading):
        """Rotate world-axis vectors into the target frame.

        Args:
            points: Tensor ending in two coordinate channels.
            heading: Target heading broadcastable over ``points``.

        Returns:
            Rotated tensor with the same shape as ``points``.
        """
        heading = torch.as_tensor(
            heading,
            device=points.device,
            dtype=points.dtype,
        )
        cosine = torch.cos(heading)
        sine = torch.sin(heading)
        while cosine.dim() < points.dim() - 1:
            cosine = cosine.unsqueeze(-1)
            sine = sine.unsqueeze(-1)
        x = points[..., 0]
        y = points[..., 1]
        return torch.stack(
            [cosine * x + sine * y, -sine * x + cosine * y],
            dim=-1,
        )

    @staticmethod
    def _local_to_world(points, heading):
        """Rotate target-frame vectors back into world axes.

        Args:
            points: Tensor ending in two coordinate channels.
            heading: Target heading broadcastable over ``points``.

        Returns:
            Rotated tensor with the same shape as ``points``.
        """
        heading = heading.to(device=points.device, dtype=points.dtype)
        cosine = torch.cos(heading)
        sine = torch.sin(heading)
        while cosine.dim() < points.dim() - 1:
            cosine = cosine.unsqueeze(-1)
            sine = sine.unsqueeze(-1)
        x = points[..., 0]
        y = points[..., 1]
        return torch.stack(
            [cosine * x - sine * y, sine * x + cosine * y],
            dim=-1,
        )

    @staticmethod
    def _local_covariance_to_world(covariance, heading):
        """Rotate local trajectory covariances into world axes.

        Args:
            covariance: Covariance tensor ending in ``[2, 2]``.
            heading: Target heading broadcastable over covariance trajectories.

        Returns:
            World-axis covariance tensor with the same shape.
        """
        heading = heading.to(
            device=covariance.device,
            dtype=covariance.dtype,
        )
        cosine = torch.cos(heading)
        sine = torch.sin(heading)
        rotation = torch.stack(
            [cosine, -sine, sine, cosine],
            dim=-1,
        ).reshape(*heading.shape, 2, 2)
        while rotation.dim() < covariance.dim():
            rotation = rotation.unsqueeze(-3)
        return rotation @ covariance @ rotation.transpose(-1, -2)

    def forward(self, inputs):
        """Encode scene nodes and predict trajectories and masked nodes.

        Args:
            inputs: Preprocessed VectorNet input dictionary.

        Returns:
            Dictionary containing the head-specific trajectory output and node
            reconstruction prediction, target, and mask.
        """
        scene_tokens, scene_mask, identifiers, num_agents = (
            self._encode_scene(inputs)
        )
        (
            visible_tokens,
            normalized_tokens,
            reconstruction_mask,
        ) = self._mask_reconstruction_nodes(scene_tokens, scene_mask)
        global_input = self.global_input_projection(
            torch.cat([visible_tokens, identifiers], dim=-1)
        )
        global_input = global_input * scene_mask.unsqueeze(-1).to(
            dtype=global_input.dtype
        )
        contextual_tokens = self.global_graph(global_input, scene_mask)
        target_tokens, target_mask = self._select_target_tokens(
            contextual_tokens,
            num_agents,
            inputs,
        )
        trajectory = self._decode_trajectory(target_tokens, target_mask)
        reconstructed_tokens = self.node_reconstruction_head(
            contextual_tokens
        )
        return {
            "trajectory": trajectory,
            "node_reconstruction": {
                "prediction": reconstructed_tokens,
                "target": normalized_tokens.detach(),
                "mask": reconstruction_mask,
            },
        }

    def _encode_scene(self, inputs):
        """Encode map and agent polylines into one scene-token sequence.

        Args:
            inputs: Preprocessed vector-map and agent-polyline tensors.

        Returns:
            ``(scene_tokens, scene_mask, identifiers, num_agents)`` ready for
            normalization and global graph processing.
        """
        encoded = self.map_encoder.encode_scene(
            map_vectors=inputs["map_vectors"],
            vector_mask=inputs["vector_mask"],
            polyline_mask=inputs["polyline_mask"],
            polyline_types=inputs["polyline_types"],
            map_positions=inputs.get("map_positions"),
            agent_vectors=inputs["agent_vectors"],
            agent_vector_mask=inputs["agent_vector_mask"],
            agent_polyline_mask=inputs["agent_polyline_mask"],
            agent_types=inputs["agent_types"],
            agent_positions=inputs.get("agent_positions"),
            agent_vector_attributes=inputs["agent_vector_attributes"],
        )
        agent_tokens, agent_mask, _ = encoded["agents"]
        map_tokens, map_mask, _ = encoded["map"]
        scene_tokens = torch.cat([agent_tokens, map_tokens], dim=-2)
        scene_mask = torch.cat([agent_mask, map_mask], dim=-1)
        identifiers = torch.cat(
            [
                inputs["agent_identifiers"],
                inputs["map_identifiers"],
            ],
            dim=-2,
        ).to(device=scene_tokens.device, dtype=scene_tokens.dtype)
        return scene_tokens, scene_mask, identifiers, agent_tokens.size(-2)

    def _mask_reconstruction_nodes(self, scene_tokens, scene_mask):
        """Normalize scene tokens and mask a random training subset.

        Args:
            scene_tokens: Encoded tokens ``[..., P, hidden_dim]``.
            scene_mask: Valid-token mask ``[..., P]``.

        Returns:
            ``(visible_tokens, normalized_tokens, reconstruction_mask)``.
        """
        normalized_tokens = F.normalize(scene_tokens, p=2, dim=-1)
        normalized_tokens = normalized_tokens * scene_mask.unsqueeze(-1).to(
            dtype=normalized_tokens.dtype
        )
        reconstruction_mask = torch.zeros_like(scene_mask)
        if self.training and self.node_mask_probability > 0.0:
            reconstruction_mask = (
                torch.rand(
                    scene_mask.shape,
                    device=scene_mask.device,
                )
                < self.node_mask_probability
            ) & scene_mask

        visible_tokens = normalized_tokens.masked_fill(
            reconstruction_mask.unsqueeze(-1),
            0.0,
        )
        return visible_tokens, normalized_tokens, reconstruction_mask

    def _select_target_tokens(self, contextual_tokens, num_agents, inputs):
        """Gather contextualized target-agent tokens.

        Args:
            contextual_tokens: Global graph output ``[..., P, hidden_dim]``.
            num_agents: Number of leading agent-polyline tokens.
            inputs: Model inputs containing target indices and target mask.

        Returns:
            ``(target_tokens, target_mask)`` aligned with padded agent slots.
        """
        contextual_agents = contextual_tokens[..., :num_agents, :]
        target_indices = inputs["target_indices"].to(
            device=contextual_agents.device,
            dtype=torch.long,
        )
        gather_index = target_indices.unsqueeze(-1).unsqueeze(-1).expand(
            *target_indices.shape,
            1,
            self.hidden_dim,
        )
        target_tokens = contextual_agents.gather(
            dim=-2,
            index=gather_index,
        ).squeeze(-2)
        target_mask = inputs["target_agent"].to(
            device=target_tokens.device,
            dtype=torch.bool,
        )
        target_tokens = target_tokens * target_mask.unsqueeze(-1).to(
            dtype=target_tokens.dtype
        )
        return target_tokens, target_mask

    def _decode_trajectory(self, target_tokens, target_mask):
        """Decode target tokens through the configured prediction head.

        Args:
            target_tokens: Contextual target features ``[..., hidden_dim]``.
            target_mask: Boolean mask matching ``target_tokens.shape[:-1]``.

        Returns:
            Masked head-specific trajectory tensor.
        """
        decoder_features = self.trajectory_decoder(target_tokens).squeeze(-3)
        trajectory = self.prediction_head(decoder_features)
        trajectory = trajectory * target_mask.unsqueeze(-1).unsqueeze(-1).to(
            dtype=trajectory.dtype
        )
        return trajectory

    def postprocess(self, raw_output, model_input):
        """Restore world-frame absolute trajectories and covariances.

        Args:
            raw_output: Forward output containing head-specific trajectory data.
            model_input: Preprocessed inputs containing headings and anchors.

        Returns:
            Standard prediction dictionary with trajectories, probabilities,
            and optional covariance matrices.
        """
        trajectory_output = raw_output["trajectory"]
        local_positions = self.prediction_head.position(trajectory_output)
        relative_positions = self._local_to_world(
            local_positions,
            model_input["target_heading"],
        )
        covariances = self._covariances_from_output(trajectory_output)
        if covariances is not None:
            covariances = self._local_covariance_to_world(
                covariances,
                model_input["target_heading"],
            )
            covariances = covariances.unsqueeze(-4)
        prediction = {
            "trajectories": relative_positions.unsqueeze(-3),
            "probabilities": None,
            "covariances": covariances,
        }
        if self.postprocessor is None:
            return prediction
        return self.postprocessor.process(
            prediction,
            model_input["last_position"],
        )

    @staticmethod
    def _covariances_from_output(output):
        """Convert supported trajectory-head channels to covariance matrices.

        Args:
            output: Tensor whose last dimension has 2, 4, or 5 channels.

        Returns:
            ``None`` for point output, otherwise covariance tensors ending in
            ``[2, 2]``.
        """
        if output.size(-1) == 2:
            return None
        if output.size(-1) == 4:
            variances = torch.exp(output[..., 2:4])
            return torch.diag_embed(variances)
        if output.size(-1) != 5:
            raise ValueError(
                "VectorNet trajectory output must have 2, 4, or 5 channels."
            )

        variance_x = torch.exp(output[..., 2])
        variance_y = torch.exp(output[..., 3])
        correlation = output[..., 4]
        covariance_xy = correlation * torch.sqrt(variance_x * variance_y)
        return torch.stack(
            [
                variance_x,
                covariance_xy,
                covariance_xy,
                variance_y,
            ],
            dim=-1,
        ).reshape(*output.shape[:-1], 2, 2)

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample.

        Args:
            samples: A scene-layout batch or one canonical scene sample.

        Returns:
            A scene-layout batch preserving scene and agent grouping.
        """
        if not isinstance(samples, dict):
            raise TypeError(
                "VectorNet expects a scene-layout batch or one canonical "
                "sample."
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

    @staticmethod
    def _flatten_target_track_ids(track_ids_by_scene, target_mask):
        """Select track IDs in the same order as flattened target tensors."""
        target_mask = target_mask.detach().to(device="cpu", dtype=torch.bool)
        track_ids = []
        for scene_index, scene_track_ids in enumerate(track_ids_by_scene):
            for agent_index, track_id in enumerate(scene_track_ids):
                if bool(target_mask[scene_index, agent_index]):
                    track_ids.append(track_id)
        return track_ids

    @staticmethod
    def _move_to_device(value, device):
        """Recursively move prediction and model-input tensors."""
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: VectorNetModel._move_to_device(item, device)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                VectorNetModel._move_to_device(item, device)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                VectorNetModel._move_to_device(item, device)
                for item in value
            )
        return value

    @torch.no_grad()
    def predict(self, samples):
        """Predict trajectories for a scene batch or canonical sample.

        Args:
            samples: SceneLoader batch or canonical scene sample.

        Returns:
            Flat CPU prediction dictionary aligned with target-agent track IDs.
        """
        batch = self.prepare_batch(samples)
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = self._move_to_device(model_batch["input"], device)
        was_training = self.training
        self.eval()
        try:
            raw_output = self.forward(model_input)
            output = self.postprocess(raw_output, model_input)
        finally:
            self.train(was_training)

        target_mask = model_input["target_agent"]
        prediction = {
            "trajectories": output["trajectories"][target_mask],
            "probabilities": (
                None
                if output["probabilities"] is None
                else output["probabilities"][target_mask]
            ),
            "covariances": (
                None
                if output["covariances"] is None
                else output["covariances"][target_mask]
            ),
            "track_ids": self._flatten_target_track_ids(
                model_batch["metadata"]["track_ids"],
                target_mask,
            ),
        }
        return self._move_to_device(prediction, torch.device("cpu"))
