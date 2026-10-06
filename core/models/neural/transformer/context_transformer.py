#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Scene Transformer with optional category and graph context."""

import torch
import torch.nn as nn

from core.models.base_model import BaseModel
from core.models.components.context import (
    build_context_residual,
    category_ids_for_scenes,
    context_update,
)
from core.utils.categories import CANONICAL_CLASSES, UNKNOWN


class ContextTransformer(BaseModel):
    """Predict scene-agent futures from past motion and optional context.

    Observed motion is encoded temporally for every valid agent. Optional
    canonical category embeddings condition the motion through a gated
    residual, and a graph encoder can exchange information between agents.
    The future-query decoder attends only to past-derived memories, so future
    targets cannot leak into prediction.

    Input:
        Scene-layout batches containing object dictionaries.

    Returns:
        A raw ``[B,N,T,C]`` tensor for one mode, or point trajectories and
        confidences for ``K`` modes.
    """

    def __init__(
        self,
        prediction_head,
        obs_len,
        pred_len,
        input_dim,
        model_dim,
        num_heads,
        num_encoder_layers,
        num_decoder_layers,
        feedforward_dim,
        dropout,
        activation,
        norm_first,
        num_modes,
        preprocessor,
        postprocessor,
        interaction_preprocessor=None,
        interaction_encoder=None,
        use_category=False,
        category_embedding_dim=8,
    ):
        """Initialize trajectory, context, attention, and output components.

        Args:
            prediction_head: Decoder-feature projection.
            obs_len: Number of observed positions.
            pred_len: Number of predicted positions.
            input_dim: Trajectory coordinate dimension.
            model_dim: Transformer token dimension.
            num_heads: Attention heads per Transformer layer.
            num_encoder_layers: Temporal encoder depth.
            num_decoder_layers: Future decoder depth.
            feedforward_dim: Transformer feed-forward width.
            dropout: Transformer dropout probability.
            activation: Transformer activation name.
            norm_first: Whether normalization precedes each sublayer.
            num_modes: Number of directly decoded modes.
            preprocessor: Deterministic trajectory representation preprocessor.
            postprocessor: Absolute-position reconstruction postprocessor.
            interaction_preprocessor: Optional graph constructor.
            interaction_encoder: Optional graph message-passing encoder.
            use_category: Condition motion on the canonical agent category.
            category_embedding_dim: Width of the learned category embedding.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.prediction_head = prediction_head
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.num_encoder_layers = int(num_encoder_layers)
        self.num_decoder_layers = int(num_decoder_layers)
        self.feedforward_dim = int(feedforward_dim)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.norm_first = bool(norm_first)
        self.num_modes = int(num_modes)
        self.use_category = bool(use_category)
        self.category_embedding_dim = int(category_embedding_dim)
        fixed_observation_dim = getattr(self.preprocessor, "observation_dim", None)
        self.observation_dim = (
            int(fixed_observation_dim)
            if fixed_observation_dim is not None
            else self.input_dim + int(
                getattr(self.preprocessor, "observation_dim_offset", 0)
            )
        )
        self.observation_len = (
            self.obs_len + int(self.preprocessor.sequence_length_offset)
        )
        self._validate_parameters()

        self.input_projection = nn.Linear(self.observation_dim, self.model_dim)
        self.observation_embeddings = nn.Parameter(
            torch.empty(self.observation_len, self.model_dim)
        )
        self.future_embeddings = nn.Parameter(
            torch.empty(self.pred_len, self.model_dim)
        )
        self.mode_embeddings = nn.Parameter(
            torch.empty(self.num_modes, self.model_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.model_dim,
            nhead=self.num_heads,
            dim_feedforward=self.feedforward_dim,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True,
            norm_first=self.norm_first,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.model_dim,
            nhead=self.num_heads,
            dim_feedforward=self.feedforward_dim,
            dropout=self.dropout,
            activation=self.activation,
            batch_first=True,
            norm_first=self.norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_encoder_layers,
            norm=nn.LayerNorm(self.model_dim),
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=self.num_decoder_layers,
            norm=nn.LayerNorm(self.model_dim),
        )
        self.confidence_head = (
            nn.Linear(self.model_dim, self.num_modes)
            if self.num_modes > 1
            else None
        )
        self._reset_parameters()
        # Keep all shared seeded weights identical when toggling categories.
        self.category_embedding = (
            nn.Embedding(len(CANONICAL_CLASSES), self.category_embedding_dim)
            if self.use_category else None
        )
        self.category_context_projection, self.category_context_gate = (
            build_context_residual(
                self.model_dim,
                self.category_embedding_dim if self.use_category else 0,
            )
        )

    def _validate_parameters(self):
        """Validate scalar parameters and composed-component contracts.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None:
            raise ValueError("ContextTransformer requires a prediction_head.")
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("ContextTransformer requires trajectory processors.")
        if (self.interaction_preprocessor is None) != (
            self.interaction_encoder is None
        ):
            raise ValueError(
                "Interaction preprocessor and encoder must be configured together."
            )
        if self.obs_len < 2 or self.pred_len <= 0:
            raise ValueError("obs_len must be at least two and pred_len positive.")
        if self.input_dim <= 0 or self.model_dim <= 0:
            raise ValueError("input_dim and model_dim must be positive.")
        if self.observation_dim <= 0:
            raise ValueError("The observation dimension must be positive.")
        if self.category_embedding_dim < 1:
            raise ValueError("category_embedding_dim must be positive.")
        if self.observation_len <= 0:
            raise ValueError("The selected preprocessor yields no observations.")
        if self.num_heads <= 0 or self.model_dim % self.num_heads != 0:
            raise ValueError("model_dim must be divisible by positive num_heads.")
        if self.num_encoder_layers <= 0 or self.num_decoder_layers <= 0:
            raise ValueError("Transformer layer counts must be positive.")
        if self.feedforward_dim <= 0 or self.num_modes <= 0:
            raise ValueError("feedforward_dim and num_modes must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1).")
        if self.interaction_encoder is not None:
            if int(self.interaction_encoder.input_dim) != self.model_dim:
                raise ValueError("interaction_encoder.input_dim must equal model_dim.")
            if int(self.interaction_encoder.embedding_dim) != self.model_dim:
                raise ValueError(
                    "interaction_encoder.embedding_dim must equal model_dim."
                )
        if getattr(self.prediction_head, "trajectory_level", False):
            raise ValueError("ContextTransformer rejects trajectory-level heads.")
        if getattr(self.prediction_head, "requires_single_mode", False):
            if self.num_modes != 1:
                raise ValueError("The configured head requires num_modes=1.")
        if self.num_modes > 1 and int(self.prediction_head.output_dim) != 2:
            raise ValueError("Multimodal output requires the point head.")

    def _reset_parameters(self):
        """Initialize learned temporal and modal query embeddings.

        Args:
            None.

        Returns:
            None.
        """
        nn.init.normal_(self.observation_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.future_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.mode_embeddings, mean=0.0, std=0.02)

    def prepare_batch(self, samples):
        """Normalize a SceneLoader batch or one canonical scene sample."""
        if not isinstance(samples, dict):
            raise TypeError(
                "ContextTransformer expects a scene-layout batch or one "
                "canonical sample."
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
        return {
            "layout": "scene",
            "samples": [samples],
            "objects": [selected_objects],
            "selected_indices": [selected_indices],
            "num_objects": [len(objects)],
            "sample_ids": [sample_id],
            "scene_ids": [
                samples["scene_id"] if "scene_id" in samples else None
            ],
        }

    def _prepare_scene_objects(self, batch):
        """Preprocess agents and compact scenes without losing alignment."""
        source_indices = batch["selected_indices"]
        scenes, processed_scenes, selected_indices = [], [], []
        for scene_index, objects in enumerate(batch["objects"]):
            valid_objects, valid_processed, valid_indices = [], [], []
            for object_index, obj in enumerate(objects):
                processed = self._preprocess_object(obj)
                if processed is None:
                    continue
                valid_objects.append(obj)
                valid_processed.append(processed)
                valid_indices.append(source_indices[scene_index][object_index])
            scenes.append(valid_objects)
            processed_scenes.append(valid_processed)
            selected_indices.append(valid_indices)
        if not any(scenes):
            raise ValueError("ContextTransformer received no usable trajectories.")
        return scenes, processed_scenes, selected_indices

    def _collect_agent_tensors(
        self,
        scenes,
        processed_scenes,
        batch_size,
        max_agents,
    ):
        """Place compacted agents into padded trajectory tensors."""
        tensors = {
            "observation": torch.zeros(
                batch_size,
                max_agents,
                self.observation_len,
                self.observation_dim,
            ),
            "observation_mask": torch.zeros(
                batch_size,
                max_agents,
                self.observation_len,
                dtype=torch.bool,
            ),
            "last_position": torch.zeros(batch_size, max_agents, self.input_dim),
            "target": torch.zeros(
                batch_size, max_agents, self.pred_len, self.input_dim
            ),
            "future_mask": torch.zeros(
                batch_size, max_agents, self.pred_len, dtype=torch.bool
            ),
        }
        agent_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        target_agent = torch.zeros_like(agent_mask)
        for scene_index, objects in enumerate(scenes):
            for agent_index, (obj, processed) in enumerate(
                zip(objects, processed_scenes[scene_index])
            ):
                observation = processed[self.preprocessor.observation_field]
                observation_mask = processed["obs_mask"]
                if observation.size(0) != observation_mask.size(0):
                    observation_mask = observation_mask[1:] & observation_mask[:-1]
                tensors["observation"][scene_index, agent_index] = observation
                tensors["observation_mask"][scene_index, agent_index] = observation_mask
                tensors["last_position"][scene_index, agent_index] = processed["last_position"]
                target_field = self.preprocessor.target_field
                if target_field in processed:
                    tensors["target"][scene_index, agent_index] = processed[target_field]
                    tensors["future_mask"][scene_index, agent_index] = processed["future_mask"]
                agent_mask[scene_index, agent_index] = True
                target_agent[scene_index, agent_index] = bool(obj["target_agent"])
        return tensors, agent_mask, target_agent

    def _prepare_graphs(self, last_position, agent_mask, num_agents):
        """Construct optional sparse graph topology per scene.

        Args:
            last_position: Current positions ``[B,N,D]``.
            agent_mask: Valid-agent mask ``[B,N]``.
            num_agents: Unpadded scene sizes.

        Returns:
            Graph dictionary or ``None``.
        """
        if self.interaction_preprocessor is None:
            return None
        graphs = []
        for scene_index, count in enumerate(num_agents):
            graphs.append(self.interaction_preprocessor(
                positions=last_position[scene_index, :count],
                agent_mask=agent_mask[scene_index, :count],
            ))
        return {"graphs": graphs}

    @staticmethod
    def _build_metadata(batch, scenes, selected, num_agents):
        """Build scene-to-object alignment metadata.

        Args:
            batch: Original loader batch.
            scenes: Selected object lists.
            selected: Original selected indices.
            num_agents: Selected-agent counts.

        Returns:
            Prediction metadata dictionary.
        """
        return {
            "sample_ids": batch["sample_ids"],
            "scene_ids": batch["scene_ids"],
            "track_ids": [[obj["track_id"] for obj in scene] for scene in scenes],
            "class_names": [[obj.get("agent_class") or UNKNOWN for obj in scene] for scene in scenes],
            "selected_indices": selected,
            "num_agents": num_agents,
            "num_objects": batch["num_objects"],
        }

    def preprocess(self, batch):
        """Convert a scene-layout batch into model inputs and targets.

        Args:
            batch: Raw scene-layout batch.

        Returns:
            Batch copy containing ``input``, ``output``, and ``metadata``.
        """
        if not isinstance(batch, dict):
            raise TypeError("ContextTransformer.preprocess expects a batch dict.")
        if batch["layout"] != "scene":
            raise ValueError("ContextTransformer expects the scene layout.")
        scenes, processed_scenes, selected = self._prepare_scene_objects(batch)
        batch_size = len(scenes)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        tensors, agent_mask, target_agent = self._collect_agent_tensors(
            scenes, processed_scenes, batch_size, max_agents
        )
        num_agents = [len(scene) for scene in scenes]
        model_input = {
            "observation": tensors["observation"],
            "observation_mask": tensors["observation_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": agent_mask,
            "target_agent": target_agent,
        }
        if self.use_category:
            model_input["category_ids"] = category_ids_for_scenes(scenes, max_agents)
        graphs = self._prepare_graphs(
            tensors["last_position"], agent_mask, num_agents
        )
        if graphs is not None:
            model_input["graph_features"] = graphs
        training_mask = (
            tensors["future_mask"]
            & agent_mask.unsqueeze(-1)
            & target_agent.unsqueeze(-1)
        )
        return {
            "input": model_input,
            "output": {
                "target": tensors["target"],
                "mask": training_mask,
                "target_agent": target_agent,
                "agent_mask": agent_mask,
            },
            "metadata": self._build_metadata(
                batch, scenes, selected, num_agents
            ),
        }

    def _encode_observations(self, inputs):
        """Encode valid observed trajectory tokens per scene agent.

        Args:
            inputs: Model input dictionary.

        Returns:
            Tuple ``(memory, observation_mask, node_features)``.
        """
        observation = inputs["observation"]
        observation_mask = inputs["observation_mask"].to(dtype=torch.bool)
        if observation.dim() != 4 or observation.size(-1) != self.observation_dim:
            raise ValueError("observation must have shape [B,N,T,observation_dim].")
        if observation_mask.shape != observation.shape[:-1]:
            raise ValueError("observation_mask must have shape [B,N,T].")
        clean = torch.where(
            observation_mask.unsqueeze(-1),
            observation,
            torch.zeros_like(observation),
        )
        batch_size, num_agents, steps = clean.shape[:3]
        tokens = self.input_projection(clean)
        tokens = tokens + self.observation_embeddings.view(1, 1, steps, -1)
        flat_tokens = tokens.reshape(batch_size * num_agents, steps, self.model_dim)
        flat_mask = observation_mask.reshape(batch_size * num_agents, steps)
        safe_mask = flat_mask.clone()
        empty = ~safe_mask.any(dim=-1)
        safe_mask[empty, 0] = True
        encoded = self.encoder(flat_tokens, src_key_padding_mask=~safe_mask)
        encoded = encoded.reshape(batch_size, num_agents, steps, self.model_dim)
        encoded = encoded * observation_mask.unsqueeze(-1).to(encoded.dtype)
        indices = torch.arange(steps, device=encoded.device).view(1, 1, steps)
        last = torch.where(
            observation_mask, indices, torch.zeros_like(indices)
        ).max(-1).values
        nodes = encoded.gather(
            2, last.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, self.model_dim)
        ).squeeze(2)
        nodes = nodes * inputs["agent_mask"].unsqueeze(-1).to(nodes.dtype)
        return encoded, observation_mask, nodes

    def _context_memory(self, inputs, temporal_memory, temporal_mask, nodes):
        """Condition observed memory on categories and append graph tokens.

        Args:
            inputs: Model input dictionary with optional context features.
            temporal_memory: Encoded observation tokens ``[B,N,L,D]``.
            temporal_mask: Valid observation tokens ``[B,N,L]``.
            nodes: Last observed agent features ``[B,N,D]``.

        Returns:
            Tuple ``(memory, valid_mask, confidence_features)``.
        """
        if self.use_category:
            category_ids = inputs["category_ids"]
            if category_ids.shape != inputs["agent_mask"].shape:
                raise ValueError("category_ids must have shape [B,N].")
            residual = context_update(
                nodes,
                self.category_embedding(category_ids),
                self.category_context_projection,
                self.category_context_gate,
            )
            residual = residual * inputs["agent_mask"].unsqueeze(-1).to(residual.dtype)
            nodes = nodes + residual
            temporal_memory = temporal_memory + (
                residual.unsqueeze(-2) * temporal_mask.unsqueeze(-1).to(residual.dtype)
            )
        memories = [temporal_memory]
        masks = [temporal_mask]
        confidence = nodes
        if self.interaction_encoder is not None:
            graph_nodes = self.interaction_encoder(
                nodes, inputs["graph_features"], inputs["agent_mask"]
            )
            graph_mask = inputs["agent_mask"].unsqueeze(-1)
            memories.append(graph_nodes.unsqueeze(-2))
            masks.append(graph_mask)
            confidence = confidence + graph_nodes
        memory = torch.cat(memories, dim=-2)
        valid_mask = torch.cat(masks, dim=-1)
        empty_rows = ~valid_mask.any(dim=-1)
        if empty_rows.any():
            valid_mask = valid_mask.clone()
            valid_mask[..., 0] = valid_mask[..., 0] | empty_rows
        return memory, valid_mask, confidence

    def _decode_future(self, memory, memory_mask):
        """Decode learned future queries against past-derived memory.

        Args:
            memory: Context memory ``[B,N,M,D]``.
            memory_mask: Valid-memory mask ``[B,N,M]``.

        Returns:
            Decoder features ``[B,N,K,T,D]``.
        """
        batch_size, num_agents, memory_length = memory.shape[:3]
        queries = self.mode_embeddings.unsqueeze(1) + self.future_embeddings.unsqueeze(0)
        queries = queries.view(1, 1, self.num_modes, self.pred_len, self.model_dim)
        queries = queries.expand(batch_size, num_agents, -1, -1, -1)
        flat_queries = queries.reshape(-1, self.pred_len, self.model_dim)
        expanded_memory = memory.unsqueeze(2).expand(-1, -1, self.num_modes, -1, -1)
        expanded_mask = memory_mask.unsqueeze(2).expand(-1, -1, self.num_modes, -1)
        decoded = self.decoder(
            flat_queries,
            expanded_memory.reshape(-1, memory_length, self.model_dim),
            memory_key_padding_mask=~expanded_mask.reshape(-1, memory_length),
        )
        return decoded.reshape(
            batch_size, num_agents, self.num_modes, self.pred_len, self.model_dim
        )

    def forward(self, inputs):
        """Predict futures without reading any future target fields.

        Args:
            inputs: Preprocessed observations and optional context.

        Returns:
            Raw single-mode output or multimodal prediction dictionary.
        """
        temporal, temporal_mask, nodes = self._encode_observations(inputs)
        memory, memory_mask, confidence = self._context_memory(
            inputs, temporal, temporal_mask, nodes
        )
        raw = self.prediction_head(self._decode_future(memory, memory_mask))
        valid = inputs["agent_mask"].to(device=raw.device, dtype=raw.dtype)
        raw = raw * valid.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        if self.num_modes == 1:
            return raw.squeeze(-3)
        logits = self.confidence_head(confidence) * valid.unsqueeze(-1)
        probabilities = torch.softmax(logits, dim=-1) * valid.unsqueeze(-1)
        return {"pred_trajs": raw, "conf_logits": logits, "confidences": probabilities}

    def postprocess(self, raw_output, model_input):
        """Convert raw head output into absolute trajectory distributions."""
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
                    "ContextTransformer output has an unsupported channel dimension."
                )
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
        """Move nested model inputs to one device.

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
        if isinstance(value, tuple):
            return tuple(cls._move_to_device(item, device) for item in value)
        return value

    @torch.no_grad()
    def predict(self, samples):
        """Predict trajectories for a SceneLoader batch or canonical sample."""
        batch = self.prepare_batch(samples)
        model_batch = self.preprocess(batch)
        inputs = self._move_to_device(
            model_batch["input"], next(self.parameters()).device
        )
        was_training = self.training
        self.eval()
        try:
            output = self.postprocess(self.forward(inputs), inputs)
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
