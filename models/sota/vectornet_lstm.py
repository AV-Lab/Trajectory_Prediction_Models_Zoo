#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LSTM trajectory prediction with VectorNet scene context."""

import math

import torch
import torch.nn as nn

from models.base_model import BaseModel
from models.components.interaction.graph import GlobalPolylineAttention
from models.components.trajectory import DirectMLPDecoder


def _make_mlp(
    input_dim,
    output_dim,
    hidden_dim,
    num_layers,
    dropout,
):
    """Build a decoder MLP.

    Args:
        input_dim: Number of input features.
        output_dim: Number of output features.
        hidden_dim: Hidden-layer width, or ``None`` to reuse ``input_dim``.
        num_layers: Total number of linear layers.
        dropout: Dropout probability after hidden activations.

    Returns:
        A linear layer for one layer, otherwise a sequential MLP.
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


class VectorNetLSTM(BaseModel):
    """Predict multimodal trajectories from motion and VectorNet context.

    The model operates on a scene-layout batch. A shared LSTM encodes each
    agent's heading-aligned displacement history. A global attention graph
    supplies agent-interaction context, while the VectorNet map encoder
    supplies per-agent map tokens attended by the motion representation.
    These three representations are fused and decoded into ``num_modes``
    future displacement sequences plus confidence scores.

    ``preprocess`` converts raw scene objects into padded ``[B, N, ...]``
    tensors, builds the vector-map features, and rotates motion targets into
    each target agent's heading frame. ``postprocess`` rotates predictions
    back to world axes and reconstructs absolute trajectories through the
    configured postprocessor.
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
        num_interaction_layers,
        decoder_hidden_dim,
        decoder_num_layers,
        rotate_to_target_heading,
        preprocessor,
        map_preprocessor,
        postprocessor,
    ):
        """Initialize the VectorNet-LSTM predictor.

        Args:
            prediction_head: Projects decoder features to trajectory values.
            map_encoder: Encodes vector-map tensors into map tokens.
            obs_len: Number of observed trajectory states.
            pred_len: Number of future states to predict.
            input_dim: Motion-coordinate feature dimension.
            embedding_dim: LSTM input-embedding dimension.
            hidden_dim: LSTM, interaction, and fused-context dimension.
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout probability for the LSTM and decoder MLPs.
            num_modes: Number of predicted trajectory hypotheses.
            num_interaction_layers: Number of global agent-attention layers.
            decoder_hidden_dim: Hidden width of decoder MLPs.
            decoder_num_layers: Number of linear layers in decoder MLPs.
            rotate_to_target_heading: Required VectorNet-LSTM frame invariant.
            preprocessor: Builds trajectory and displacement tensors.
            map_preprocessor: Builds heading-aligned vector-map tensors.
            postprocessor: Reconstructs final absolute trajectories.

        Returns:
            None.
        """
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.input_dim = int(input_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.num_modes = int(num_modes)
        self.prediction_head = prediction_head
        self.map_encoder = map_encoder
        self.map_preprocessor = map_preprocessor
        self.rotate_to_target_heading = bool(rotate_to_target_heading)
        self.output_dim = (
            None if prediction_head is None else prediction_head.output_dim
        )
        self._validate_parameters()
        self.map_preprocessor.rotate_to_target_heading = True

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

        self.map_dim = int(
            getattr(map_encoder, "embedding_dim", self.hidden_dim)
        )
        self.map_query = nn.Linear(self.hidden_dim, self.map_dim)
        self.map_key = nn.Linear(self.map_dim + 2, self.map_dim)
        self.interaction_graph = GlobalPolylineAttention(
            hidden_dim=self.hidden_dim,
            num_layers=num_interaction_layers,
        )
        self.context_fusion = nn.Sequential(
            nn.Linear(
                self.hidden_dim + self.map_dim + self.hidden_dim,
                self.hidden_dim,
            ),
            nn.ReLU(),
        )

        self.direct_decoder = DirectMLPDecoder(
            input_dim=self.hidden_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=self.num_modes,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )
        self.confidence_head = _make_mlp(
            input_dim=self.hidden_dim,
            output_dim=self.num_modes,
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )

    def _validate_parameters(self):
        """Validate configured VectorNet-LSTM parameters.

        Args:
            None.

        Returns:
            None.
        """
        if not hasattr(
            self.map_preprocessor,
            "rotate_to_target_heading",
        ):
            raise ValueError(
                "VectorNetLSTM requires a vector-map preprocessor."
            )
        if not self.rotate_to_target_heading:
            raise ValueError(
                "VectorNetLSTM requires heading-aligned coordinates."
            )

    @staticmethod
    def _world_to_local(vectors, heading):
        """Rotate world-axis vectors into target-heading coordinates.

        Args:
            vectors: Tensor ending in two coordinate channels.
            heading: Target heading broadcastable over ``vectors``.

        Returns:
            Rotated tensor with the same shape as ``vectors``.
        """
        heading = heading.to(device=vectors.device, dtype=vectors.dtype)
        cosine = torch.cos(heading)
        sine = torch.sin(heading)
        while cosine.dim() < vectors.dim() - 1:
            cosine = cosine.unsqueeze(-1)
            sine = sine.unsqueeze(-1)
        x = vectors[..., 0]
        y = vectors[..., 1]
        return torch.stack(
            [cosine * x + sine * y, -sine * x + cosine * y],
            dim=-1,
        )

    @staticmethod
    def _local_to_world(vectors, heading):
        """Rotate target-heading vectors back into world coordinates.

        Args:
            vectors: Tensor ending in two coordinate channels.
            heading: Target heading broadcastable over ``vectors``.

        Returns:
            Rotated tensor with the same shape as ``vectors``.
        """
        heading = heading.to(device=vectors.device, dtype=vectors.dtype)
        cosine = torch.cos(heading)
        sine = torch.sin(heading)
        while cosine.dim() < vectors.dim() - 1:
            cosine = cosine.unsqueeze(-1)
            sine = sine.unsqueeze(-1)
        x = vectors[..., 0]
        y = vectors[..., 1]
        return torch.stack(
            [cosine * x - sine * y, sine * x + cosine * y],
            dim=-1,
        )

    def preprocess(self, batch):
        """Convert raw scene objects into padded model inputs and targets.

        Args:
            batch: Scene-layout dictionary containing ``objects`` and optional
                corresponding ``samples`` with map data.

        Returns:
            A copy of ``batch`` with ``input``, ``output``, and ``metadata``.
        """
        if not isinstance(batch, dict):
            raise TypeError("VectorNetLSTM.preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("VectorNetLSTM expects the scene layout.")

        raw_scenes, selected_indices, scenes = (
            self._collect_scene_objects(batch)
        )
        samples = batch.get("samples", [])
        max_agents = max(
            max((len(objects) for objects in scenes), default=0),
            1,
        )
        trajectory_input, trajectory_output = self._collect_agent_tensors(
            scenes,
            max_agents,
        )

        map_features, target_heading = self._prepare_map_features(
            scenes,
            samples,
            max_agents,
        )
        model_input = {
            **trajectory_input,
            "target_heading": target_heading,
            "map_features": map_features,
            "pred_len": self.pred_len,
        }
        local_future = self._world_to_local(
            trajectory_output["future_disp"],
            target_heading,
        )
        model_input["obs_disp"] = self._world_to_local(
            model_input["obs_disp"],
            target_heading,
        )
        trajectory_output["future_disp"] = local_future
        trajectory_output["target"] = local_future

        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = trajectory_output
        model_batch["metadata"] = self._build_metadata(
            batch,
            raw_scenes,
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

    def _collect_agent_tensors(self, scenes, max_agents):
        """Preprocess and pad all selected agent trajectories.

        Args:
            scenes: Selected object dictionaries grouped by scene.
            max_agents: Padded agent dimension shared across the batch.

        Returns:
            ``(model_input, model_output)`` dictionaries containing motion
            tensors, masks, targets, and last observed positions.
        """
        batch_size = len(scenes)
        obs_traj = torch.zeros(
            batch_size, max_agents, self.obs_len, self.input_dim
        )
        obs_disp = torch.zeros(
            batch_size, max_agents, self.obs_len - 1, self.input_dim
        )
        obs_mask = torch.zeros(
            batch_size, max_agents, self.obs_len, dtype=torch.bool
        )
        last_position = torch.zeros(
            batch_size, max_agents, self.input_dim
        )
        future_disp = torch.zeros(
            batch_size, max_agents, self.pred_len, self.input_dim
        )
        future_traj = torch.zeros_like(future_disp)
        future_mask = torch.zeros(
            batch_size, max_agents, self.pred_len, dtype=torch.bool
        )
        agent_mask = torch.zeros(
            batch_size, max_agents, dtype=torch.bool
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
                obs_traj[scene_index, agent_index] = processed["obs_traj"]
                obs_disp[scene_index, agent_index] = processed["obs_disp"]
                obs_mask[scene_index, agent_index] = processed["obs_mask"]
                last_position[scene_index, agent_index] = processed[
                    "last_position"
                ]
                agent_mask[scene_index, agent_index] = True
                target_agent[scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
                if "future_disp" in processed:
                    future_disp[scene_index, agent_index] = processed[
                        "future_disp"
                    ]
                    future_traj[scene_index, agent_index] = processed[
                        "future_traj"
                    ]
                    future_mask[scene_index, agent_index] = processed[
                        "future_mask"
                    ]

        model_input = {
            "obs_traj": obs_traj,
            "obs_disp": obs_disp,
            "obs_mask": obs_mask,
            "agent_mask": agent_mask,
            "last_position": last_position,
            "target_agent": target_agent,
        }
        model_output = {
            "target": future_disp,
            "mask": future_mask & target_agent.unsqueeze(-1),
            "future_traj": future_traj,
            "future_disp": future_disp,
            "future_mask": future_mask,
            "last_position": last_position,
            "target_agent": target_agent,
            "agent_mask": agent_mask,
        }
        return model_input, model_output

    @staticmethod
    def _build_metadata(batch, raw_scenes, scenes, selected_indices):
        """Build identifiers and object-count metadata for a model batch.

        Args:
            batch: Original scene-layout batch.
            raw_scenes: Unfiltered object lists.
            scenes: Object lists selected by the scene loader.
            selected_indices: Original indices retained in each scene.

        Returns:
            Metadata dictionary aligned with the padded model tensors.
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
            "num_agents": [len(objects) for objects in scenes],
            "num_objects": [
                len(objects) for objects in raw_scenes
            ],
        }

    def _prepare_map_features(self, scenes, samples, max_agents):
        """Build and batch per-agent vector-map features.

        Args:
            scenes: Selected object dictionaries grouped by scene.
            samples: Raw sample dictionaries containing map data.
            max_agents: Padded agent dimension shared across the batch.

        Returns:
            ``(map_features, target_heading)`` with batched map tensors and one
            heading per padded agent slot.
        """
        per_scene = []
        headings = []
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
            heading = tensor_features.pop(
                "target_headings",
                torch.zeros(len(objects), dtype=torch.float32),
            )
            per_scene.append(tensor_features)
            headings.append(heading)

        if not per_scene:
            raise ValueError("VectorNetLSTM cannot batch empty scenes.")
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
                        "Map tensor keys must match across scenes."
                    )
                value = features[key]
                if value.shape[1:] != reference.shape[1:]:
                    raise ValueError(
                        f"Map feature {key!r} has inconsistent shape."
                    )
                count = min(max_agents, int(value.shape[0]))
                output[scene_index, :count] = value[:count]
            batched[key] = output

        target_heading = torch.zeros(len(per_scene), max_agents)
        for scene_index, heading in enumerate(headings):
            count = min(max_agents, int(heading.shape[0]))
            target_heading[scene_index, :count] = heading[:count]
        return batched, target_heading

    def _encode_motion(self, inputs):
        """Encode per-agent observed motion with the shared LSTM.

        Args:
            inputs: Model-input dictionary containing observation tensors and
                an optional ``agent_mask``.

        Returns:
            ``(motion_context, hidden, agent_mask)`` where motion context is
            ``[B, N, hidden_dim]`` and hidden is the full LSTM hidden state.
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
        motion_context = hidden[-1].reshape(
            batch_size,
            num_agents,
            self.hidden_dim,
        )

        agent_mask = inputs.get("agent_mask")
        if agent_mask is None:
            agent_mask = torch.ones(
                batch_size,
                num_agents,
                dtype=torch.bool,
                device=motion_context.device,
            )
        else:
            agent_mask = agent_mask.to(
                device=motion_context.device,
                dtype=torch.bool,
            )
        return motion_context, hidden, agent_mask

    def _encode_interaction(self, motion_context, agent_mask):
        """Encode global agent interactions.

        Args:
            motion_context: Per-agent motion features ``[B, N, hidden_dim]``.
            agent_mask: Valid-agent mask ``[B, N]``.

        Returns:
            Per-agent interaction features ``[B, N, hidden_dim]``.
        """
        return self.interaction_graph(motion_context, agent_mask)

    def _encode_map(self, inputs):
        """Encode preprocessed vector-map tensors.

        Args:
            inputs: Model-input dictionary containing ``map_features``.

        Returns:
            ``(map_tokens, map_mask, map_positions)`` from the map encoder.
        """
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
        return encoded_map

    def _fuse_context(
        self,
        motion_context,
        map_context,
        interaction_context,
        agent_mask,
    ):
        """Fuse motion, map, and interaction features.

        Args:
            motion_context: Motion features ``[B, N, hidden_dim]``.
            map_context: Attended map features ``[B, N, map_dim]``.
            interaction_context: Agent features ``[B, N, hidden_dim]``.
            agent_mask: Valid-agent mask ``[B, N]``.

        Returns:
            Masked fused features ``[B, N, hidden_dim]``.
        """
        fused = self.context_fusion(torch.cat(
            [motion_context, map_context, interaction_context],
            dim=-1,
        ))
        return fused * agent_mask.unsqueeze(-1).to(dtype=fused.dtype)

    def _attend_map(
        self,
        motion_context,
        map_tokens,
        map_mask,
        map_positions,
    ):
        """Attend from each motion feature to its target-relative map tokens.

        Args:
            motion_context: Per-agent motion queries ``[B, N, hidden_dim]``.
            map_tokens: Encoded map tokens ``[B, N, P, map_dim]``.
            map_mask: Valid-map-token mask ``[B, N, P]``.
            map_positions: Target-relative token positions ``[B, N, P, 2]``.

        Returns:
            ``(map_context, attention_weights)`` for every agent.
        """
        map_mask = map_mask.to(
            device=map_tokens.device,
            dtype=torch.bool,
        )
        positions = map_positions.to(
            device=map_tokens.device,
            dtype=map_tokens.dtype,
        )
        query = self.map_query(motion_context).unsqueeze(-2)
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

    def postprocess(self, raw_output, model_input):
        """Restore world axes and absolute coordinates.

        Args:
            raw_output: Forward output containing local ``pred_trajs``.
            model_input: Preprocessed input containing headings and anchors.

        Returns:
            Output dictionary with world-frame trajectories.
        """
        world_output = dict(raw_output)
        world_output["pred_trajs"] = self._local_to_world(
            raw_output["pred_trajs"],
            model_input["target_heading"],
        )
        if self.postprocessor is None:
            return world_output
        return self.postprocessor.process(
            world_output,
            model_input["last_position"],
        )

    @torch.no_grad()
    def predict(self, sample):
        """Predict trajectories for one raw scene sample.

        Args:
            sample: Raw scene dictionary containing ``objects`` and map data.

        Returns:
            Standard prediction dictionary with trajectories, probabilities,
            and ``None`` covariances.
        """
        batch = {
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        }
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device

        def move_to_device(value):
            """Move nested prediction inputs to the model device.

            Args:
                value: Tensor or nested container of model-input values.

            Returns:
                The same structure with every tensor moved to ``device``.
            """
            if torch.is_tensor(value):
                return value.to(device)
            if isinstance(value, dict):
                return {
                    key: move_to_device(item)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [move_to_device(item) for item in value]
            if isinstance(value, tuple):
                return tuple(move_to_device(item) for item in value)
            return value

        model_input = move_to_device(model_batch["input"])
        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        return {
            "trajectories": output["pred_trajs"],
            "probabilities": output["confidences"],
            "covariances": None,
        }

    def forward(self, inputs):
        """Encode scene context and decode multimodal trajectories.

        Args:
            inputs: Preprocessed model-input dictionary.

        Returns:
            Dictionary containing local predicted trajectories, confidence
            logits/probabilities, and map-attention weights.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError(
                "VectorNetLSTM pred_len must match its configured horizon."
            )

        motion_context, hidden, agent_mask = self._encode_motion(inputs)
        batch_size, num_agents = motion_context.shape[:2]
        interaction_context = self._encode_interaction(
            motion_context,
            agent_mask,
        )
        map_tokens, map_mask, map_positions = self._encode_map(inputs)
        map_context, map_attention = self._attend_map(
            motion_context,
            map_tokens,
            map_mask & agent_mask.unsqueeze(-1),
            map_positions,
        )
        fused = self._fuse_context(
            motion_context,
            map_context,
            interaction_context,
            agent_mask,
        )
        hidden = hidden.clone()
        hidden[-1] = fused.reshape(
            batch_size * num_agents,
            self.hidden_dim,
        )
        latent = hidden[-1]
        features = self.direct_decoder(latent)
        pred_trajs = self.prediction_head(features).reshape(
            batch_size,
            num_agents,
            self.num_modes,
            self.pred_len,
            -1,
        )
        conf_logits = self.confidence_head(latent).reshape(
            batch_size,
            num_agents,
            self.num_modes,
        )
        confidences = torch.softmax(conf_logits, dim=-1)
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
