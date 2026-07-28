#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import torch
import torch.nn as nn

from models.base_model import BaseModel


def _make_mlp(input_dim, output_dim, hidden_dim=None, num_layers=2, dropout=0.0):
    """
    Build a simple MLP with ReLU activations.

    Args:
        input_dim (int): Input feature size.
        output_dim (int): Output feature size.
        hidden_dim (int or None): Hidden size (defaults to input_dim).
        num_layers (int): Number of linear layers (>= 1).
        dropout (float): Dropout probability between hidden layers.

    Returns:
        nn.Module: The MLP.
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
    """Direct multimodal LSTM using attention over reusable map tokens."""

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
        rotate_to_target_heading,
        preprocessor,
        map_preprocessor,
        postprocessor,
    ):
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        if prediction_head is None:
            raise ValueError("ContextLSTM requires a prediction_head.")
        if map_encoder is None:
            raise ValueError("ContextLSTM requires a map_encoder.")
        if map_preprocessor is None:
            raise ValueError("ContextLSTM requires a map_preprocessor.")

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
        self.output_dim = prediction_head.output_dim
        map_rotation = getattr(
            map_preprocessor,
            "rotate_to_target_heading",
            None,
        )
        self.rotate_to_target_heading = (
            bool(map_rotation)
            if rotate_to_target_heading is None
            else bool(rotate_to_target_heading)
        )
        if (
            map_rotation is not None
            and bool(map_rotation) != self.rotate_to_target_heading
        ):
            raise ValueError(
                "model.rotate_to_target_heading must match "
                "map_preprocessor.rotate_to_target_heading."
            )

        map_num_points = getattr(map_encoder, "num_points", None)
        preprocessor_num_points = getattr(map_preprocessor, "num_points", None)
        if (
            map_num_points is not None
            and preprocessor_num_points is not None
            and int(map_num_points) != int(preprocessor_num_points)
        ):
            raise ValueError(
                "map_encoder.num_points must match map_preprocessor.num_points."
            )
        map_num_routes = getattr(map_encoder, "num_routes", None)
        preprocessor_num_routes = getattr(map_preprocessor, "num_routes", None)
        if (
            map_num_routes is not None
            and preprocessor_num_routes is not None
            and int(map_num_routes) != int(preprocessor_num_routes)
        ):
            raise ValueError(
                "map_encoder.num_routes must match map_preprocessor.num_routes."
            )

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
        self.map_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim + self.map_dim, self.hidden_dim),
            nn.ReLU(),
        )

        self.num_modes = int(num_modes)
        if self.num_modes < 1:
            raise ValueError("num_modes must be at least 1.")

        decoder_output_dim = self.num_modes * self.pred_len * self.hidden_dim
        self.direct_decoder = _make_mlp(
            input_dim=self.hidden_dim,
            output_dim=decoder_output_dim,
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

    def preprocess(self, batch):
        """Build trajectory tensors and component-specific map tensors."""
        if not isinstance(batch, dict):
            raise TypeError("ContextLSTM.preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("ContextLSTM expects the scene dataloader layout.")
        if self.preprocessor is None:
            raise ValueError("ContextLSTM requires a trajectory preprocessor.")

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
            [objects[object_index] for object_index in indices]
            for objects, indices in zip(raw_scenes, selected_indices)
        ]
        samples = batch.get("samples", [])
        batch_size = len(scenes)
        max_agents = max(max((len(objects) for objects in scenes), default=0), 1)

        obs_traj = torch.zeros(batch_size, max_agents, self.obs_len, self.input_dim)
        obs_disp = torch.zeros(batch_size, max_agents, self.obs_len - 1, self.input_dim)
        obs_mask = torch.zeros(batch_size, max_agents, self.obs_len, dtype=torch.bool)
        last_position = torch.zeros(batch_size, max_agents, self.input_dim)
        future_disp = torch.zeros(batch_size, max_agents, self.pred_len, self.input_dim)
        future_traj = torch.zeros(batch_size, max_agents, self.pred_len, self.input_dim)
        future_mask = torch.zeros(batch_size, max_agents, self.pred_len, dtype=torch.bool)
        agent_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        target_agent = torch.zeros(batch_size, max_agents, dtype=torch.bool)

        for scene_index, objects in enumerate(scenes):
            for agent_index, obj in enumerate(objects):
                processed = self.preprocessor.process(
                    past_traj=obj.get("past_traj", []),
                    current_state=obj.get("current_state"),
                    future_traj=obj.get("future_traj", []),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue

                obs_traj[scene_index, agent_index] = processed["obs_traj"]
                obs_disp[scene_index, agent_index] = processed["obs_disp"]
                obs_mask[scene_index, agent_index] = processed["obs_mask"]
                last_position[scene_index, agent_index] = processed["last_position"]
                agent_mask[scene_index, agent_index] = True
                target_agent[scene_index, agent_index] = bool(obj.get("target_agent", True))

                if "future_disp" in processed:
                    future_disp[scene_index, agent_index] = processed["future_disp"]
                    future_traj[scene_index, agent_index] = processed["future_traj"]
                    future_mask[scene_index, agent_index] = processed["future_mask"]

        map_features, target_heading = self._batch_map_features(
            scenes=scenes,
            samples=samples,
            max_agents=max_agents,
        )
        if self.rotate_to_target_heading:
            obs_disp = self._world_to_local(obs_disp, target_heading)
            future_disp = self._world_to_local(future_disp, target_heading)

        model_input = {
            "obs_traj": obs_traj,
            "obs_disp": obs_disp,
            "obs_mask": obs_mask,
            "agent_mask": agent_mask,
            "last_position": last_position,
            "target_heading": target_heading,
            "target_agent": target_agent,
            "map_features": map_features,
            "pred_len": self.pred_len,
        }
        model_output = {
            "target": future_disp,
            "mask": future_mask,
            "future_traj": future_traj,
            "future_disp": future_disp,
            "future_mask": future_mask,
            "last_position": last_position,
            "target_agent": target_agent,
            "agent_mask": agent_mask,
        }

        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = model_output
        model_batch["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [
                [obj.get("track_id") for obj in objects]
                for objects in scenes
            ],
            "class_names": [
                [obj.get("agent_class", obj.get("class", "unknown")) for obj in objects]
                for objects in scenes
            ],
            "selected_indices": selected_indices,
            "num_agents": [len(objects) for objects in scenes],
            "num_objects": [len(objects) for objects in raw_scenes],
        }
        return model_batch

    def _batch_map_features(self, scenes, samples, max_agents):
        """
        Batch the tensor dictionary emitted by any fixed-shape map preprocessor.

        Non-tensor diagnostic fields such as layer names and track ids remain
        outside the model contract and are intentionally not batched.
        """
        per_scene = []
        per_scene_headings = []
        tensor_keys = None

        for scene_index, objects in enumerate(scenes):
            sample = samples[scene_index] if scene_index < len(samples) else {}
            if not isinstance(sample, dict):
                sample = {}
            features = self.map_preprocessor.process_sample(
                sample,
                objects=objects,
            )
            tensor_features = {
                key: value
                for key, value in features.items()
                if torch.is_tensor(value)
            }
            target_headings = tensor_features.pop("target_headings", None)
            if target_headings is None:
                if self.rotate_to_target_heading:
                    raise ValueError(
                        "Heading-aligned ContextLSTM requires the map "
                        "preprocessor to return target_headings."
                    )
                target_headings = torch.zeros(len(objects), dtype=torch.float32)
            per_scene_headings.append(target_headings)
            if not tensor_features:
                raise ValueError(
                    "Map preprocessor must return at least one tensor feature."
                )
            keys = tuple(sorted(tensor_features))
            if tensor_keys is None:
                tensor_keys = keys
            elif keys != tensor_keys:
                raise ValueError(
                    "Map preprocessor tensor keys must be consistent across scenes."
                )
            per_scene.append(tensor_features)

        if not per_scene:
            raise ValueError("ContextLSTM cannot preprocess an empty scene batch.")

        batched = {}
        for key in tensor_keys:
            reference = per_scene[0][key]
            if reference.dim() < 1:
                raise ValueError(
                    f"Map feature {key!r} must begin with an agent dimension."
                )
            output = torch.zeros(
                len(per_scene),
                max_agents,
                *reference.shape[1:],
                dtype=reference.dtype,
                device=reference.device,
            )
            for scene_index, features in enumerate(per_scene):
                value = features[key]
                if value.shape[1:] != reference.shape[1:]:
                    raise ValueError(
                        f"Map feature {key!r} has inconsistent trailing shape."
                    )
                count = min(max_agents, int(value.shape[0]))
                output[scene_index, :count] = value[:count]
            batched[key] = output

        target_heading = torch.zeros(len(per_scene), max_agents)
        for scene_index, headings in enumerate(per_scene_headings):
            count = min(max_agents, int(headings.shape[0]))
            target_heading[scene_index, :count] = headings[:count]
        return batched, target_heading

    @staticmethod
    def _world_to_local(vectors, heading):
        """Rotate world-axis vectors by -heading."""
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
        """Rotate target-heading-frame vectors back to world axes."""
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

    def _attend_map(self, motion_hidden, map_tokens, map_mask, map_positions):
        """Pool a variable set of map tokens using the motion state as query."""
        if map_tokens.dim() != 4 or map_tokens.size(-1) != self.map_dim:
            raise ValueError(
                f"map_tokens must have shape [B, N, P, {self.map_dim}]."
            )
        if map_mask.shape != map_tokens.shape[:-1]:
            raise ValueError("map_mask must have shape [B, N, P].")
        if map_positions.shape != (*map_tokens.shape[:-1], 2):
            raise ValueError("map_positions must have shape [B, N, P, 2].")
        if motion_hidden.shape != (
            map_tokens.size(0),
            map_tokens.size(1),
            self.hidden_dim,
        ):
            raise ValueError("motion_hidden must have shape [B, N, H].")

        map_mask = map_mask.to(device=map_tokens.device, dtype=torch.bool)
        positions = map_positions.to(
            device=map_tokens.device,
            dtype=map_tokens.dtype,
        )
        query = self.map_query(motion_hidden).unsqueeze(-2)
        keys = self.map_key(torch.cat([map_tokens, positions], dim=-1))
        scores = (query * keys).sum(dim=-1) / math.sqrt(self.map_dim)
        scores = scores.masked_fill(
            ~map_mask,
            torch.finfo(scores.dtype).min,
        )
        weights = torch.softmax(scores, dim=-1)
        weights = weights * map_mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        context = (weights.unsqueeze(-1) * map_tokens).sum(dim=-2)
        return torch.nan_to_num(context), torch.nan_to_num(weights)

    def _encode_and_fuse(self, inputs):
        """Encode motion, attend over map tokens, and fuse static context."""
        obs_input = inputs.get("obs_disp")
        if obs_input is None:
            obs_input = inputs["obs_traj"]

        batch_size, num_agents = obs_input.shape[0], obs_input.shape[1]
        flat = obs_input.reshape(batch_size * num_agents, obs_input.shape[2], self.input_dim)

        embedded = self.input_embedding(flat)
        _, (hidden, _) = self.encoder(embedded)

        map_features = inputs.get("map_features")
        if not isinstance(map_features, dict):
            raise TypeError("inputs['map_features'] must be a tensor dictionary.")
        encoded_map = self.map_encoder(**map_features)
        if not isinstance(encoded_map, tuple) or len(encoded_map) != 3:
            raise TypeError(
                "Map encoder must return (map_tokens, map_mask, map_positions)."
            )
        map_tokens, map_mask, map_positions = encoded_map
        agent_mask = inputs.get("agent_mask")
        if agent_mask is not None:
            map_mask = map_mask & agent_mask.to(
                device=map_mask.device,
                dtype=torch.bool,
            ).unsqueeze(-1)

        top = hidden[-1].reshape(
            batch_size,
            num_agents,
            self.hidden_dim,
        )
        map_context, map_attention = self._attend_map(
            top,
            map_tokens,
            map_mask,
            map_positions,
        )
        fused_top = self.map_fusion(
            torch.cat([top, map_context], dim=-1)
        ).reshape(batch_size * num_agents, self.hidden_dim)
        fused_hidden = hidden.clone()
        fused_hidden[-1] = fused_top

        return fused_hidden, batch_size, num_agents, map_attention

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move nested model inputs to the model device."""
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

    def postprocess(self, raw_output, model_input):
        """Convert raw output to absolute trajectories via the postprocessor."""
        if self.rotate_to_target_heading:
            raw_output = dict(raw_output)
            raw_output["pred_trajs"] = self._local_to_world(
                raw_output["pred_trajs"],
                model_input["target_heading"],
            )
        if self.postprocessor is None:
            return raw_output
        return self.postprocessor.process(raw_output, model_input["last_position"])

    @torch.no_grad()
    def predict(self, sample):
        """
        Scene-level public inference from one raw scene sample.

        Args:
            sample (dict): A scene sample (objects + map_data).

        Returns:
            tuple: (raw_output, final_output).
        """
        batch = {
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        }
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = self._move_to_device(model_batch["input"], device)
        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        return {
            "trajectories": output["pred_trajs"],
            "probabilities": output["confidences"],
            "covariances": None,
        }

    def forward(self, inputs):
        """Decode K future hypotheses directly from the map-fused state."""
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError(
                "ContextLSTM pred_len must match its configured horizon."
            )

        hidden, batch_size, num_agents, map_attention = (
            self._encode_and_fuse(inputs)
        )
        latent = hidden[-1]  # [B*N, H], already map-fused

        features = self.direct_decoder(latent).view(
            latent.size(0), self.num_modes, self.pred_len, self.hidden_dim
        )
        pred_trajs = self.prediction_head(features)
        conf_logits = self.confidence_head(latent)

        def _restore(value):
            return value.reshape(batch_size, num_agents, *value.shape[1:])

        return {
            "pred_trajs": _restore(pred_trajs),
            "conf_logits": _restore(conf_logits),
            "confidences": _restore(torch.softmax(conf_logits, dim=-1)),
            "map_attention": map_attention,
        }
