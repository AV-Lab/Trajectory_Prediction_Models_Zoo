#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base_model import BaseModel
from models.components.graph import GlobalAttentionGraph


def _build_mlp(input_dim, hidden_dim, output_dim, num_layers):
    num_layers = int(num_layers)
    if num_layers <= 0:
        raise ValueError("num_layers must be positive.")
    if num_layers == 1:
        return nn.Linear(int(input_dim), int(output_dim))

    layers = []
    current_dim = int(input_dim)
    for _ in range(num_layers - 1):
        layers.extend(
            [nn.Linear(current_dim, int(hidden_dim)), nn.ReLU()]
        )
        current_dim = int(hidden_dim)
    layers.append(nn.Linear(current_dim, int(output_dim)))
    return nn.Sequential(*layers)


class VectorNetModel(BaseModel):
    """Complete VectorNet predictor with graph-based node reconstruction."""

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
        node_mask_probability,
        include_agent_polylines,
        rotate_to_target_heading,
        preprocessor,
        postprocessor,
    ):
        super().__init__(
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        if prediction_head is None:
            raise ValueError("VectorNetModel requires a prediction_head.")
        if map_preprocessor is None or map_encoder is None:
            raise ValueError(
                "VectorNetModel requires a map_preprocessor and map_encoder."
            )
        if preprocessor is None:
            raise ValueError(
                "VectorNetModel requires the relative-position preprocessor."
            )
        if not include_agent_polylines:
            raise ValueError("VectorNet requires agent polylines.")
        if not rotate_to_target_heading:
            raise ValueError(
                "VectorNet requires heading-aligned coordinates."
            )

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.hidden_dim = int(hidden_dim)
        self.node_mask_probability = float(node_mask_probability)
        self.include_agent_polylines = bool(include_agent_polylines)
        self.rotate_to_target_heading = bool(rotate_to_target_heading)
        if not 0.0 <= self.node_mask_probability <= 1.0:
            raise ValueError("node_mask_probability must be in [0, 1].")
        if int(getattr(map_encoder, "embedding_dim", -1)) != self.hidden_dim:
            raise ValueError(
                "map_encoder.embedding_dim must match VectorNet hidden_dim."
            )

        self.prediction_head = prediction_head
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self.global_input_projection = nn.Linear(
            self.hidden_dim + 2,
            self.hidden_dim,
        )
        self.global_graph = GlobalAttentionGraph(
            hidden_dim=self.hidden_dim,
            num_layers=num_global_layers,
        )
        self.trajectory_decoder = _build_mlp(
            input_dim=self.hidden_dim,
            hidden_dim=decoder_hidden_dim,
            output_dim=self.pred_len * self.hidden_dim,
            num_layers=decoder_num_layers,
        )
        self.node_reconstruction_head = _build_mlp(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_layers=2,
        )

    def preprocess(self, batch):
        """Assemble target-relative map, agent, and supervision tensors."""
        if not isinstance(batch, dict):
            raise TypeError("VectorNet preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("VectorNet expects the scene dataloader layout.")

        raw_scenes = batch.get("objects", [])
        selected_indices = [
            [
                index
                for index, obj in enumerate(objects)
                if bool(obj.get("use_as_past", True))
            ]
            for objects in raw_scenes
        ]
        scenes = [
            [objects[index] for index in indices]
            for objects, indices in zip(raw_scenes, selected_indices)
        ]
        samples = batch.get("samples", [])
        batch_size = len(scenes)
        max_agents = max(
            max((len(scene) for scene in scenes), default=0),
            1,
        )

        last_position = torch.zeros(batch_size, max_agents, 2)
        target_heading = torch.zeros(batch_size, max_agents)
        future_relative = torch.zeros(
            batch_size,
            max_agents,
            self.pred_len,
            2,
        )
        future_mask = torch.zeros(
            batch_size,
            max_agents,
            self.pred_len,
            dtype=torch.bool,
        )
        agent_mask = torch.zeros(
            batch_size,
            max_agents,
            dtype=torch.bool,
        )
        target_agent = torch.zeros(
            batch_size,
            max_agents,
            dtype=torch.bool,
        )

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
                    obj.get("target_agent", True)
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

        target_slot_mask = agent_mask & target_agent
        target_indices = torch.arange(max_agents).unsqueeze(0).expand(
            batch_size,
            -1,
        )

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

        agent_shape = (
            batch_size,
            max_agents,
            max_agents,
            self.obs_len - 1,
        )
        agent_vectors = torch.zeros(*agent_shape, 4)
        agent_vector_mask = torch.zeros(*agent_shape, dtype=torch.bool)
        agent_polyline_mask = torch.zeros(
            *agent_shape[:3],
            dtype=torch.bool,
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
            features = self.map_preprocessor.process_sample(
                sample,
                objects=valid_objects,
                include_agent_polylines=self.include_agent_polylines,
                rotate_to_target_heading=self.rotate_to_target_heading,
                max_agent_vectors=self.obs_len - 1,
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
                        batch_index,
                        agent_index,
                        source_agent_index,
                    ] = features["agent_vectors"][
                        local_index,
                        local_source_index,
                    ]
                    agent_vector_mask[
                        batch_index,
                        agent_index,
                        source_agent_index,
                    ] = features["agent_vector_mask"][
                        local_index,
                        local_source_index,
                    ]
                    agent_polyline_mask[
                        batch_index,
                        agent_index,
                        source_agent_index,
                    ] = features["agent_polyline_mask"][
                        local_index,
                        local_source_index,
                    ]
                    agent_types[
                        batch_index,
                        agent_index,
                        source_agent_index,
                    ] = features["agent_types"][
                        local_index,
                        local_source_index,
                    ]
                    agent_vector_attributes[
                        batch_index,
                        agent_index,
                        source_agent_index,
                    ] = features["agent_vector_attributes"][
                        local_index,
                        local_source_index,
                    ]
                    agent_positions[
                        batch_index,
                        agent_index,
                        source_agent_index,
                    ] = features["agent_positions"][
                        local_index,
                        local_source_index,
                    ]

        map_identifiers = self._minimum_start_coordinates(
            map_vectors,
            vector_mask,
        )
        agent_identifiers = self._minimum_start_coordinates(
            agent_vectors,
            agent_vector_mask,
        )
        training_mask = (
            future_mask
            & target_slot_mask.unsqueeze(-1)
        )
        model_input = {
            "agent_vectors": agent_vectors,
            "agent_vector_mask": agent_vector_mask,
            "agent_polyline_mask": agent_polyline_mask,
            "agent_types": agent_types,
            "agent_vector_attributes": agent_vector_attributes,
            "agent_positions": agent_positions,
            "target_indices": target_indices,
            "target_agent": target_slot_mask,
            "agent_identifiers": agent_identifiers,
            "map_vectors": map_vectors,
            "vector_mask": vector_mask,
            "polyline_mask": polyline_mask,
            "polyline_types": polyline_types,
            "map_positions": map_positions,
            "map_identifiers": map_identifiers,
            "last_position": last_position,
            "target_heading": target_heading,
        }
        model_output = {
            "target": future_relative,
            "mask": training_mask,
            "future_mask": future_mask,
            "last_position": last_position,
            "target_agent": target_slot_mask,
            "agent_mask": agent_mask,
        }
        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = model_output
        model_batch["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "selected_indices": selected_indices,
            "track_ids": [
                [obj.get("track_id") for obj in scene]
                for scene in scenes
            ],
            "num_agents": [len(scene) for scene in scenes],
        }
        return model_batch

    @staticmethod
    def _minimum_start_coordinates(vectors, vector_mask):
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
        """Rotate world-axis vectors by -heading into the target frame."""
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
        """Rotate target-frame vectors by +heading into world axes."""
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
        """Apply R Sigma R^T to local-frame trajectory covariances."""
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
        global_input = self.global_input_projection(
            torch.cat([visible_tokens, identifiers], dim=-1)
        )
        global_input = global_input * scene_mask.unsqueeze(-1).to(
            dtype=global_input.dtype
        )
        contextual_tokens = self.global_graph(global_input, scene_mask)

        num_agents = agent_tokens.size(-2)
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

        decoder_features = self.trajectory_decoder(target_tokens).view(
            *target_tokens.shape[:-1],
            self.pred_len,
            self.hidden_dim,
        )
        trajectory = self.prediction_head(decoder_features)
        trajectory = trajectory * target_mask.unsqueeze(-1).unsqueeze(-1).to(
            dtype=trajectory.dtype
        )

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

    def postprocess(self, raw_output, model_input):
        trajectory_output = raw_output["trajectory"]
        local_positions = self.prediction_head.position(trajectory_output)
        relative_positions = self._local_to_world(
            local_positions,
            model_input["target_heading"],
        )
        if self.postprocessor is None:
            absolute_positions = relative_positions
        else:
            absolute_positions = self.postprocessor.process(
                relative_positions,
                model_input["last_position"],
            )

        trajectories = absolute_positions.unsqueeze(-3)
        probabilities = torch.ones(
            *absolute_positions.shape[:-2],
            1,
            device=absolute_positions.device,
            dtype=absolute_positions.dtype,
        )
        covariances = self._covariances_from_output(trajectory_output)
        if covariances is not None:
            covariances = self._local_covariance_to_world(
                covariances,
                model_input["target_heading"],
            )
            covariances = covariances.unsqueeze(-4)
        return {
            "trajectories": trajectories,
            "probabilities": probabilities,
            "covariances": covariances,
        }

    @staticmethod
    def _covariances_from_output(output):
        if output.size(-1) == 2:
            return None
        if output.size(-1) == 4:
            variances = torch.exp(output[..., 2:4].clamp(-20.0, 20.0))
            return torch.diag_embed(variances)
        if output.size(-1) != 5:
            raise ValueError(
                "VectorNet trajectory output must have 2, 4, or 5 channels."
            )

        scale_x = torch.exp(output[..., 2].clamp(-20.0, 20.0))
        scale_y = torch.exp(output[..., 3].clamp(-20.0, 20.0))
        correlation = torch.tanh(output[..., 4])
        covariance_xy = correlation * scale_x * scale_y
        return torch.stack(
            [
                scale_x.square(),
                covariance_xy,
                covariance_xy,
                scale_y.square(),
            ],
            dim=-1,
        ).reshape(*output.shape[:-1], 2, 2)

    @torch.no_grad()
    def predict(self, sample):
        batch = {
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        }
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        model_input = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in model_batch["input"].items()
        }
        was_training = self.training
        self.eval()
        raw_output = self.forward(model_input)
        result = self.postprocess(raw_output, model_input)
        self.train(was_training)
        return result
