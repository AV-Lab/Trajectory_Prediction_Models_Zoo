#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base_model import BaseModel

from .agent_encoder import AgentPolylineEncoder
from .global_graph import VectorNetGlobalGraph
from .scene_preprocessor import VectorNetScenePreprocessor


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
        hidden_dim=128,
        num_local_layers=3,
        num_global_layers=1,
        decoder_hidden_dim=128,
        decoder_num_layers=2,
        node_mask_probability=0.1,
        preprocessor=None,
        postprocessor=None,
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

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.hidden_dim = int(hidden_dim)
        self.node_mask_probability = float(node_mask_probability)
        if not 0.0 <= self.node_mask_probability <= 1.0:
            raise ValueError("node_mask_probability must be in [0, 1].")
        if int(getattr(map_encoder, "embedding_dim", -1)) != self.hidden_dim:
            raise ValueError(
                "map_encoder.embedding_dim must match VectorNet hidden_dim."
            )

        self.prediction_head = prediction_head
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self.scene_preprocessor = VectorNetScenePreprocessor(
            trajectory_preprocessor=preprocessor,
            map_preprocessor=map_preprocessor,
            obs_len=self.obs_len,
            pred_len=self.pred_len,
        )
        self.agent_encoder = AgentPolylineEncoder(
            obs_len=self.obs_len,
            embedding_dim=self.hidden_dim,
            num_local_layers=num_local_layers,
        )
        self.global_input_projection = nn.Linear(
            self.hidden_dim + 2,
            self.hidden_dim,
        )
        self.global_graph = VectorNetGlobalGraph(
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
        return self.scene_preprocessor.process(batch)

    def forward(self, inputs):
        agent_tokens, agent_mask = self.agent_encoder(
            inputs["agent_vectors"],
            inputs["agent_vector_mask"],
            inputs["agent_types"],
            inputs["target_indicator"],
        )
        map_tokens, map_mask, _ = self.map_encoder(
            inputs["map_vectors"],
            inputs["vector_mask"],
            inputs["polyline_mask"],
            inputs["polyline_types"],
            inputs.get("map_positions"),
        )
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
        relative_positions = self.prediction_head.position(trajectory_output)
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
