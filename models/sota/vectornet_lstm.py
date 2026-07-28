#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from models.components.graph import GlobalAttentionGraph
from models.neural.lstm.context_lstm import ContextLSTM


class VectorNetLSTM(ContextLSTM):
    """
    LSTM motion encoder with VectorNet-style map and agent interaction.

    The model intentionally uses only repository data that is already available:
    observed 2D motion, vectorized map polylines, and neighboring-agent tracks.
    It does not require traffic-light or bounding-box history.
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
        if not hasattr(map_preprocessor, "rotate_to_target_heading"):
            raise ValueError(
                "VectorNetLSTM requires a vector-map preprocessor."
            )
        if not rotate_to_target_heading:
            raise ValueError(
                "VectorNetLSTM requires heading-aligned coordinates."
            )
        map_preprocessor.rotate_to_target_heading = rotate_to_target_heading
        super().__init__(
            prediction_head=prediction_head,
            map_encoder=map_encoder,
            obs_len=obs_len,
            pred_len=pred_len,
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            num_modes=num_modes,
            decoder_hidden_dim=decoder_hidden_dim,
            decoder_num_layers=decoder_num_layers,
            rotate_to_target_heading=rotate_to_target_heading,
            preprocessor=preprocessor,
            map_preprocessor=map_preprocessor,
            postprocessor=postprocessor,
        )

        self.interaction_graph = GlobalAttentionGraph(
            hidden_dim=self.hidden_dim,
            num_layers=num_interaction_layers,
        )
        self.map_fusion = nn.Sequential(
            nn.Linear(
                self.hidden_dim + self.map_dim + self.hidden_dim,
                self.hidden_dim,
            ),
            nn.ReLU(),
        )

    def _encode_and_fuse(self, inputs):
        """
        Encode and fuse the three supported feature streams.

        1. LSTM trajectory feature from each agent's observed displacements.
        2. VectorNet map feature pooled with the trajectory feature as query.
        3. Agent-interaction feature from global attention over the scene.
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
        trajectory_feature = hidden[-1].reshape(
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
                device=trajectory_feature.device,
            )
        else:
            agent_mask = agent_mask.to(
                device=trajectory_feature.device,
                dtype=torch.bool,
            )

        interaction_feature = self.interaction_graph(
            trajectory_feature,
            agent_mask,
        )

        map_features = inputs.get("map_features")
        if not isinstance(map_features, dict):
            raise TypeError("inputs['map_features'] must be a tensor dictionary.")
        encoded_map = self.map_encoder(**map_features)
        if not isinstance(encoded_map, tuple) or len(encoded_map) != 3:
            raise TypeError(
                "Map encoder must return (map_tokens, map_mask, map_positions)."
            )
        map_tokens, map_mask, map_positions = encoded_map
        map_mask = map_mask & agent_mask.unsqueeze(-1)
        map_feature, map_attention = self._attend_map(
            trajectory_feature,
            map_tokens,
            map_mask,
            map_positions,
        )

        fused = self.map_fusion(
            torch.cat(
                [
                    trajectory_feature,
                    map_feature,
                    interaction_feature,
                ],
                dim=-1,
            )
        )
        fused = fused * agent_mask.unsqueeze(-1).to(dtype=fused.dtype)

        fused_hidden = hidden.clone()
        fused_hidden[-1] = fused.reshape(
            batch_size * num_agents,
            self.hidden_dim,
        )
        return fused_hidden, batch_size, num_agents, map_attention
