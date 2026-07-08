#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from ...components.interaction import SocialPooling
from modules.preprocessors.interaction import HiddenStateGridPreprocessor
from training.registry import fetch_component


SOCIAL_LSTM_HEADS = {"point", "gaussian", "bivariate_gaussian"}


class SocialLSTM(nn.Module):
    """
    Scene-level SocialLSTM with hidden-state grid pooling.

    Expected input dict:
        obs_traj: [B, N, obs_len, 2]
        obs_disp: [B, N, obs_len - 1, 2]
        agent_mask: [B, N]
        pred_len: int

    Social pooling uses the previous top-layer LSTM hidden state for neighbors.
    During decoding, predicted positions are used to update the social grid.
    """

    def __init__(
        self,
        input_dim=2,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=2,
        dropout=0.0,
        output_type="point",
        output_dim=None,
        interaction_embedding_dim=32,
        interaction_hidden_dim=None,
        grid_size=4,
        cell_size=2.0,
        fusion_dim=None,
        social_aggregation="mean",
    ):
        super().__init__()

        output_type = self._normalize_output_type(output_type)
        expected_output_dim = self._default_output_dim(output_type)

        if output_dim is None:
            output_dim = expected_output_dim
        elif output_dim != expected_output_dim:
            raise ValueError(
                f"output_dim={output_dim} does not match output_type='{output_type}' "
                f"(expected {expected_output_dim})."
            )

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = int(num_layers)
        self.dropout = dropout
        self.output_type = output_type
        self.output_dim = output_dim
        self.interaction_embedding_dim = int(interaction_embedding_dim)

        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        self.motion_embedding = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.ReLU(),
        )
        self.social_preprocessor = HiddenStateGridPreprocessor(
            grid_size=grid_size,
            cell_size=cell_size,
            hidden_state_dim=hidden_dim,
            aggregation=social_aggregation,
        )
        self.social_pooling = SocialPooling(
            grid_size=grid_size,
            hidden_state_dim=hidden_dim,
            embedding_dim=self.interaction_embedding_dim,
            hidden_dim=interaction_hidden_dim,
            dropout=dropout,
        )

        if fusion_dim is None:
            fusion_dim = embedding_dim
        self.fusion_dim = int(fusion_dim)
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim + self.interaction_embedding_dim, self.fusion_dim),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=self.fusion_dim,
            hidden_size=hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        self.output_head = nn.Linear(hidden_dim, output_dim)

    def _normalize_output_type(self, output_type):
        output_type = fetch_component("head", output_type).name
        if output_type not in SOCIAL_LSTM_HEADS:
            valid = ", ".join(sorted(SOCIAL_LSTM_HEADS))
            raise ValueError(f"SocialLSTM output_type must be one of: {valid}.")
        return output_type

    def _default_output_dim(self, output_type):
        spec = fetch_component("head", output_type)
        return int(spec.defaults()["output_dim"])

    def prepare_inputs(self, inputs):
        if not isinstance(inputs, dict):
            raise ValueError("SocialLSTM expects an input dict from SceneLoader.")

        if "obs_traj" not in inputs:
            raise ValueError("SocialLSTM input is missing obs_traj.")
        if "obs_disp" not in inputs:
            raise ValueError("SocialLSTM input is missing obs_disp.")
        if "agent_mask" not in inputs:
            raise ValueError("SocialLSTM input is missing agent_mask. Use SceneLoader.")

        obs_traj = inputs["obs_traj"]
        obs_disp = inputs["obs_disp"]
        agent_mask = inputs["agent_mask"]
        pred_len = inputs.get("pred_len")

        if pred_len is None:
            raise ValueError("SocialLSTM input is missing pred_len.")

        self._validate_shapes(obs_traj, obs_disp, agent_mask)
        return obs_traj, obs_disp, agent_mask, int(pred_len)

    def _validate_shapes(self, obs_traj, obs_disp, agent_mask):
        if obs_traj.dim() != 4 or obs_traj.size(-1) != self.input_dim:
            raise ValueError(f"obs_traj must have shape [B, N, T, {self.input_dim}].")
        if obs_disp.dim() != 4 or obs_disp.size(-1) != self.input_dim:
            raise ValueError(f"obs_disp must have shape [B, N, T-1, {self.input_dim}].")
        if agent_mask.shape != obs_traj.shape[:2]:
            raise ValueError("agent_mask must have shape [B, N].")
        if obs_disp.shape[:2] != obs_traj.shape[:2]:
            raise ValueError("obs_disp and obs_traj must have matching [B, N] dimensions.")
        if obs_disp.size(2) != obs_traj.size(2) - 1:
            raise ValueError("obs_disp length must be obs_traj length - 1.")
        if obs_disp.size(2) < 1:
            raise ValueError("SocialLSTM needs at least one observed displacement.")

    def _initial_state(self, batch_size, num_agents, device, dtype):
        flat_agents = batch_size * num_agents
        hidden = torch.zeros(
            self.num_layers,
            flat_agents,
            self.hidden_dim,
            device=device,
            dtype=dtype,
        )
        cell = torch.zeros_like(hidden)
        return hidden, cell

    def _mask_state(self, hidden, cell, agent_mask):
        flat_mask = agent_mask.reshape(-1).to(device=hidden.device, dtype=hidden.dtype)
        flat_mask = flat_mask.view(1, -1, 1)
        return hidden * flat_mask, cell * flat_mask

    def _step(self, displacements, positions, agent_mask, hidden, cell):
        batch_size, num_agents = positions.shape[:2]

        top_hidden = hidden[-1].view(batch_size, num_agents, self.hidden_dim)
        motion_embedding = self.motion_embedding(displacements)
        social_features = self.social_preprocessor(
            positions=positions,
            agent_mask=agent_mask,
            hidden_states=top_hidden,
        )
        social_embedding = self.social_pooling(social_features)

        fused = self.fusion(torch.cat([motion_embedding, social_embedding], dim=-1))
        fused = fused * agent_mask[:, :, None].to(device=fused.device, dtype=fused.dtype)
        lstm_input = fused.reshape(batch_size * num_agents, 1, self.fusion_dim)

        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        hidden, cell = self._mask_state(hidden, cell, agent_mask)

        step_hidden = output.squeeze(1).view(batch_size, num_agents, self.hidden_dim)
        step_hidden = step_hidden * agent_mask[:, :, None].to(dtype=step_hidden.dtype)
        return step_hidden, hidden, cell

    def encode(self, obs_traj, obs_disp, agent_mask):
        batch_size, num_agents = obs_disp.shape[:2]
        hidden, cell = self._initial_state(
            batch_size=batch_size,
            num_agents=num_agents,
            device=obs_disp.device,
            dtype=obs_disp.dtype,
        )

        for step_idx in range(obs_disp.size(2)):
            _, hidden, cell = self._step(
                displacements=obs_disp[:, :, step_idx, :],
                positions=obs_traj[:, :, step_idx + 1, :],
                agent_mask=agent_mask,
                hidden=hidden,
                cell=cell,
            )

        return hidden, cell

    def decode(self, obs_traj, obs_disp, agent_mask, hidden, cell, pred_len):
        current_positions = obs_traj[:, :, -1, :]
        decoder_input = obs_disp[:, :, -1, :]
        predictions = []

        for _ in range(pred_len):
            step_hidden, hidden, cell = self._step(
                displacements=decoder_input,
                positions=current_positions,
                agent_mask=agent_mask,
                hidden=hidden,
                cell=cell,
            )
            pred_step = self.output_head(step_hidden)
            pred_step = pred_step * agent_mask[:, :, None].to(dtype=pred_step.dtype)
            predictions.append(pred_step)

            decoder_input = pred_step[..., : self.input_dim]
            current_positions = current_positions + decoder_input

        return torch.stack(predictions, dim=2)

    def forward(self, inputs):
        obs_traj, obs_disp, agent_mask, pred_len = self.prepare_inputs(inputs)

        hidden, cell = self.encode(obs_traj, obs_disp, agent_mask)
        pred = self.decode(
            obs_traj=obs_traj,
            obs_disp=obs_disp,
            agent_mask=agent_mask,
            hidden=hidden,
            cell=cell,
            pred_len=pred_len,
        )
        return pred * agent_mask[:, :, None, None].to(dtype=pred.dtype)
