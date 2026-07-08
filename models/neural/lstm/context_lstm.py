#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn

from training.registry import build_component, fetch_component

DIRECT_TRAJECTORY_HEADS = {"multimodal_mlp"}


class ContextLSTM(nn.Module):
    """
    Scene-level LSTM with optional interaction context.

    Expected input dict:
        obs_traj: [B, N, obs_len, 2]
        obs_disp: [B, N, obs_len - 1, 2]
        agent_mask: [B, N]
        pred_len: int

    The interaction embedding is computed at positions obs_traj[:, :, 1:]
    so it lines up with the observed displacement sequence.
    """

    def __init__(
        self,
        input_dim=2,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=2,
        dropout=0.0,
        head_type="point",
        output_type="point",
        output_dim=None,
        pred_len=None,
        num_modes=1,
        head_hidden_dim=None,
        head_num_layers=2,
        interaction_preprocessor="occupancy_grid",
        interaction_encoder="occupancy_grid",
        interaction_embedding_dim=32,
        interaction_hidden_dim=None,
        grid_size=4,
        cell_size=2.0,
        fusion_dim=None,
        directional_value_mode="relative",
        directional_normalize=False,
        num_neighbors=4,
        pairwise_include_displacements=True,
        pairwise_displacement_mode="relative",
        pairwise_normalize_displacements=False,
        map_encoder_type="none",
        map_embedding_dim=32,
        map_hidden_dim=None,
        map_num_layers=2,
    ):
        super().__init__()

        if output_type is not None and head_type == "point":
            head_type = output_type
        head_type = self._normalize_head_type(head_type)

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.head_type = head_type
        self.output_type = head_type
        self.pred_len = pred_len
        self.num_modes = int(num_modes)
        self.is_direct_head = head_type in DIRECT_TRAJECTORY_HEADS
        self.interaction_preprocessor_name = self._normalize_interaction_preprocessor(interaction_preprocessor)
        self.interaction_encoder_name = self._normalize_interaction_encoder(interaction_encoder)
        self._validate_interaction_pair(
            self.interaction_preprocessor_name,
            self.interaction_encoder_name,
        )
        self.interaction_embedding_dim = int(interaction_embedding_dim)
        self.map_encoder_type = self._normalize_map_encoder_type(map_encoder_type)
        self.map_embedding_dim = int(map_embedding_dim)

        self.motion_embedding = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.ReLU(),
        )
        self.interaction_preprocessor = self._build_interaction_preprocessor(
            interaction_preprocessor=self.interaction_preprocessor_name,
            grid_size=grid_size,
            cell_size=cell_size,
            directional_value_mode=directional_value_mode,
            directional_normalize=directional_normalize,
            num_neighbors=num_neighbors,
            pairwise_include_displacements=pairwise_include_displacements,
            pairwise_displacement_mode=pairwise_displacement_mode,
            pairwise_normalize_displacements=pairwise_normalize_displacements,
        )
        self.interaction_encoder = self._build_interaction_encoder(
            interaction_encoder=self.interaction_encoder_name,
            embedding_dim=self.interaction_embedding_dim,
            hidden_dim=interaction_hidden_dim,
            grid_size=grid_size,
            dropout=dropout,
            num_neighbors=num_neighbors,
            pairwise_include_displacements=pairwise_include_displacements,
        )
        self.map_encoder = self._build_map_encoder(
            map_encoder_type=self.map_encoder_type,
            embedding_dim=self.map_embedding_dim,
            hidden_dim=map_hidden_dim,
            num_layers=map_num_layers,
            dropout=dropout,
        )

        actual_interaction_dim = (
            self.interaction_embedding_dim
            if self.interaction_encoder is not None
            else 0
        )
        actual_map_dim = self.map_embedding_dim if self.map_encoder is not None else 0
        fusion_input_dim = embedding_dim + actual_interaction_dim + actual_map_dim
        if fusion_dim is None:
            fusion_dim = embedding_dim
        self.fusion_dim = int(fusion_dim)

        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, self.fusion_dim),
            nn.ReLU(),
        )

        self.encoder = nn.LSTM(
            input_size=self.fusion_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.prediction_head = self._create_prediction_head(
            head_type=head_type,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            decoder_input_dim=self.fusion_dim,
            output_dim=output_dim,
            pred_len=pred_len,
            num_modes=num_modes,
            head_hidden_dim=head_hidden_dim,
            head_num_layers=head_num_layers,
        )
        self.output_dim = getattr(self.prediction_head, "output_dim", output_dim)

    def _normalize_output_type(self, output_type):
        return self._normalize_head_type(output_type)

    def _normalize_head_type(self, head_type):
        return fetch_component("head", head_type).name

    def _create_prediction_head(
        self,
        head_type,
        input_dim,
        hidden_dim,
        num_layers,
        dropout,
        decoder_input_dim,
        output_dim,
        pred_len,
        num_modes,
        head_hidden_dim,
        head_num_layers,
    ):
        if head_type == "multimodal_mlp":
            if pred_len is None:
                raise ValueError("pred_len must be provided for head_type='multimodal_mlp'.")

            return build_component(
                "head",
                {
                    "name": head_type,
                    "params": {
                        "num_modes": num_modes,
                        "hidden_dim": head_hidden_dim,
                        "num_layers": head_num_layers,
                        **({"output_dim": output_dim} if output_dim is not None else {}),
                    },
                },
                input_dim=hidden_dim,
                pred_len=pred_len,
                dropout=dropout,
            )

        return build_component(
            "head",
            {
                "name": head_type,
                "params": {
                    **({"output_dim": output_dim} if output_dim is not None else {}),
                },
            },
            input_dim=input_dim,
            decoder_input_dim=decoder_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def _normalize_interaction_preprocessor(self, interaction_preprocessor):
        if interaction_preprocessor is None:
            return "none"

        key = str(interaction_preprocessor).lower()
        aliases = {
            "none": "none",
            "null": "none",
            "": "none",
            "occupancy": "occupancy_grid",
            "occupancy_grid": "occupancy_grid",
            "directional": "directional_grid",
            "directional_grid": "directional_grid",
            "pairwise": "pairwise_neighbors",
            "pairwise_neighbors": "pairwise_neighbors",
            "nearest": "pairwise_neighbors",
            "nearest_neighbor": "pairwise_neighbors",
            "nearest_neighbor_mlp": "pairwise_neighbors",
            "nn": "pairwise_neighbors",
        }

        if key not in aliases:
            valid = ", ".join(sorted(set(aliases.values())))
            raise ValueError(f"Unknown interaction_preprocessor: {interaction_preprocessor}. Expected one of: {valid}.")

        return aliases[key]

    def _normalize_interaction_encoder(self, interaction_encoder):
        if interaction_encoder is None:
            return "none"

        key = str(interaction_encoder).lower()
        aliases = {
            "none": "none",
            "null": "none",
            "": "none",
            "occupancy": "occupancy_grid",
            "occupancy_grid": "occupancy_grid",
            "directional": "directional_grid",
            "directional_grid": "directional_grid",
            "nearest": "nearest_neighbor",
            "nearest_neighbor": "nearest_neighbor",
            "nearest_neighbor_mlp": "nearest_neighbor",
            "nn": "nearest_neighbor",
        }

        if key not in aliases:
            valid = ", ".join(sorted(set(aliases.values())))
            raise ValueError(f"Unknown interaction_encoder: {interaction_encoder}. Expected one of: {valid}.")

        return aliases[key]

    def _validate_interaction_pair(self, interaction_preprocessor, interaction_encoder):
        expected_encoder = {
            "none": "none",
            "occupancy_grid": "occupancy_grid",
            "directional_grid": "directional_grid",
            "pairwise_neighbors": "nearest_neighbor",
        }[interaction_preprocessor]

        if interaction_encoder != expected_encoder:
            raise ValueError(
                "interaction_preprocessor must match interaction_encoder "
                f"(got preprocessor={interaction_preprocessor}, encoder={interaction_encoder}; "
                f"expected encoder={expected_encoder})."
            )

    def _normalize_map_encoder_type(self, map_encoder_type):
        if map_encoder_type is None:
            return "none"

        key = str(map_encoder_type).lower()
        aliases = {
            "none": "none",
            "null": "none",
            "": "none",
            "simple": "simple_lane",
            "single_lane": "simple_lane",
            "simple_lane": "simple_lane",
            "multi": "multi_lane",
            "multi_lane": "multi_lane",
            "vectornet": "vectornet_style",
            "vectornet_style": "vectornet_style",
        }

        if key not in aliases:
            valid = ", ".join(sorted(set(aliases.values())))
            raise ValueError(f"Unknown map_encoder_type: {map_encoder_type}. Expected one of: {valid}.")

        return aliases[key]

    def _build_interaction_preprocessor(
        self,
        interaction_preprocessor,
        grid_size,
        cell_size,
        directional_value_mode,
        directional_normalize,
        num_neighbors,
        pairwise_include_displacements,
        pairwise_displacement_mode,
        pairwise_normalize_displacements,
    ):
        if interaction_preprocessor == "none":
            return None

        if interaction_preprocessor == "occupancy_grid":
            return build_component("interaction_preprocessor", {
                "name": "occupancy_grid",
                "params": {
                    "grid_size": grid_size,
                    "cell_size": cell_size,
                },
            })

        if interaction_preprocessor == "directional_grid":
            return build_component("interaction_preprocessor", {
                "name": "directional_grid",
                "params": {
                    "grid_size": grid_size,
                    "cell_size": cell_size,
                    "value_mode": directional_value_mode,
                    "normalize": directional_normalize,
                },
            })

        if interaction_preprocessor == "pairwise_neighbors":
            return build_component("interaction_preprocessor", {
                "name": "pairwise_neighbors",
                "params": {
                    "max_neighbors": num_neighbors,
                    "include_displacements": pairwise_include_displacements,
                    "displacement_mode": pairwise_displacement_mode,
                    "normalize_displacements": pairwise_normalize_displacements,
                },
            })

        raise ValueError(f"Unsupported interaction_preprocessor: {interaction_preprocessor}")

    def _build_interaction_encoder(
        self,
        interaction_encoder,
        embedding_dim,
        hidden_dim,
        grid_size,
        dropout,
        num_neighbors,
        pairwise_include_displacements,
    ):
        if interaction_encoder == "none":
            return None

        if interaction_encoder == "occupancy_grid":
            return build_component("interaction_encoder", {
                "name": "occupancy_grid",
                "params": {
                    "grid_size": grid_size,
                    "embedding_dim": embedding_dim,
                    "hidden_dim": hidden_dim,
                    "dropout": dropout,
                },
            })

        if interaction_encoder == "directional_grid":
            return build_component("interaction_encoder", {
                "name": "directional_grid",
                "params": {
                    "grid_size": grid_size,
                    "embedding_dim": embedding_dim,
                    "hidden_dim": hidden_dim,
                    "dropout": dropout,
                },
            })

        if interaction_encoder == "nearest_neighbor":
            return build_component("interaction_encoder", {
                "name": "nearest_neighbor",
                "params": {
                    "max_neighbors": num_neighbors,
                    "embedding_dim": embedding_dim,
                    "hidden_dim": hidden_dim,
                    "dropout": dropout,
                    "include_displacements": pairwise_include_displacements,
                },
            })

        raise ValueError(f"Unsupported interaction_encoder: {interaction_encoder}")

    def _build_map_encoder(
        self,
        map_encoder_type,
        embedding_dim,
        hidden_dim,
        num_layers,
        dropout,
    ):
        if map_encoder_type == "none":
            return None

        return build_component("map_encoder", {
            "name": map_encoder_type,
            "params": {
                "input_dim": self.input_dim,
                "embedding_dim": embedding_dim,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
            },
        })

    def prepare_inputs(self, inputs):
        if not isinstance(inputs, dict):
            raise ValueError("ContextLSTM expects an input dict from SceneLoader.")

        if "obs_traj" not in inputs:
            raise ValueError("ContextLSTM input is missing obs_traj.")
        if "obs_disp" not in inputs:
            raise ValueError("ContextLSTM input is missing obs_disp.")
        if "agent_mask" not in inputs:
            raise ValueError("ContextLSTM input is missing agent_mask. Use SceneLoader.")

        obs_traj = inputs["obs_traj"]
        obs_disp = inputs["obs_disp"]
        agent_mask = inputs["agent_mask"]
        pred_len = inputs.get("pred_len")
        map_features = None
        if self.map_encoder is not None:
            map_data = inputs.get("map")
            if not isinstance(map_data, dict):
                raise ValueError("ContextLSTM map encoder is enabled, but input['map'] is missing.")
            map_features = map_data.get("features")
            if not isinstance(map_features, dict):
                raise ValueError("ContextLSTM map encoder is enabled, but input['map']['features'] is missing.")

        if pred_len is None:
            raise ValueError("ContextLSTM input is missing pred_len.")

        self._validate_shapes(obs_traj, obs_disp, agent_mask)
        return obs_traj, obs_disp, agent_mask, int(pred_len), map_features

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

    def _interaction_sequence(self, obs_traj, obs_disp, agent_mask):
        if self.interaction_encoder is None:
            return None

        positions = obs_traj[:, :, 1:, :]
        embeddings = []
        for step_idx in range(obs_disp.size(2)):
            interaction_features = self.interaction_preprocessor(
                positions=positions[:, :, step_idx, :],
                agent_mask=agent_mask,
                displacements=obs_disp[:, :, step_idx, :],
            )
            embeddings.append(
                self.interaction_encoder(interaction_features)
            )

        return torch.stack(embeddings, dim=2)

    def _map_embedding(self, map_features, agent_mask):
        if self.map_encoder is None:
            return None

        if self.map_encoder_type == "simple_lane":
            required = "lane_points"
            if required not in map_features:
                raise ValueError("SimpleLaneEncoder requires map features['lane_points'].")
            map_embedding = self.map_encoder(
                lane_points=map_features["lane_points"],
                lane_mask=map_features.get("lane_mask"),
                point_mask=map_features.get("point_mask"),
            )
        elif self.map_encoder_type == "multi_lane":
            required = ("lane_polylines", "lane_mask")
            missing = [key for key in required if key not in map_features]
            if missing:
                raise ValueError(f"MultiLaneEncoder is missing map feature keys: {missing}.")
            map_embedding = self.map_encoder(
                lane_polylines=map_features["lane_polylines"],
                lane_mask=map_features["lane_mask"],
                point_mask=map_features.get("point_mask"),
            )
        elif self.map_encoder_type == "vectornet_style":
            required = ("map_polylines", "polyline_mask")
            missing = [key for key in required if key not in map_features]
            if missing:
                raise ValueError(f"VectorNetStyleEncoder is missing map feature keys: {missing}.")
            map_embedding = self.map_encoder(
                map_polylines=map_features["map_polylines"],
                polyline_mask=map_features["polyline_mask"],
                point_mask=map_features.get("point_mask"),
            )
        else:
            raise ValueError(f"Unsupported map_encoder_type: {self.map_encoder_type}")

        if map_embedding.shape[:2] != agent_mask.shape:
            raise ValueError("Map embedding must have shape [B, N, D] matching agent_mask.")

        return map_embedding * agent_mask.unsqueeze(-1).to(dtype=map_embedding.dtype)

    def encode(self, obs_traj, obs_disp, agent_mask, map_features=None):
        batch_size, num_agents, obs_steps, _ = obs_disp.shape

        motion_embedding = self.motion_embedding(obs_disp)
        interaction_embedding = self._interaction_sequence(obs_traj, obs_disp, agent_mask)
        map_embedding = self._map_embedding(map_features, agent_mask)

        fused_parts = [motion_embedding]
        if interaction_embedding is not None:
            fused_parts.append(interaction_embedding)
        if map_embedding is not None:
            fused_parts.append(map_embedding.unsqueeze(2).expand(-1, -1, obs_steps, -1))

        fused_input = torch.cat(fused_parts, dim=-1)

        fused = self.fusion(fused_input)
        fused = fused * agent_mask[:, :, None, None].to(dtype=fused.dtype)
        encoder_input = fused.reshape(batch_size * num_agents, obs_steps, self.fusion_dim)

        _, (hidden, cell) = self.encoder(encoder_input)

        flat_agent_mask = agent_mask.reshape(batch_size * num_agents).to(dtype=hidden.dtype)
        flat_agent_mask = flat_agent_mask.view(1, batch_size * num_agents, 1)
        hidden = hidden * flat_agent_mask
        cell = cell * flat_agent_mask
        return hidden, cell

    def decode(self, decoder_input, hidden, cell, pred_len):
        if self.is_direct_head:
            return self.prediction_head(hidden[-1])
        return self.prediction_head(decoder_input, hidden, cell, pred_len)

    def _reshape_and_mask_output(self, output, batch_size, num_agents, pred_len, agent_mask):
        if isinstance(output, dict):
            pred_trajs = output["pred_trajs"].view(
                batch_size,
                num_agents,
                self.num_modes,
                pred_len,
                self.input_dim,
            )
            agent_mask_float = agent_mask[:, :, None, None, None].to(dtype=pred_trajs.dtype)
            pred_trajs = pred_trajs * agent_mask_float

            conf_logits = output["conf_logits"].view(batch_size, num_agents, self.num_modes)
            conf_logits = conf_logits * agent_mask[:, :, None].to(dtype=conf_logits.dtype)

            return {
                "pred_trajs": pred_trajs,
                "conf_logits": conf_logits,
                "confidences": torch.softmax(conf_logits, dim=-1),
            }

        pred = output.view(batch_size, num_agents, pred_len, self.output_dim)
        return pred * agent_mask[:, :, None, None].to(dtype=pred.dtype)

    def forward(self, inputs):
        obs_traj, obs_disp, agent_mask, pred_len, map_features = self.prepare_inputs(inputs)
        batch_size, num_agents = obs_disp.shape[:2]

        hidden, cell = self.encode(obs_traj, obs_disp, agent_mask, map_features=map_features)
        decoder_input = obs_disp[:, :, -1, :].reshape(batch_size * num_agents, self.input_dim)

        output = self.decode(decoder_input, hidden, cell, pred_len)
        return self._reshape_and_mask_output(output, batch_size, num_agents, pred_len, agent_mask)
