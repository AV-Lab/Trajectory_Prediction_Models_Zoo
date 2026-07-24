#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import abstractmethod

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


class _BaseContextLSTM(BaseModel):
    """
    Shared scene-level LSTM-with-map base for the context LSTM family.

    This family-internal base owns everything the autoregressive and direct
    context models share: scene-layout preprocessing (including simple-route map
    features), the motion encoder, the end map fusion, postprocessing, and
    inference. Only the decoder differs between subclasses, and (by design) the
    decoder belongs to the model, so each subclass implements its own `forward`.

    The map is a STATIC per-agent context: it is encoded once and fused into the
    final motion state (end fusion), never broadcast across observed timesteps.

    Scene layout: batch["objects"] is a list of scenes, each a list of raw object
    dicts. Objects with ``use_as_past=False`` are excluded before trajectory and
    map preprocessing; the remaining agents are padded to the batch maximum.
    """

    def __init__(
        self,
        prediction_head,
        map_encoder,
        obs_len,
        pred_len,
        input_dim=2,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.0,
        preprocessor=None,
        map_preprocessor=None,
        postprocessor=None,
    ):
        """Initialize the shared context-LSTM base. See class docstring."""
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        if prediction_head is None:
            raise ValueError(f"{type(self).__name__} requires a prediction_head.")
        if map_encoder is None:
            raise ValueError(f"{type(self).__name__} requires a map_encoder.")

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

        map_dim = int(getattr(map_encoder, "embedding_dim", self.hidden_dim))
        self.map_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim + map_dim, self.hidden_dim),
            nn.ReLU(),
        )

    # ------------------------------------------------------------------ #
    # Preprocess (scene layout + map features)
    # ------------------------------------------------------------------ #
    def preprocess(self, batch):
        """
        Arrange past-supervised objects from a scene-layout batch into padded
        per-agent tensors plus map features.

        Args:
            batch (dict): Scene-layout loader batch; batch["objects"] is a list of
                scenes (each a list of raw object dicts). Raw per-scene samples,
                if present under batch["samples"], provide map_data.

        Returns:
            dict: Model batch with "input", "output", and "metadata".

        Raises:
            TypeError: If batch is not a dict.
            ValueError: If the batch is not scene layout or no preprocessor is set.
        """
        if not isinstance(batch, dict):
            raise TypeError(f"{type(self).__name__}.preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError(f"{type(self).__name__} expects the scene dataloader layout.")
        if self.preprocessor is None:
            raise ValueError(f"{type(self).__name__} requires a trajectory preprocessor.")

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
        num_points = int(getattr(self.map_preprocessor, "num_points", 20))
        num_routes = int(getattr(self.map_preprocessor, "num_routes", 1))

        obs_traj = torch.zeros(batch_size, max_agents, self.obs_len, self.input_dim)
        obs_disp = torch.zeros(batch_size, max_agents, self.obs_len - 1, self.input_dim)
        obs_mask = torch.zeros(batch_size, max_agents, self.obs_len, dtype=torch.bool)
        last_position = torch.zeros(batch_size, max_agents, self.input_dim)
        future_disp = torch.zeros(batch_size, max_agents, self.pred_len, self.input_dim)
        future_traj = torch.zeros(batch_size, max_agents, self.pred_len, self.input_dim)
        future_mask = torch.zeros(batch_size, max_agents, self.pred_len, dtype=torch.bool)
        agent_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        target_agent = torch.zeros(batch_size, max_agents, dtype=torch.bool)

        routes = torch.zeros(
            batch_size, max_agents, num_routes, num_points, 4
        )
        route_mask = torch.zeros(
            batch_size, max_agents, num_routes, dtype=torch.bool
        )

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

            self._fill_scene_map(
                scene_index, objects, samples, routes, route_mask
            )

        model_input = {
            "obs_traj": obs_traj,
            "obs_disp": obs_disp,
            "obs_mask": obs_mask,
            "agent_mask": agent_mask,
            "last_position": last_position,
            "target_agent": target_agent,
            "routes": routes,
            "route_mask": route_mask,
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

    def _fill_scene_map(self, scene_index, objects, samples, routes, route_mask):
        """
        Compute and place simple-route map features for one scene, if available.

        Args:
            scene_index (int): Scene index within the batch.
            objects (list): Raw objects of the scene (order preserved).
            samples (list): Optional raw samples providing map_data.
            routes, route_mask (torch.Tensor): Padded map tensors to fill in place.
        """
        if self.map_preprocessor is None:
            return

        sample = samples[scene_index] if scene_index < len(samples) else {}
        if not isinstance(sample, dict) or sample.get("map_data") is None:
            return

        features = self.map_preprocessor.process_sample(sample, objects=objects)
        num_agents = min(len(objects), int(features["routes"].shape[0]))
        routes[scene_index, :num_agents] = features["routes"][:num_agents]
        route_mask[scene_index, :num_agents] = features["route_mask"][:num_agents]

    # ------------------------------------------------------------------ #
    # Shared encode + map fusion
    # ------------------------------------------------------------------ #
    def _encode_and_fuse(self, inputs):
        """
        Encode per-agent motion with the LSTM and fuse the static map embedding
        into the final hidden state (end fusion).

        Args:
            inputs (dict): Model input with obs_disp/obs_traj, routes and
                route_mask.

        Returns:
            tuple: (fused_hidden, cell, batch_size, num_agents), where
                fused_hidden is [num_layers, B*N, H] with the top layer fused with
                the map embedding, and cell is the encoder cell state.
        """
        obs_input = inputs.get("obs_disp")
        if obs_input is None:
            obs_input = inputs["obs_traj"]

        batch_size, num_agents = obs_input.shape[0], obs_input.shape[1]
        flat = obs_input.reshape(batch_size * num_agents, obs_input.shape[2], self.input_dim)

        embedded = self.input_embedding(flat)
        _, (hidden, cell) = self.encoder(embedded)

        # Map embedding once, per agent.
        map_embedding = self.map_encoder(
            inputs["routes"],
            route_mask=inputs.get("route_mask"),
        )
        map_flat = map_embedding.reshape(batch_size * num_agents, -1)

        # Fuse into the top-layer hidden state; keep lower layers unchanged.
        top = hidden[-1]
        fused_top = self.map_fusion(torch.cat([top, map_flat], dim=-1))
        fused_hidden = hidden.clone()
        fused_hidden[-1] = fused_top

        return fused_hidden, cell, batch_size, num_agents

    @staticmethod
    def _flatten_obs(inputs):
        """Return the observed input tensor (prefers displacements)."""
        obs_input = inputs.get("obs_disp")
        if obs_input is None:
            obs_input = inputs["obs_traj"]
        return obs_input

    # ------------------------------------------------------------------ #
    # Postprocess + predict (shared)
    # ------------------------------------------------------------------ #
    def postprocess(self, raw_output, model_input):
        """Convert raw output to absolute trajectories via the postprocessor."""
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
        model_input = {
            key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in model_batch["input"].items()
        }
        raw_output = self.forward(model_input)
        output = self.postprocess(raw_output, model_input)
        if isinstance(output, dict):
            return {
                "trajectories": output["pred_trajs"],
                "probabilities": output["confidences"],
                "covariances": None,
            }
        return self._format_single_mode_prediction(output)

    @staticmethod
    def _format_single_mode_prediction(output):
        """Interpret this model family's point or Gaussian head channels."""
        if output.size(-1) not in {2, 4, 5}:
            raise ValueError(
                "Context LSTM prediction output must end in 2, 4, or 5 channels."
            )

        trajectories = output[..., :2].unsqueeze(-3)
        covariances = None
        if output.size(-1) == 4:
            variance = torch.exp(output[..., 2:4].clamp(min=-20.0, max=20.0))
            covariances = torch.cumsum(
                torch.diag_embed(variance), dim=-3
            ).unsqueeze(-4)
        elif output.size(-1) == 5:
            scale_x = torch.exp(output[..., 2].clamp(min=-20.0, max=20.0))
            scale_y = torch.exp(output[..., 3].clamp(min=-20.0, max=20.0))
            correlation = torch.tanh(output[..., 4])
            step_covariance = torch.stack([
                scale_x.square(),
                correlation * scale_x * scale_y,
                correlation * scale_x * scale_y,
                scale_y.square(),
            ], dim=-1).reshape(*output.shape[:-1], 2, 2)
            covariances = torch.cumsum(step_covariance, dim=-3).unsqueeze(-4)

        return {
            "trajectories": trajectories,
            "probabilities": torch.ones(
                trajectories.shape[:-2],
                device=trajectories.device,
                dtype=trajectories.dtype,
            ),
            "covariances": covariances,
        }

    @abstractmethod
    def forward(self, inputs):
        """Decode a future trajectory. Implemented by each decoder subclass."""
        raise NotImplementedError


class AutoregressiveContextLSTM(_BaseContextLSTM):
    """Scene LSTM with map context and a recurrent, step-by-step decoder."""

    def __init__(self, *args, **kwargs):
        """Initialize the autoregressive context model and its decoder LSTM."""
        super().__init__(*args, **kwargs)
        self.decoder_input_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.decoder = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )

    def forward(self, inputs):
        """
        Decode step by step from the map-fused state.

        Args:
            inputs (dict): Model input (obs, map features, pred_len).

        Returns:
            torch.Tensor: Raw output [B, N, pred_len, output_dim].
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        hidden, cell, batch_size, num_agents = self._encode_and_fuse(inputs)

        obs_input = self._flatten_obs(inputs)
        decoder_input = obs_input[..., -1, :].reshape(batch_size * num_agents, self.input_dim)

        predictions = []
        for _ in range(pred_len):
            embedded = self.decoder_input_embedding(decoder_input).unsqueeze(1)
            decoder_features, (hidden, cell) = self.decoder(embedded, (hidden, cell))
            raw_step = self.prediction_head(decoder_features.squeeze(1))
            predictions.append(raw_step)
            decoder_input = self.prediction_head.position(raw_step)

        raw = torch.stack(predictions, dim=-2)
        return raw.reshape(batch_size, num_agents, *raw.shape[1:])


class DirectContextLSTM(_BaseContextLSTM):
    """Scene LSTM with map context and a direct MLP decoder producing K modes."""

    def __init__(
        self,
        *args,
        num_modes=6,
        decoder_hidden_dim=None,
        decoder_num_layers=2,
        **kwargs,
    ):
        """Initialize the direct context model and its MLP decoder."""
        super().__init__(*args, **kwargs)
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

    def forward(self, inputs):
        """
        Decode K future hypotheses directly from the map-fused latent.

        Args:
            inputs (dict): Model input (obs, map features, pred_len).

        Returns:
            dict: {"pred_trajs" [B, N, K, pred_len, 2], "conf_logits" [B, N, K],
                "confidences" [B, N, K]}.
        """
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len != self.pred_len:
            raise ValueError("DirectContextLSTM pred_len must match its configured horizon.")

        hidden, _, batch_size, num_agents = self._encode_and_fuse(inputs)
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
        }
