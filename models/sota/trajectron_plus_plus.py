#!/usr/bin/env python3
"""Trajectron++ with typed interactions and optional raster-map context."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from models.base_model import BaseModel
from utils.dynamics import (
    single_integrator_step,
    unicycle_control_jacobian,
    unicycle_state_jacobian,
    unicycle_step,
)


class TrajectronPlusPlus(BaseModel):
    """Scene-level discrete CVAE with dynamics-aware probabilistic decoding.

    The implementation follows the official ECCV 2020 architecture while
    adapting data movement to TrajZoo's ``preprocess → forward → postprocess →
    predict`` contract. It encodes agent histories, directed typed interaction
    edges, and an independently optional target-centred semantic raster. A
    categorical conditional latent variable represents high-level behavior.
    Its autoregressive GRU predicts bivariate Gaussian controls, which are
    integrated through single-integrator pedestrian dynamics or dynamically
    extended unicycle vehicle dynamics.

    Training enumerates every categorical latent state. Inference ranks the
    prior categories and returns the top ``num_modes`` trajectory distributions.
    Ego-future conditioning is intentionally not part of this implementation.
    """

    def __init__(
        self,
        prediction_head,
        interaction_preprocessor,
        interaction_encoder,
        map_preprocessor,
        map_encoder,
        preprocessor,
        postprocessor,
        obs_len,
        pred_len,
        state_dim,
        history_hidden_dim,
        future_hidden_dim,
        decoder_hidden_dim,
        prior_hidden_dim,
        num_latent_categories,
        num_modes,
        dt,
        pedestrian_labels,
        pedestrian_state_std,
        vehicle_state_std,
        angular_epsilon,
        min_log_std,
        max_log_std,
        covariance_epsilon,
        recurrent_dropout,
        prior_dropout,
        map_learning_rate,
        gradient_clip_value,
        mixture_mode_resolution,
        mixture_mode_chunk_size,
    ):
        """Initialize Trajectron++ modules.

        Args:
            prediction_head: Bivariate Gaussian projection for control values.
            interaction_preprocessor: Directed typed graph builder.
            interaction_encoder: Typed recurrent edge encoder with attention.
            map_preprocessor: Optional semantic raster builder.
            map_encoder: Optional raster CNN encoder.
            preprocessor: Per-agent displacement preprocessor.
            postprocessor: Translation back to absolute world coordinates.
            obs_len: Number of observed positions.
            pred_len: Number of predicted positions.
            state_dim: Per-step node and edge state dimension.
            history_hidden_dim: Node-history LSTM hidden dimension.
            future_hidden_dim: Bidirectional future-encoder output per direction.
            decoder_hidden_dim: Autoregressive GRU hidden dimension.
            prior_hidden_dim: Hidden dimension before categorical prior logits.
            num_latent_categories: Number of categorical behavior states.
            num_modes: Number of highest-probability modes returned.
            dt: Dataset timestep in seconds.
            pedestrian_labels: Class labels mapped to single-integrator agents.
            pedestrian_state_std: Published pedestrian state scales.
            vehicle_state_std: Published vehicle state scales.
            angular_epsilon: Near-zero heading-rate threshold.
            min_log_std: Minimum decoder control log standard deviation.
            max_log_std: Maximum decoder control log standard deviation.
            covariance_epsilon: Diagonal covariance regularizer.
            recurrent_dropout: Dropout probability for history and future
                recurrent representations.
            prior_dropout: Dropout probability after the prior MLP.
            map_learning_rate: Dedicated optional map-CNN learning rate.
            gradient_clip_value: Absolute elementwise gradient clipping limit.
            mixture_mode_resolution: Control-space grid resolution used by
                the official full-mixture mode calculation.
            mixture_mode_chunk_size: Maximum grid points evaluated together.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.prediction_head = prediction_head
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.map_preprocessor = map_preprocessor
        self.map_encoder = map_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.state_dim = int(state_dim)
        self.history_hidden_dim = int(history_hidden_dim)
        self.future_hidden_dim = int(future_hidden_dim)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.prior_hidden_dim = int(prior_hidden_dim)
        self.num_latent_categories = int(num_latent_categories)
        self.num_modes = int(num_modes)
        self.dt = float(dt)
        self.pedestrian_labels = {
            str(label).strip().lower() for label in pedestrian_labels
        }
        self.register_buffer(
            "state_standard_deviations",
            torch.as_tensor(
                [pedestrian_state_std, vehicle_state_std],
                dtype=torch.float32,
            ),
        )
        self.angular_epsilon = float(angular_epsilon)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.covariance_epsilon = float(covariance_epsilon)
        self.recurrent_dropout = float(recurrent_dropout)
        self.prior_dropout_probability = float(prior_dropout)
        self.map_learning_rate = float(map_learning_rate)
        self.gradient_clip_value = float(gradient_clip_value)
        self.mixture_mode_resolution = float(mixture_mode_resolution)
        self.mixture_mode_chunk_size = int(mixture_mode_chunk_size)
        self._validate_parameters()

        self.history_encoder = nn.LSTM(
            self.state_dim,
            self.history_hidden_dim,
            batch_first=True,
        )
        self.future_encoder = nn.LSTM(
            2,
            self.future_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.future_initial_h = nn.Linear(
            self.state_dim,
            self.future_hidden_dim,
        )
        self.future_initial_c = nn.Linear(
            self.state_dim,
            self.future_hidden_dim,
        )
        interaction_dim = int(self.interaction_encoder.embedding_dim)
        map_dim = (
            0 if self.map_encoder is None else int(self.map_encoder.embedding_dim)
        )
        self.condition_dim = self.history_hidden_dim + interaction_dim + map_dim
        self.history_dropout = nn.Dropout(self.recurrent_dropout)
        self.future_dropout = nn.Dropout(self.recurrent_dropout)
        self.prior_dropout = nn.Dropout(self.prior_dropout_probability)

        self.prior_hidden = nn.Linear(
            self.condition_dim,
            self.prior_hidden_dim,
        )
        self.prior_logits = nn.Linear(
            self.prior_hidden_dim,
            self.num_latent_categories,
        )
        self.posterior_logits = nn.Linear(
            self.condition_dim + 4 * self.future_hidden_dim,
            self.num_latent_categories,
        )
        decoder_condition_dim = (
            self.condition_dim + self.num_latent_categories
        )
        self.decoder_initial = nn.Linear(
            decoder_condition_dim,
            self.decoder_hidden_dim,
        )
        self.initial_control = nn.Linear(self.state_dim, 2)
        self.decoder_cell = nn.GRUCell(
            decoder_condition_dim + 2,
            self.decoder_hidden_dim,
        )
        self.heading_correction = nn.Linear(
            self.condition_dim + 1,
            1,
        )

    def _validate_parameters(self):
        """Validate configured model parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.prediction_head is None or self.prediction_head.output_dim != 5:
            raise ValueError(
                "TrajectronPlusPlus requires a bivariate Gaussian head."
            )
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError(
                "TrajectronPlusPlus requires trajectory pre/postprocessors."
            )
        if self.interaction_preprocessor is None or self.interaction_encoder is None:
            raise ValueError(
                "TrajectronPlusPlus requires typed graph components."
            )
        if (self.map_preprocessor is None) != (self.map_encoder is None):
            raise ValueError(
                "map_preprocessor and map_encoder must be selected together."
            )
        for name in (
            "obs_len",
            "pred_len",
            "state_dim",
            "history_hidden_dim",
            "future_hidden_dim",
            "decoder_hidden_dim",
            "prior_hidden_dim",
            "num_latent_categories",
            "num_modes",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.state_dim != 6:
            raise ValueError(
                "The ECCV 2020 position/velocity/acceleration state has "
                "state_dim=6."
            )
        if tuple(self.state_standard_deviations.shape) != (2, self.state_dim):
            raise ValueError(
                "pedestrian_state_std and vehicle_state_std must each "
                "contain state_dim values."
            )
        if (self.state_standard_deviations <= 0.0).any():
            raise ValueError("state standard deviations must be positive.")
        if self.num_modes > self.num_latent_categories:
            raise ValueError(
                "num_modes cannot exceed num_latent_categories."
            )
        if self.dt <= 0.0 or self.covariance_epsilon <= 0.0:
            raise ValueError("dt and covariance_epsilon must be positive.")
        if self.min_log_std > self.max_log_std:
            raise ValueError("min_log_std must not exceed max_log_std.")
        if not 0.0 <= self.recurrent_dropout < 1.0:
            raise ValueError("recurrent_dropout must be in [0,1).")
        if not 0.0 <= self.prior_dropout_probability < 1.0:
            raise ValueError("prior_dropout must be in [0,1).")
        if self.map_learning_rate <= 0.0:
            raise ValueError("map_learning_rate must be positive.")
        if self.gradient_clip_value <= 0.0:
            raise ValueError("gradient_clip_value must be positive.")
        if self.mixture_mode_resolution <= 0.0:
            raise ValueError("mixture_mode_resolution must be positive.")
        if self.mixture_mode_chunk_size <= 0:
            raise ValueError("mixture_mode_chunk_size must be positive.")

    def optimizer_parameter_groups(self, base_lr):
        """Return optimizer groups with a smaller optional map-CNN rate.

        Args:
            base_lr: Base optimizer learning rate.
        Returns:
            List of optimizer parameter-group dictionaries.
        """
        if self.map_encoder is None:
            return [{"params": self.parameters(), "lr": float(base_lr)}]
        map_ids = {id(parameter) for parameter in self.map_encoder.parameters()}
        main = [
            parameter
            for parameter in self.parameters()
            if id(parameter) not in map_ids
        ]
        return [
            {"params": main, "lr": float(base_lr)},
            {
                "params": self.map_encoder.parameters(),
                "lr": self.map_learning_rate,
            },
        ]

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect selected scene objects and source alignment.

        Args:
            batch: Raw scene-layout loader batch.

        Returns:
            Tuple of raw scenes, selected scenes, and selected source indices.
        """
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        raw_scenes = [
            sample.get("objects", []) if isinstance(sample, dict) else []
            for sample in samples
        ]
        if len(raw_scenes) != len(scenes):
            raw_scenes = scenes
        selected_indices = batch.get("selected_indices")
        if selected_indices is None:
            selected_indices = [
                list(range(len(objects))) for objects in scenes
            ]
        return raw_scenes, scenes, selected_indices

    def _type_id(self, obj):
        """Map a unified object class to pedestrian or vehicle dynamics.

        Args:
            obj: Unified object dictionary.

        Returns:
            Integer zero for configured pedestrian labels, otherwise one.
        """
        label = str(
            obj.get("agent_class", obj.get("class", "unknown"))
        ).strip().lower()
        return 0 if label in self.pedestrian_labels else 1

    def _collect_agent_tensors(self, scenes, batch_size, max_agents):
        """Build padded trajectory, state, mask, and type tensors.

        Args:
            scenes: Selected objects grouped by scene.
            batch_size: Number of scenes.
            max_agents: Shared padded agent count.

        Returns:
            Tuple ``(tensors, agent_mask, target_agent, agent_types)``.
        """
        tensors = {
            "obs_traj": torch.zeros(batch_size, max_agents, self.obs_len, 2),
            "obs_disp": torch.zeros(
                batch_size, max_agents, self.obs_len - 1, 2
            ),
            "obs_mask": torch.zeros(
                batch_size, max_agents, self.obs_len, dtype=torch.bool
            ),
            "last_position": torch.zeros(batch_size, max_agents, 2),
            "future_traj": torch.zeros(
                batch_size, max_agents, self.pred_len, 2
            ),
            "future_mask": torch.zeros(
                batch_size, max_agents, self.pred_len, dtype=torch.bool
            ),
        }
        agent_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        target_agent = torch.zeros_like(agent_mask)
        agent_types = torch.zeros(
            batch_size,
            max_agents,
            dtype=torch.long,
        )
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
                for key in (
                    "obs_traj",
                    "obs_disp",
                    "obs_mask",
                    "last_position",
                ):
                    tensors[key][scene_index, agent_index] = processed[key]
                if "future_traj" in processed:
                    tensors["future_traj"][scene_index, agent_index] = (
                        processed["future_traj"]
                    )
                    tensors["future_mask"][scene_index, agent_index] = (
                        processed["future_mask"]
                    )
                agent_mask[scene_index, agent_index] = True
                target_agent[scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
                agent_types[scene_index, agent_index] = self._type_id(obj)
        return tensors, agent_mask, target_agent, agent_types

    def _build_states(self, obs_traj, obs_mask, last_position):
        """Construct relative position, velocity, and acceleration histories.

        Args:
            obs_traj: Observed absolute positions ``[B,N,T,2]``.
            obs_mask: Valid observation mask ``[B,N,T]``.
            last_position: Current positions ``[B,N,2]``.

        Returns:
            State histories ``[B,N,T,6]``.
        """
        relative = obs_traj - last_position.unsqueeze(-2)
        velocity = torch.zeros_like(relative)
        acceleration = torch.zeros_like(relative)
        for batch_index in range(obs_traj.size(0)):
            for agent_index in range(obs_traj.size(1)):
                valid = obs_mask[batch_index, agent_index]
                positions = obs_traj[batch_index, agent_index, valid]
                if positions.size(0) < 2:
                    continue
                valid_velocity = self._finite_difference(positions)
                valid_acceleration = self._finite_difference(valid_velocity)
                velocity[batch_index, agent_index, valid] = valid_velocity
                acceleration[
                    batch_index,
                    agent_index,
                    valid,
                ] = valid_acceleration
        states = torch.cat([relative, velocity, acceleration], dim=-1)
        return states * obs_mask.to(dtype=states.dtype).unsqueeze(-1)

    def _finite_difference(self, values):
        """Match the official dataset derivative convention.

        Args:
            values: Valid sequence values shaped ``[T,D]``.

        Returns:
            Numerical derivatives shaped ``[T,D]``, using forward/backward
            endpoint differences and centered interior differences.
        """
        derivative = torch.zeros_like(values)
        if values.size(0) < 2:
            return derivative
        derivative[0] = (values[1] - values[0]) / self.dt
        derivative[-1] = (values[-1] - values[-2]) / self.dt
        if values.size(0) > 2:
            derivative[1:-1] = (
                values[2:] - values[:-2]
            ) / (2.0 * self.dt)
        return derivative

    @staticmethod
    def _batch_agent_features(per_scene, max_agents):
        """Pad and stack per-scene agent-leading tensor dictionaries.

        Args:
            per_scene: List of tensor dictionaries.
            max_agents: Shared padded agent count.

        Returns:
            Batched tensor dictionary.
        """
        keys = tuple(sorted(per_scene[0]))
        output = {}
        for key in keys:
            reference = per_scene[0][key]
            pairwise = key in {
                "adjacency",
                "edge_scaling",
                "edge_types",
                "pair_histories",
            }
            shape = (
                (
                    len(per_scene),
                    max_agents,
                    max_agents,
                    *reference.shape[2:],
                )
                if pairwise
                else (
                    len(per_scene),
                    max_agents,
                    *reference.shape[1:],
                )
            )
            fill_value = -1 if key == "edge_types" else 0
            batched = torch.full(
                shape,
                fill_value,
                dtype=reference.dtype,
                device=reference.device,
            )
            for scene_index, features in enumerate(per_scene):
                value = features[key]
                if pairwise:
                    batched[
                        scene_index,
                        : value.size(0),
                        : value.size(1),
                    ] = value
                else:
                    batched[scene_index, : value.size(0)] = value
            output[key] = batched
        return output

    def _prepare_graph_features(
        self,
        raw_states,
        observed_positions,
        observation_mask,
        agent_types,
        agent_mask,
        num_agents,
    ):
        """Build and batch directed typed graph tensors.

        Args:
            raw_states: Unnormalized state histories ``[B,N,T,6]``.
            observed_positions: Absolute histories ``[B,N,T,2]``.
            observation_mask: Valid-history mask ``[B,N,T]``.
            agent_types: Semantic type identifiers ``[B,N]``.
            agent_mask: Valid-agent mask ``[B,N]``.
            num_agents: Unpadded agent counts.

        Returns:
            Batched graph tensors including state histories.
        """
        per_scene = []
        for scene_index, count in enumerate(num_agents):
            graph = self.interaction_preprocessor(
                observed_positions[scene_index, :count],
                observation_mask[scene_index, :count],
                agent_types[scene_index, :count],
                agent_mask[scene_index, :count],
            )
            scene_states = raw_states[scene_index, :count]
            scene_positions = observed_positions[scene_index, :count, -1]
            pair_histories = scene_states.unsqueeze(0).expand(
                count,
                -1,
                -1,
                -1,
            ).clone()
            relative_current = (
                scene_positions.unsqueeze(0)
                - scene_positions.unsqueeze(1)
            )
            pair_histories[..., :2] = (
                pair_histories[..., :2]
                + relative_current.unsqueeze(-2)
            )
            receiver_current = scene_states[:, -1].unsqueeze(1).unsqueeze(2)
            pair_histories = pair_histories - receiver_current
            receiver_types = agent_types[scene_index, :count]
            sender_types = receiver_types
            sender_scale = self.state_standard_deviations.to(
                device=scene_states.device,
                dtype=scene_states.dtype,
            )[sender_types]
            pair_scale = sender_scale.unsqueeze(0).unsqueeze(2).expand(
                count,
                -1,
                1,
                -1,
            ).clone()
            radii = self.interaction_preprocessor.attention_radii.to(
                device=scene_states.device,
                dtype=scene_states.dtype,
            )
            pair_scale[..., :2] = radii[
                receiver_types.unsqueeze(1),
                sender_types.unsqueeze(0),
            ].unsqueeze(-1).unsqueeze(-1)
            pair_histories = pair_histories / pair_scale
            graph["histories"] = self._normalize_node_states(
                scene_states.unsqueeze(0),
                receiver_types.unsqueeze(0),
            ).squeeze(0)
            graph["pair_histories"] = pair_histories
            per_scene.append(graph)
        return self._batch_agent_features(per_scene, raw_states.size(1))

    def _normalize_node_states(self, states, agent_types):
        """Apply official type-specific node-state standardization.

        Args:
            states: Physical state histories shaped ``[B,N,T,6]``.
            agent_types: Integer semantic types shaped ``[B,N]``.

        Returns:
            Standardized state histories matching ``states``.
        """
        types = agent_types.clamp(0, 1)
        scale = self.state_standard_deviations.to(
            device=states.device,
            dtype=states.dtype,
        )[types]
        self_radii = self.interaction_preprocessor.attention_radii.to(
            device=states.device,
            dtype=states.dtype,
        )[types, types]
        scale = scale.clone()
        scale[..., :2] = self_radii.unsqueeze(-1)
        return states / scale.unsqueeze(-2)

    def _prepare_map_features(self, scenes, samples, max_agents):
        """Build optional semantic raster tensors.

        Args:
            scenes: Selected objects grouped by scene.
            samples: Corresponding raw samples.
            max_agents: Shared padded agent count.

        Returns:
            Batched raster features, or ``None`` when maps are disabled.
        """
        if self.map_preprocessor is None:
            return None
        per_scene = []
        for index, objects in enumerate(scenes):
            sample = samples[index] if index < len(samples) else {}
            per_scene.append(
                self.map_preprocessor.process_sample(
                    sample,
                    objects=objects,
                )
            )
        return self._batch_agent_features(per_scene, max_agents)

    def preprocess(self, batch):
        """Convert a raw scene batch into Trajectron++ tensors.

        Args:
            batch: Scene-layout loader batch.

        Returns:
            Batch copy containing model input, loss target, and metadata.
        """
        if not isinstance(batch, dict) or batch.get("layout") != "scene":
            raise ValueError(
                "TrajectronPlusPlus expects a scene-layout batch."
            )
        raw_scenes, scenes, selected_indices = self._collect_scene_objects(batch)
        batch_size = len(scenes)
        max_agents = max(
            max((len(objects) for objects in scenes), default=0),
            1,
        )
        tensors, agent_mask, target_agent, agent_types = (
            self._collect_agent_tensors(scenes, batch_size, max_agents)
        )
        raw_states = self._build_states(
            tensors["obs_traj"],
            tensors["obs_mask"],
            tensors["last_position"],
        )
        states = self._normalize_node_states(raw_states, agent_types)
        num_agents = [len(objects) for objects in scenes]
        graph = self._prepare_graph_features(
            raw_states,
            tensors["obs_traj"],
            tensors["obs_mask"],
            agent_types,
            agent_mask,
            num_agents,
        )
        map_features = self._prepare_map_features(
            scenes,
            batch.get("samples", []),
            max_agents,
        )
        relative_future = (
            tensors["future_traj"] - tensors["last_position"].unsqueeze(-2)
        )
        future_scale = self.state_standard_deviations.to(
            device=relative_future.device,
            dtype=relative_future.dtype,
        )[agent_types.clamp(0, 1), :2]
        standardized_future = relative_future / future_scale.unsqueeze(-2)
        model_input = {
            "states": states,
            "raw_states": raw_states,
            "obs_mask": tensors["obs_mask"],
            "future_positions": relative_future,
            "standardized_future_positions": standardized_future,
            "future_mask": tensors["future_mask"],
            "last_position": tensors["last_position"],
            "agent_mask": agent_mask,
            "target_agent": target_agent,
            "agent_types": agent_types,
            "graph_features": graph,
        }
        if map_features is not None:
            model_input["map_features"] = map_features
        training_mask = (
            tensors["future_mask"]
            & agent_mask.unsqueeze(-1)
            & target_agent.unsqueeze(-1)
        )
        output = dict(batch)
        output["input"] = model_input
        output["output"] = {
            "target": relative_future,
            "mask": training_mask,
            "future_traj": tensors["future_traj"],
            "last_position": tensors["last_position"],
            "target_agent": target_agent,
            "agent_mask": agent_mask,
        }
        output["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [
                [obj.get("track_id") for obj in objects]
                for objects in scenes
            ],
            "selected_indices": selected_indices,
            "num_agents": num_agents,
            "num_objects": [len(objects) for objects in raw_scenes],
        }
        return output

    def _encode_masked_sequence(self, sequence, mask, encoder):
        """Encode compacted valid steps from padded per-agent sequences.

        Args:
            sequence: Values shaped ``[B,N,T,D]``.
            mask: Valid-step mask shaped ``[B,N,T]``.
            encoder: LSTM receiving compacted sequences.

        Returns:
            Final hidden representation ``[B,N,H]``.
        """
        batch_size, num_agents, steps, feature_dim = sequence.shape
        flat_sequence = sequence.reshape(-1, steps, feature_dim)
        flat_mask = mask.reshape(-1, steps).to(dtype=torch.bool)
        lengths = flat_mask.sum(dim=-1)
        valid = lengths > 0
        output_dim = encoder.hidden_size * (2 if encoder.bidirectional else 1)
        output = sequence.new_zeros(batch_size * num_agents, output_dim)
        if not valid.any():
            return output.view(batch_size, num_agents, output_dim)
        indices = valid.nonzero(as_tuple=False).squeeze(-1)
        compact = sequence.new_zeros(indices.numel(), steps, feature_dim)
        for row, source in enumerate(indices):
            values = flat_sequence[source][flat_mask[source]]
            compact[row, : values.size(0)] = values
        packed = pack_padded_sequence(
            compact,
            lengths[indices].cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = encoder(packed)
        if encoder.bidirectional:
            hidden = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        else:
            hidden = hidden[-1]
        output = output.index_copy(0, indices, hidden)
        return output.view(batch_size, num_agents, output_dim)

    def _encode_future(self, inputs):
        """Encode future positions with official current-state initialization.

        Args:
            inputs: Model inputs containing standardized current states,
                relative future positions, and their validity mask.

        Returns:
            Concatenated hidden and cell states from both LSTM directions,
            shaped ``[B,N,4*future_hidden_dim]``.
        """
        future = inputs["standardized_future_positions"]
        mask = inputs["future_mask"].to(dtype=torch.bool)
        batch_size, num_agents, steps, feature_dim = future.shape
        flat_future = future.reshape(-1, steps, feature_dim)
        flat_mask = mask.reshape(-1, steps)
        lengths = flat_mask.sum(dim=-1)
        valid = lengths > 0
        output = future.new_zeros(
            batch_size * num_agents,
            4 * self.future_hidden_dim,
        )
        if not valid.any():
            return output.view(batch_size, num_agents, -1)

        indices = valid.nonzero(as_tuple=False).squeeze(-1)
        compact = future.new_zeros(indices.numel(), steps, feature_dim)
        for row, source in enumerate(indices):
            values = flat_future[source][flat_mask[source]]
            compact[row, : values.size(0)] = values
        packed = pack_padded_sequence(
            compact,
            lengths[indices].cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        present = inputs["states"][..., -1, :].reshape(
            -1,
            self.state_dim,
        )[indices]
        forward_h = self.future_initial_h(present)
        forward_c = self.future_initial_c(present)
        zero_h = torch.zeros_like(forward_h)
        zero_c = torch.zeros_like(forward_c)
        initial_state = (
            torch.stack([forward_h, zero_h], dim=0),
            torch.stack([forward_c, zero_c], dim=0),
        )
        _, (hidden, cell) = self.future_encoder(packed, initial_state)
        encoded = torch.cat(
            [
                hidden.transpose(0, 1).reshape(indices.numel(), -1),
                cell.transpose(0, 1).reshape(indices.numel(), -1),
            ],
            dim=-1,
        )
        encoded = self.future_dropout(encoded)
        output = output.index_copy(0, indices, encoded)
        return output.view(batch_size, num_agents, -1)

    def _encode_condition(self, inputs):
        """Encode node history, typed edges, and optional map context.

        Args:
            inputs: Preprocessed model-input dictionary.

        Returns:
            Conditional representation ``[B,N,condition_dim]``.
        """
        history = self._encode_masked_sequence(
            inputs["states"],
            inputs["obs_mask"],
            self.history_encoder,
        )
        history = self.history_dropout(history)
        interaction = self.interaction_encoder(
            inputs["graph_features"],
            history,
        )
        features = [history, interaction]
        if self.map_encoder is not None:
            map_features = inputs.get("map_features")
            if not isinstance(map_features, dict):
                raise TypeError("map_features must be a dictionary.")
            features.append(self.map_encoder(**map_features))
        condition = torch.cat(features, dim=-1)
        return condition * inputs["agent_mask"].to(
            device=condition.device,
            dtype=condition.dtype,
        ).unsqueeze(-1)

    def _latent_logits(self, condition, inputs):
        """Compute categorical prior and optional future posterior logits.

        Args:
            condition: Encoded past context ``[B,N,C]``.
            inputs: Model inputs containing optional future positions.

        Returns:
            Tuple ``(prior_logits, posterior_logits_or_none)``.
        """
        prior_hidden = torch.relu(self.prior_hidden(condition))
        prior = self.prior_logits(self.prior_dropout(prior_hidden))
        prior = prior - prior.mean(dim=-1, keepdim=True)
        future = inputs.get("future_positions")
        if future is None:
            return prior, None
        future_encoded = self._encode_future(inputs)
        posterior = self.posterior_logits(
            torch.cat([condition, future_encoded], dim=-1)
        )
        posterior = posterior - posterior.mean(dim=-1, keepdim=True)
        return prior, posterior

    def _decode_controls(self, condition, states, training):
        """Decode bivariate Gaussian control sequences for every latent state.

        Args:
            condition: Encoded context ``[B,N,C]``.
            states: Node state histories ``[B,N,T,6]``.
            training: Whether to feed reparameterized controls autoregressively.

        Returns:
            Raw control parameters ``[B,N,K,T,5]``.
        """
        batch_size, num_agents = condition.shape[:2]
        identity = torch.eye(
            self.num_latent_categories,
            device=condition.device,
            dtype=condition.dtype,
        )
        latent = identity.view(
            1,
            1,
            self.num_latent_categories,
            self.num_latent_categories,
        ).expand(batch_size, num_agents, -1, -1)
        expanded_condition = condition.unsqueeze(-2).expand(
            -1,
            -1,
            self.num_latent_categories,
            -1,
        )
        decoder_condition = torch.cat(
            [expanded_condition, latent],
            dim=-1,
        )
        flat_condition = decoder_condition.reshape(
            -1,
            decoder_condition.size(-1),
        )
        hidden = self.decoder_initial(flat_condition)
        previous = self.initial_control(states[..., -1, :]).unsqueeze(-2)
        previous = previous.expand(
            -1,
            -1,
            self.num_latent_categories,
            -1,
        ).reshape(-1, 2)
        outputs = []
        for _ in range(self.pred_len):
            hidden = self.decoder_cell(
                torch.cat([flat_condition, previous], dim=-1),
                hidden,
            )
            raw = self.prediction_head(hidden)
            raw = torch.cat(
                [
                    raw[..., :2],
                    raw[..., 2:4].clamp(
                        self.min_log_std,
                        self.max_log_std,
                    ),
                    raw[..., 4:5],
                ],
                dim=-1,
            )
            outputs.append(raw)
            if training:
                noise = torch.randn_like(raw[..., :2])
                correlation = torch.tanh(raw[..., 4]).clamp(
                    min=-0.999,
                    max=0.999,
                )
                correlated_noise = torch.stack(
                    [
                        noise[..., 0],
                        correlation * noise[..., 0]
                        + torch.sqrt(
                            (1.0 - correlation.square()).clamp_min(1e-6)
                        )
                        * noise[..., 1],
                    ],
                    dim=-1,
                )
                previous = raw[..., :2] + correlated_noise * torch.exp(
                    raw[..., 2:4]
                )
            else:
                previous = raw[..., :2]
        stacked = torch.stack(outputs, dim=-2)
        return stacked.view(
            batch_size,
            num_agents,
            self.num_latent_categories,
            self.pred_len,
            5,
        )

    def _control_covariance(self, raw):
        """Convert raw bivariate parameters to control covariances.

        Args:
            raw: Control parameters ending in five channels.

        Returns:
            Covariances ending in ``[2,2]``.
        """
        scale_x = torch.exp(raw[..., 2])
        scale_y = torch.exp(raw[..., 3])
        correlation = torch.tanh(raw[..., 4])
        covariance_xy = correlation * scale_x * scale_y
        return torch.stack(
            [
                scale_x.square() + self.covariance_epsilon,
                covariance_xy,
                covariance_xy,
                scale_y.square() + self.covariance_epsilon,
            ],
            dim=-1,
        ).view(*raw.shape[:-1], 2, 2)

    def _mixture_control_mode(self, raw, prior_logits, agent_mask):
        """Find the official grid-search mode of the full control mixture.

        Args:
            raw: Per-latent control parameters ``[B,N,K,T,5]``.
            prior_logits: Categorical prior logits ``[B,N,K]``.
            agent_mask: Valid-agent mask ``[B,N]``.

        Returns:
            Per-step mixture-mode controls ``[B,N,T,2]``.
        """
        controls = raw.new_zeros(*raw.shape[:2], self.pred_len, 2)
        log_weights = torch.log_softmax(prior_logits, dim=-1)
        resolution = self.mixture_mode_resolution
        valid_agents = agent_mask.nonzero(as_tuple=False)
        for batch_index, agent_index in valid_agents.tolist():
            for step in range(self.pred_len):
                parameters = raw[batch_index, agent_index, :, step]
                component_means = parameters[:, :2]
                x_min, x_max = component_means[:, 0].aminmax()
                y_min, y_max = component_means[:, 1].aminmax()
                if x_max - x_min < resolution:
                    x_values = x_min.unsqueeze(0)
                else:
                    x_values = torch.arange(
                        x_min.item(),
                        x_max.item(),
                        resolution,
                        device=raw.device,
                        dtype=raw.dtype,
                    )
                if y_max - y_min < resolution:
                    y_values = y_min.unsqueeze(0)
                else:
                    y_values = torch.arange(
                        y_min.item(),
                        y_max.item(),
                        resolution,
                        device=raw.device,
                        dtype=raw.dtype,
                    )
                grid = torch.cartesian_prod(x_values, y_values).reshape(-1, 2)
                scale = torch.exp(parameters[:, 2:4])
                correlation = torch.tanh(parameters[:, 4])
                one_minus_correlation_squared = (
                    1.0 - correlation.square()
                ).clamp(min=1e-5, max=1.0)
                best_score = None
                best_point = None
                for start in range(0, grid.size(0), self.mixture_mode_chunk_size):
                    points = grid[
                        start:start + self.mixture_mode_chunk_size
                    ]
                    difference = (
                        points.unsqueeze(1) - component_means.unsqueeze(0)
                    )
                    normalized = difference / scale.unsqueeze(0)
                    quadratic = (
                        normalized[..., 0].square()
                        + normalized[..., 1].square()
                        - 2.0
                        * correlation.unsqueeze(0)
                        * normalized[..., 0]
                        * normalized[..., 1]
                    ) / one_minus_correlation_squared.unsqueeze(0)
                    component_log_probability = -0.5 * (
                        2.0 * torch.log(
                            raw.new_tensor(2.0 * torch.pi)
                        )
                        + one_minus_correlation_squared.log().unsqueeze(0)
                        + 2.0 * scale.log().sum(dim=-1).unsqueeze(0)
                        + quadratic
                    )
                    scores = torch.logsumexp(
                        log_weights[batch_index, agent_index].unsqueeze(0)
                        + component_log_probability,
                        dim=-1,
                    )
                    chunk_score, chunk_index = scores.max(dim=0)
                    if best_score is None or chunk_score > best_score:
                        best_score = chunk_score
                        best_point = points[chunk_index]
                controls[batch_index, agent_index, step] = best_point
        return controls

    def _integrate_single_integrator(self, controls, covariance):
        """Integrate velocity distributions into position distributions.

        Args:
            controls: Velocity means ``[...,T,2]``.
            covariance: Velocity covariances ``[...,T,2,2]``.

        Returns:
            Tuple of position means and covariances.
        """
        position = torch.zeros_like(controls[..., 0, :])
        position_covariance = covariance.new_zeros(
            *covariance.shape[:-3],
            2,
            2,
        )
        means = []
        covariances = []
        for step in range(self.pred_len):
            position = single_integrator_step(
                position,
                controls[..., step, :],
                self.dt,
            )
            position_covariance = (
                position_covariance
                + covariance[..., step, :, :] * self.dt**2
            )
            means.append(position)
            covariances.append(position_covariance)
        return torch.stack(means, dim=-2), torch.stack(covariances, dim=-3)

    def _integrate_unicycle(self, controls, covariance, condition, states):
        """Integrate unicycle control distributions with linearized covariance.

        Args:
            controls: Heading-rate/acceleration means ``[B,N,K,T,2]``.
            covariance: Control covariances ``[B,N,K,T,2,2]``.
            condition: Encoded context ``[B,N,C]``.
            states: Node states ``[B,N,T,6]``.

        Returns:
            Tuple of position means and covariances.
        """
        velocity = states[..., -1, 2:4]
        heading = torch.atan2(velocity[..., 1], velocity[..., 0])
        correction = torch.tanh(
            self.heading_correction(
                torch.cat([condition, heading.unsqueeze(-1)], dim=-1)
            ).squeeze(-1)
        )
        heading = heading + correction
        speed = torch.linalg.norm(velocity, dim=-1)
        state = torch.stack(
            [
                torch.zeros_like(heading),
                torch.zeros_like(heading),
                heading,
                speed,
            ],
            dim=-1,
        ).unsqueeze(-2).expand(
            -1,
            -1,
            controls.size(-3),
            -1,
        )
        state_covariance = covariance.new_zeros(
            *state.shape[:-1],
            4,
            4,
        )
        means = []
        covariances = []
        for step in range(self.pred_len):
            control = controls[..., step, :]
            state_jacobian = unicycle_state_jacobian(
                state,
                control,
                self.dt,
                self.angular_epsilon,
            )
            control_jacobian = unicycle_control_jacobian(
                state,
                control,
                self.dt,
                self.angular_epsilon,
            )
            state_covariance = (
                state_jacobian
                @ state_covariance
                @ state_jacobian.transpose(-1, -2)
                + control_jacobian
                @ covariance[..., step, :, :]
                @ control_jacobian.transpose(-1, -2)
            )
            state = unicycle_step(
                state,
                control,
                self.dt,
                self.angular_epsilon,
            )
            means.append(state[..., :2])
            covariances.append(state_covariance[..., :2, :2])
        return torch.stack(means, dim=-2), torch.stack(covariances, dim=-3)

    def _integrate(self, raw, condition, inputs):
        """Integrate type-specific control distributions.

        Args:
            raw: Raw controls ``[B,N,K,T,5]``.
            condition: Encoded context ``[B,N,C]``.
            inputs: Model inputs containing state histories and agent types.

        Returns:
            Position means and covariances for every latent category.
        """
        controls = raw[..., :2]
        control_covariance = self._control_covariance(raw)
        pedestrian_mean, pedestrian_covariance = (
            self._integrate_single_integrator(
                controls,
                control_covariance,
            )
        )
        vehicle_mean, vehicle_covariance = self._integrate_unicycle(
            controls,
            control_covariance,
            condition,
            inputs["raw_states"],
        )
        pedestrian = (inputs["agent_types"] == 0)
        mean_mask = pedestrian.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        covariance_mask = mean_mask.unsqueeze(-1)
        return (
            torch.where(mean_mask, pedestrian_mean, vehicle_mean),
            torch.where(
                covariance_mask,
                pedestrian_covariance,
                vehicle_covariance,
            ),
        )

    def _integrate_deterministic_controls(self, controls, condition, inputs):
        """Integrate one control sequence per agent using its dynamics.

        Args:
            controls: Deterministic controls ``[B,N,T,2]``.
            condition: Encoded past context ``[B,N,C]``.
            inputs: Model inputs containing raw state and agent type.

        Returns:
            Relative position trajectory ``[B,N,T,2]``.
        """
        expanded = controls.unsqueeze(-3)
        covariance = controls.new_zeros(
            *expanded.shape[:-1],
            2,
            2,
        )
        pedestrian_mean, _ = self._integrate_single_integrator(
            expanded,
            covariance,
        )
        vehicle_mean, _ = self._integrate_unicycle(
            expanded,
            covariance,
            condition,
            inputs["raw_states"],
        )
        pedestrian = inputs["agent_types"] == 0
        return torch.where(
            pedestrian.unsqueeze(-1).unsqueeze(-1),
            pedestrian_mean.squeeze(-3),
            vehicle_mean.squeeze(-3),
        )

    def forward(self, inputs, sample=False):
        """Run conditional encoding, latent inference, and dynamics decoding.

        Args:
            inputs: Preprocessed scene input dictionary.
            sample: Whether autoregressive decoder feedback is sampled. This
                is enabled by ``validation_forward`` to match the official
                validation likelihood and remains disabled for prediction.

        Returns:
            Loss-facing dictionary with every latent trajectory distribution,
            categorical prior/posterior logits, and validity masks.
        """
        condition = self._encode_condition(inputs)
        prior_logits, posterior_logits = self._latent_logits(condition, inputs)
        raw = self._decode_controls(
            condition,
            inputs["states"],
            training=self.training or bool(sample),
        )
        means, covariances = self._integrate(raw, condition, inputs)
        logits = (
            posterior_logits
            if self.training and posterior_logits is not None
            else prior_logits
        )
        agent_mask = inputs["agent_mask"].to(
            device=means.device,
            dtype=means.dtype,
        )
        means = means * agent_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        covariances = covariances * agent_mask.unsqueeze(
            -1
        ).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return {
            "mode_means": means,
            "mode_covariances": covariances,
            "control_parameters": raw,
            "encoded_condition": condition,
            "mode_logits": logits,
            "prior_logits": prior_logits,
            "posterior_logits": posterior_logits,
            "latent_mask": (
                inputs["agent_mask"]
                & inputs["target_agent"]
                & inputs["future_mask"].any(dim=-1)
            ),
        }

    def validation_forward(self, inputs):
        """Run the official stochastic autoregressive validation path.

        Args:
            inputs: Preprocessed model-input dictionary.

        Returns:
            Loss-facing prediction dictionary decoded with sampled Gaussian
            feedback and prior latent probabilities.
        """
        return self.forward(inputs, sample=True)

    def postprocess(self, raw_output, model_input):
        """Translate relative position distributions into world coordinates.

        Args:
            raw_output: Forward output containing relative mode means.
            model_input: Inputs containing absolute current positions.

        Returns:
            Public trajectory, probability, and covariance dictionary.
        """
        probabilities = torch.softmax(raw_output["prior_logits"], dim=-1)
        count = min(self.num_modes, probabilities.size(-1))
        selected_probabilities, indices = torch.topk(
            probabilities,
            k=count,
            dim=-1,
        )
        mean_index = indices.unsqueeze(-1).unsqueeze(-1).expand(
            *indices.shape,
            self.pred_len,
            2,
        )
        covariance_index = indices.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        covariance_index = covariance_index.expand(
            *indices.shape,
            self.pred_len,
            2,
            2,
        )
        means = raw_output["mode_means"].gather(-3, mean_index)
        covariances = raw_output["mode_covariances"].gather(
            -4,
            covariance_index,
        )
        deterministic_controls = self._mixture_control_mode(
            raw_output["control_parameters"],
            raw_output["prior_logits"],
            model_input["agent_mask"],
        )
        deterministic_relative = self._integrate_deterministic_controls(
            deterministic_controls,
            raw_output["encoded_condition"],
            model_input,
        )
        absolute = self.postprocessor.process(
            means,
            model_input["last_position"],
        )
        deterministic_absolute = self.postprocessor.process(
            deterministic_relative,
            model_input["last_position"],
        )
        mask = model_input["agent_mask"].to(
            device=absolute.device,
            dtype=absolute.dtype,
        )
        return {
            "trajectories": absolute * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
            "probabilities": selected_probabilities * mask.unsqueeze(-1),
            "pred_traj": deterministic_absolute * mask.unsqueeze(
                -1
            ).unsqueeze(-1),
            "covariances": covariances * mask.unsqueeze(
                -1
            ).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
        }

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move nested tensors to a device.

        Args:
            value: Tensor or nested container.
            device: Destination device.

        Returns:
            Device-moved value with the original container structure.
        """
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: cls._move_to_device(item, device)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._move_to_device(item, device) for item in value]
        return value

    @torch.no_grad()
    def predict(self, sample):
        """Predict highest-probability latent modes for one raw scene.

        Args:
            sample: Unified raw scene dictionary.

        Returns:
            Public prediction dictionary shaped ``[1,N,K,T,...]``.
        """
        if not isinstance(sample, dict):
            raise TypeError(
                "TrajectronPlusPlus.predict expects one scene dictionary."
            )
        batch = {
            "layout": "scene",
            "objects": [sample.get("objects", [])],
            "samples": [sample],
        }
        model_batch = self.preprocess(batch)
        device = next(self.parameters()).device
        inputs = self._move_to_device(model_batch["input"], device)
        was_training = self.training
        self.eval()
        raw = self.forward(inputs)
        output = self.postprocess(raw, inputs)
        self.train(was_training)
        return output
