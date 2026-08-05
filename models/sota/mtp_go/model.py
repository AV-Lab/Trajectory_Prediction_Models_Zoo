#!/usr/bin/env python3
"""Public MTP-GO model and TrajZoo pipeline integration."""

import torch

from models.base_model import BaseModel

from .decoder import MTPGODecoder
from .motion_model import MTPGOMotionModel


class MTPGO(BaseModel):
    """Graph-recurrent multimodal prediction with learned neural dynamics.

    MTP-GO represents all agents present at prediction time as one complete
    graph. Graph networks replace the linear mappings inside both encoder and
    decoder GRU gates, preserving interaction reasoning throughout rollout.
    A temporal-attention decoder predicts controls and process-noise matrices
    for each mixture component. Learned first- or second-order neural ODE
    dynamics propagate state means, while an EKF time update propagates their
    full-state covariances.

    This port intentionally has no HD-map branch. For urban LevelX data it
    retains the paper's polar context features around a configured junction or
    roundabout origin. It freezes the final observed graph during decoding,
    avoiding future-topology leakage in the released implementation.
    """

    def __init__(
        self,
        interaction_preprocessor,
        interaction_encoder,
        preprocessor,
        postprocessor,
        obs_len,
        pred_len,
        node_feature_dim,
        hidden_dim,
        num_mixtures,
        num_modes,
        motion_order,
        ode_solver,
        dt,
        ode_hidden_dim,
        ode_num_layers,
        control_limits,
        decoder_dropout,
        negative_slope,
        initial_uncertainty,
        gradient_clip_norm,
    ):
        """Initialize the official-style graph encoder and dynamics decoder.

        Args:
            interaction_preprocessor: Temporal complete-graph constructor.
            interaction_encoder: MTP-GO Graph-GRU history encoder.
            preprocessor: Relative-position trajectory preprocessor.
            postprocessor: Translation postprocessor.
            obs_len: Number of observed positions.
            pred_len: Number of predicted positions.
            node_feature_dim: Dynamic feature dimension, including polar context.
            hidden_dim: Graph-GRU hidden dimension.
            num_mixtures: Number of trained Gaussian mixture components.
            num_modes: Maximum trajectories exposed by prediction.
            motion_order: First- or second-order neural dynamics.
            ode_solver: Fixed-step ODE solver.
            dt: Sampling interval in seconds.
            ode_hidden_dim: Neural dynamics hidden dimension.
            ode_num_layers: Neural dynamics hidden-layer count.
            control_limits: Two symmetric control limits.
            decoder_dropout: Decoder dropout probability.
            negative_slope: Decoder leaky-ReLU slope.
            initial_uncertainty: Initial full-state covariance diagonal.
            gradient_clip_norm: Training gradient-norm limit.

        Returns:
            None.
        """
        super().__init__(preprocessor=preprocessor, postprocessor=postprocessor)
        self.interaction_preprocessor = interaction_preprocessor
        self.interaction_encoder = interaction_encoder
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.node_feature_dim = int(node_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_mixtures = int(num_mixtures)
        self.num_modes = int(num_modes)
        self.motion_order = int(motion_order)
        self.ode_solver = str(ode_solver)
        self.dt = float(dt)
        self.ode_hidden_dim = int(ode_hidden_dim)
        self.ode_num_layers = int(ode_num_layers)
        self.control_limits = list(control_limits)
        self.decoder_dropout = float(decoder_dropout)
        self.negative_slope = float(negative_slope)
        self.initial_uncertainty = float(initial_uncertainty)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.teacher_forcing_probability = 0.0
        self._validate_parameters()

        self.motion_model = MTPGOMotionModel(
            order=self.motion_order,
            solver=self.ode_solver,
            dt=self.dt,
            hidden_dim=self.ode_hidden_dim,
            num_layers=self.ode_num_layers,
            control_limits=self.control_limits,
        )
        self.state_dim = self.motion_model.state_dim
        self.decoder = MTPGODecoder(
            state_dim=self.state_dim,
            hidden_dim=self.hidden_dim,
            num_mixtures=self.num_mixtures,
            observation_steps=self.obs_len,
            num_graph_layers=self.interaction_encoder.num_graph_layers,
            graph_layer=self.interaction_encoder.graph_layer,
            num_heads=self.interaction_encoder.num_heads,
            dropout=self.decoder_dropout,
            negative_slope=self.negative_slope,
        )

    def _validate_parameters(self):
        """Validate model and composed-component contracts.

        Args:
            None.

        Returns:
            None.
        """
        if self.preprocessor is None or self.postprocessor is None:
            raise ValueError("MTP-GO requires trajectory pre/postprocessors.")
        if self.interaction_preprocessor is None:
            raise ValueError("MTP-GO requires its temporal graph preprocessor.")
        if self.interaction_encoder is None:
            raise ValueError("MTP-GO requires its Graph-GRU encoder.")
        if min(
            self.obs_len,
            self.pred_len,
            self.node_feature_dim,
            self.hidden_dim,
            self.num_mixtures,
            self.num_modes,
            self.ode_hidden_dim,
            self.ode_num_layers,
        ) <= 0:
            raise ValueError("MTP-GO dimensions must be positive.")
        if self.obs_len < 2:
            raise ValueError("MTP-GO requires at least two observations.")
        if self.node_feature_dim != 9:
            raise ValueError("MTP-GO requires its nine temporal node features.")
        if self.num_modes > self.num_mixtures:
            raise ValueError("num_modes cannot exceed num_mixtures.")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive.")
        if not 0.0 <= self.decoder_dropout < 1.0:
            raise ValueError("decoder_dropout must be in [0,1).")
        if min(
            self.negative_slope,
            self.initial_uncertainty,
            self.gradient_clip_norm,
        ) <= 0.0:
            raise ValueError("MTP-GO scalar stability parameters must be positive.")
        if int(self.interaction_encoder.input_dim) != self.node_feature_dim:
            raise ValueError("Graph encoder input_dim must match node_feature_dim.")
        if int(self.interaction_encoder.hidden_dim) != self.hidden_dim:
            raise ValueError("Graph encoder hidden_dim must match model hidden_dim.")
        if int(self.interaction_encoder.num_mixtures) != self.num_mixtures:
            raise ValueError(
                "Graph encoder num_mixtures must match model num_mixtures."
            )

    def set_teacher_forcing_probability(self, probability):
        """Set the scheduled batch-level teacher-forcing probability.

        Args:
            probability: Probability in ``[0,1]``.

        Returns:
            None.
        """
        probability = float(probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("teacher-forcing probability must be in [0,1].")
        self.teacher_forcing_probability = probability

    @staticmethod
    def _collect_scene_objects(batch):
        """Collect selected scene objects and alignment metadata.

        Args:
            batch: Raw scene-layout batch.

        Returns:
            Tuple of raw scenes, selected scenes, and source indices.
        """
        scenes = batch.get("objects", [])
        samples = batch.get("samples", [])
        raw_scenes = [
            sample.get("objects", []) if isinstance(sample, dict) else []
            for sample in samples
        ]
        if len(raw_scenes) != len(scenes):
            raw_scenes = scenes
        indices = batch.get("selected_indices")
        if indices is None:
            indices = [list(range(len(scene))) for scene in scenes]
        return raw_scenes, scenes, indices

    def _finite_difference(self, values, mask):
        """Differentiate valid values with centered interior differences.

        Args:
            values: Sequence shaped ``[T,D]``.
            mask: Valid-timestep mask shaped ``[T]``.

        Returns:
            Derivative sequence shaped ``[T,D]``.
        """
        derivative = torch.zeros_like(values)
        valid_indices = mask.nonzero(as_tuple=False).squeeze(-1)
        valid_values = values[valid_indices]
        if valid_values.size(0) < 2:
            return derivative
        valid_derivative = torch.zeros_like(valid_values)
        valid_derivative[0] = (valid_values[1] - valid_values[0]) / self.dt
        valid_derivative[-1] = (
            valid_values[-1] - valid_values[-2]
        ) / self.dt
        if valid_values.size(0) > 2:
            valid_derivative[1:-1] = (
                valid_values[2:] - valid_values[:-2]
            ) / (2.0 * self.dt)
        derivative[valid_indices] = valid_derivative
        return derivative

    @staticmethod
    def _heading_history(obj, obs_len, velocity, mask):
        """Collect provided headings and infer missing entries from velocity.

        Args:
            obj: Unified agent dictionary.
            obs_len: Padded observation length.
            velocity: Derived velocity sequence ``[T,2]``.
            mask: Valid observation mask ``[T]``.

        Returns:
            Heading sequence shaped ``[T,1]``.
        """
        current_state = obj.get("current_state") or {}
        values = list(obj.get("past_heading") or [])
        values.append(current_state.get("heading"))
        values = values[-int(obs_len):]
        offset = int(obs_len) - len(values)
        heading = velocity.new_zeros(int(obs_len))
        inferred = torch.atan2(velocity[:, 1], velocity[:, 0])
        heading.copy_(inferred)
        for index, value in enumerate(values):
            if value is not None:
                heading[offset + index] = float(value)
        heading = torch.atan2(torch.sin(heading), torch.cos(heading))
        return (heading * mask.to(heading.dtype)).unsqueeze(-1)

    @staticmethod
    def _vector_history(obj, past_key, current_key, obs_len, fallback, mask):
        """Collect a padded vector history with a numerical fallback.

        Args:
            obj: Unified agent dictionary.
            past_key: Object key containing historical vectors.
            current_key: Current-state vector key.
            obs_len: Padded observation length.
            fallback: Fallback vectors shaped ``[T,2]``.
            mask: Valid observation mask shaped ``[T]``.

        Returns:
            Vector history shaped ``[T,2]``.
        """
        current_state = obj.get("current_state") or {}
        values = list(obj.get(past_key) or [])
        values.append(current_state.get(current_key))
        values = values[-int(obs_len):]
        offset = int(obs_len) - len(values)
        result = fallback.clone()
        for index, value in enumerate(values):
            if value is None:
                continue
            vector = torch.as_tensor(
                value, device=result.device, dtype=result.dtype
            ).flatten()
            if vector.numel() >= 2 and torch.isfinite(vector[:2]).all():
                result[offset + index] = vector[:2]
        return result * mask.to(result.dtype).unsqueeze(-1)

    def _collect_agent_tensors(self, scenes, max_agents, configured_origins):
        """Build padded shared-frame state histories and supervision.

        Args:
            scenes: Selected objects grouped by scene.
            max_agents: Shared padded agent capacity.
            configured_origins: Optional fixed origin for every scene.

        Returns:
            Dictionary of model tensors and masks.
        """
        batch_size = len(scenes)
        tensors = {
            "absolute_history": torch.zeros(batch_size, max_agents, self.obs_len, 2),
            "observation_mask": torch.zeros(
                batch_size, max_agents, self.obs_len, dtype=torch.bool
            ),
            "last_position": torch.zeros(batch_size, max_agents, 2),
            "future_relative": torch.zeros(
                batch_size, max_agents, self.pred_len, 2
            ),
            "future_mask": torch.zeros(
                batch_size, max_agents, self.pred_len, dtype=torch.bool
            ),
            "future_velocity": torch.zeros(
                batch_size, max_agents, self.pred_len, 2
            ),
            "future_velocity_mask": torch.zeros(
                batch_size, max_agents, self.pred_len, dtype=torch.bool
            ),
            "agent_mask": torch.zeros(batch_size, max_agents, dtype=torch.bool),
            "target_agent": torch.zeros(batch_size, max_agents, dtype=torch.bool),
        }
        headings = torch.zeros(batch_size, max_agents, self.obs_len, 1)
        velocities = torch.zeros_like(tensors["absolute_history"])
        accelerations = torch.zeros_like(tensors["absolute_history"])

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
                observation_mask = processed["obs_mask"]
                absolute_history = (
                    processed["obs_traj"] + processed["last_position"].unsqueeze(0)
                )
                derived_velocity = self._finite_difference(
                    absolute_history, observation_mask
                )
                velocity = self._vector_history(
                    obj,
                    "past_velocity",
                    "velocity",
                    self.obs_len,
                    derived_velocity,
                    observation_mask,
                )
                derived_acceleration = self._finite_difference(
                    velocity, observation_mask
                )
                acceleration = self._vector_history(
                    obj,
                    "past_acceleration",
                    "acceleration",
                    self.obs_len,
                    derived_acceleration,
                    observation_mask,
                )
                tensors["absolute_history"][scene_index, agent_index] = absolute_history
                tensors["observation_mask"][scene_index, agent_index] = observation_mask
                tensors["last_position"][scene_index, agent_index] = processed[
                    "last_position"
                ]
                velocities[scene_index, agent_index] = velocity
                accelerations[scene_index, agent_index] = acceleration
                headings[scene_index, agent_index] = self._heading_history(
                    obj, self.obs_len, velocity, observation_mask
                )
                if "future_traj" in processed:
                    tensors["future_relative"][scene_index, agent_index] = processed[
                        "future_traj"
                    ]
                    tensors["future_mask"][scene_index, agent_index] = processed[
                        "future_mask"
                    ]
                    for step, value in enumerate(
                        list(obj.get("future_velocity") or [])[: self.pred_len]
                    ):
                        if value is None:
                            continue
                        vector = torch.as_tensor(value, dtype=torch.float32).flatten()
                        if vector.numel() >= 2 and torch.isfinite(vector[:2]).all():
                            tensors["future_velocity"][
                                scene_index, agent_index, step
                            ] = vector[:2]
                            tensors["future_velocity_mask"][
                                scene_index, agent_index, step
                            ] = True
                tensors["agent_mask"][scene_index, agent_index] = True
                tensors["target_agent"][scene_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )

        scene_anchor = torch.zeros(batch_size, 2)
        for scene_index in range(batch_size):
            configured = configured_origins[scene_index]
            if configured is not None:
                origin = torch.as_tensor(configured, dtype=scene_anchor.dtype).flatten()
                if origin.numel() >= 2 and torch.isfinite(origin[:2]).all():
                    scene_anchor[scene_index] = origin[:2]
                    continue
            valid = tensors["agent_mask"][scene_index].nonzero(
                as_tuple=False
            ).squeeze(-1)
            if valid.numel() > 0:
                scene_anchor[scene_index] = tensors["last_position"][
                    scene_index, valid[0]
                ]
        shared_history = tensors["absolute_history"] - scene_anchor[:, None, None]
        shared_history = shared_history * tensors["observation_mask"].unsqueeze(-1)
        tensors["shared_history"] = shared_history
        tensors["scene_anchor"] = scene_anchor
        tensors["velocity_history"] = velocities
        tensors["acceleration_history"] = accelerations
        tensors["heading_history"] = headings
        polar_radius = torch.linalg.vector_norm(shared_history, dim=-1, keepdim=True)
        polar_angle = torch.atan2(
            shared_history[..., 1], shared_history[..., 0]
        ).unsqueeze(-1)
        polar_context = torch.cat([polar_radius, polar_angle], dim=-1)
        polar_context = polar_context * tensors["observation_mask"].unsqueeze(-1)
        tensors["node_features"] = torch.cat(
            [shared_history, headings, velocities, accelerations, polar_context],
            dim=-1,
        )
        return tensors

    def _future_states(self, tensors):
        """Build future motion-state targets in per-agent local coordinates.

        Args:
            tensors: Collected agent tensors.

        Returns:
            Tuple of local target states and shared-frame teacher states.
        """
        local_position = tensors["future_relative"]
        if self.motion_order == 1:
            local_state = local_position
        else:
            future_absolute = local_position + tensors["last_position"].unsqueeze(-2)
            previous = torch.cat(
                [tensors["last_position"].unsqueeze(-2), future_absolute], dim=-2
            )
            future_velocity = (previous[..., 1:, :] - previous[..., :-1, :]) / self.dt
            future_velocity = torch.where(
                tensors["future_velocity_mask"].unsqueeze(-1),
                tensors["future_velocity"],
                future_velocity,
            )
            local_state = torch.cat([local_position, future_velocity], dim=-1)
        current_shared = tensors["last_position"] - tensors["scene_anchor"].unsqueeze(1)
        shared_state = local_state.clone()
        shared_state[..., :2] = (
            shared_state[..., :2] + current_shared.unsqueeze(-2)
        )
        return local_state, shared_state

    def preprocess(self, batch):
        """Convert a raw scene batch into MTP-GO tensors.

        Args:
            batch: Scene-layout loader batch.

        Returns:
            Batch copy containing model input, loss output, and metadata.
        """
        if not isinstance(batch, dict) or batch.get("layout") != "scene":
            raise ValueError("MTP-GO expects a scene-layout batch.")
        raw_scenes, scenes, selected_indices = self._collect_scene_objects(batch)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)
        samples = batch.get("samples", [])
        configured_origins = []
        for scene_index in range(len(scenes)):
            sample = samples[scene_index] if scene_index < len(samples) else {}
            metadata = sample.get("metadata", {}) if isinstance(sample, dict) else {}
            configured_origins.append(metadata.get("scene_origin"))
        tensors = self._collect_agent_tensors(
            scenes, max_agents, configured_origins
        )
        graph = self.interaction_preprocessor(
            tensors["shared_history"],
            tensors["observation_mask"],
            tensors["agent_mask"],
        )
        future_state, teacher_state = self._future_states(tensors)
        current_shared = tensors["last_position"] - tensors["scene_anchor"].unsqueeze(1)
        current_state = current_shared
        if self.motion_order == 2:
            current_state = torch.cat(
                [current_shared, tensors["velocity_history"][..., -1, :]], dim=-1
            )
        training_mask = (
            tensors["future_mask"]
            & tensors["agent_mask"].unsqueeze(-1)
            & tensors["target_agent"].unsqueeze(-1)
        )
        model_input = {
            "node_features": tensors["node_features"],
            "graph": graph,
            "current_state": current_state,
            "current_shared_position": current_shared,
            "future_state": teacher_state,
            "future_mask": tensors["future_mask"],
            "agent_mask": tensors["agent_mask"],
            "target_agent": tensors["target_agent"],
            "last_position": tensors["last_position"],
        }
        result = dict(batch)
        result["input"] = model_input
        result["output"] = {
            "target": future_state[..., :2],
            "target_state": future_state,
            "mask": training_mask,
            "future_traj": tensors["future_relative"]
            + tensors["last_position"].unsqueeze(-2),
            "last_position": tensors["last_position"],
            "target_agent": tensors["target_agent"],
            "agent_mask": tensors["agent_mask"],
        }
        result["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "track_ids": [[obj.get("track_id") for obj in scene] for scene in scenes],
            "selected_indices": selected_indices,
            "num_agents": [len(scene) for scene in scenes],
            "num_objects": [len(scene) for scene in raw_scenes],
        }
        return result

    def _use_teacher_forcing(self):
        """Draw the official one-per-batch teacher-forcing decision.

        Args:
            None.

        Returns:
            Whether this training rollout uses teacher forcing.
        """
        if not self.training or self.teacher_forcing_probability <= 0.0:
            return False
        return bool(
            torch.rand((), device=next(self.parameters()).device)
            < self.teacher_forcing_probability
        )

    def forward(self, inputs):
        """Encode graph histories and decode all mixture distributions.

        Args:
            inputs: Preprocessed MTP-GO input dictionary.

        Returns:
            Loss-facing mixture means, full covariances, and constant logits.
        """
        graph = inputs["graph"]
        encoder_history, mixture_logits = self.interaction_encoder(
            inputs["node_features"], graph
        )
        hidden = encoder_history[..., -1, :]
        batch_size, num_agents = hidden.shape[:2]
        current_state = inputs["current_state"].unsqueeze(-2).expand(
            -1, -1, self.num_mixtures, -1
        )
        covariance = torch.eye(
            self.state_dim,
            device=hidden.device,
            dtype=hidden.dtype,
        ).view(1, 1, 1, self.state_dim, self.state_dim)
        covariance = covariance.expand(
            batch_size, num_agents, self.num_mixtures, -1, -1
        ) * self.initial_uncertainty
        decoder_input = hidden.new_zeros(
            batch_size, num_agents, self.num_mixtures * self.state_dim
        )
        encoder_mask = torch.cat(
            [
                inputs["agent_mask"].unsqueeze(-1),
                graph["observation_node_mask"].permute(0, 2, 1),
            ],
            dim=-1,
        )
        teacher_forcing = self._use_teacher_forcing()
        predicted_states = []
        predicted_covariances = []
        process_noises = []
        controls_history = []

        for step in range(self.pred_len):
            controls, process_noise, hidden = self.decoder(
                decoder_input,
                hidden,
                encoder_history,
                encoder_mask,
                graph["decoder_adjacency"],
                graph["decoder_node_mask"],
            )
            prior_state = current_state
            next_state, limited_controls = self.motion_model.transition(
                prior_state, controls
            )
            covariance = self.motion_model.propagate_covariance(
                covariance,
                prior_state,
                limited_controls,
                process_noise,
            )
            predicted_states.append(next_state)
            predicted_covariances.append(covariance)
            process_noises.append(process_noise)
            controls_history.append(limited_controls)

            feedback = next_state.detach()
            if teacher_forcing:
                teacher = inputs["future_state"][:, :, step].unsqueeze(-2).expand(
                    -1, -1, self.num_mixtures, -1
                )
                valid = inputs["future_mask"][:, :, step]
                feedback = torch.where(
                    valid.unsqueeze(-1).unsqueeze(-1), teacher, feedback
                )
            current_state = feedback
            decoder_input = feedback.reshape(
                batch_size, num_agents, self.num_mixtures * self.state_dim
            )

        full_states = torch.stack(predicted_states, dim=-2)
        full_covariances = torch.stack(predicted_covariances, dim=-3)
        current_shared = inputs["current_shared_position"].unsqueeze(-2).unsqueeze(-2)
        local_states = full_states.clone()
        local_states[..., :2] = local_states[..., :2] - current_shared
        position_means = local_states[..., :2]
        position_covariances = full_covariances[..., :2, :2]
        valid = inputs["agent_mask"].to(position_means.dtype)
        position_means = position_means * valid[..., None, None, None]
        position_covariances = position_covariances * valid[
            ..., None, None, None, None
        ]
        return {
            "mode_means": position_means,
            "mode_covariances": position_covariances,
            "mode_logits": mixture_logits,
            "full_state_means": local_states,
            "full_state_covariances": full_covariances,
            "controls": torch.stack(controls_history, dim=-2),
            "process_noises": torch.stack(process_noises, dim=-3),
        }

    def validation_forward(self, inputs):
        """Run validation without teacher forcing.

        Args:
            inputs: Preprocessed MTP-GO inputs.

        Returns:
            Loss-facing mixture prediction dictionary.
        """
        return self.forward(inputs)

    def postprocess(self, raw_output, model_input):
        """Select probable modes and translate positions to world coordinates.

        Args:
            raw_output: Forward output containing all trained modes.
            model_input: Inputs containing absolute current positions.

        Returns:
            Public trajectory, probability, and covariance dictionary.
        """
        probabilities = torch.softmax(raw_output["mode_logits"], dim=-1)
        count = min(self.num_modes, probabilities.size(-1))
        selected_probabilities, indices = torch.topk(
            probabilities, k=count, dim=-1
        )
        selected_probabilities = selected_probabilities / selected_probabilities.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)
        mean_indices = indices[..., None, None].expand(
            *indices.shape, self.pred_len, 2
        )
        covariance_indices = indices[..., None, None, None].expand(
            *indices.shape, self.pred_len, 2, 2
        )
        means = raw_output["mode_means"].gather(-3, mean_indices)
        covariances = raw_output["mode_covariances"].gather(
            -4, covariance_indices
        )
        trajectories = self.postprocessor.process(
            means, model_input["last_position"]
        )
        deterministic = trajectories[..., 0, :, :]
        mask = model_input["agent_mask"].to(trajectories.dtype)
        return {
            "trajectories": trajectories * mask[..., None, None, None],
            "probabilities": selected_probabilities * mask.unsqueeze(-1),
            "pred_traj": deterministic * mask[..., None, None],
            "covariances": covariances * mask[..., None, None, None, None],
        }

    @classmethod
    def _move_to_device(cls, value, device):
        """Recursively move nested tensors to a device.

        Args:
            value: Tensor or nested container.
            device: Destination device.

        Returns:
            Device-local value with matching structure.
        """
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {
                key: cls._move_to_device(item, device) for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._move_to_device(item, device) for item in value]
        return value

    @torch.no_grad()
    def predict(self, sample):
        """Predict ranked MTP-GO modes for one raw scene.

        Args:
            sample: Unified raw scene dictionary.

        Returns:
            Public prediction dictionary shaped ``[1,N,K,T,...]``.
        """
        if not isinstance(sample, dict):
            raise TypeError("MTPGO.predict expects one scene dictionary.")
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
        output = self.postprocess(self.forward(inputs), inputs)
        self.train(was_training)
        return output
