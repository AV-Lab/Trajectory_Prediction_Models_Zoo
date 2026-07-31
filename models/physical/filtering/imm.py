#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from models.base_model import BaseModel
from models.physical.filtering.ukf_core import UKFCore


class IMM(BaseModel):
    """Three-mode UKF Interacting Multiple Model trajectory predictor.

    The fixed mode order is ``0: CV, 1: CA, 2: CTRV``. Every internal mode
    uses the common state ``[x, y, speed, heading, acceleration, yaw_rate]`` so
    complete state means and covariances can be mixed before every prediction.

    CV describes straight constant-speed motion and resets acceleration and
    yaw rate to zero. CA describes straight longitudinal acceleration, keeps
    acceleration constant, limits mean deceleration before propagation to
    prevent implicit reversal, and resets yaw rate. CTRV describes constant-speed coordinated turns,
    keeps yaw rate constant, resets acceleration, and uses the straight-motion
    limit for negligible turn rates. These are internal six-state UKF modes;
    they are not wrappers around the standalone CV, CA, or CTRV models.

    During filtering, the model performs Markov probability prediction, state
    interaction, mode-specific UKF prediction, position correction, and
    likelihood-based mode update. Future steps retain interaction but omit the
    measurement correction. The returned trajectory and covariance are a
    moment-matched Gaussian containing both within-mode uncertainty and
    disagreement between mode means.
    """

    minimum_observations = 3
    state_dim = 6
    num_modes = 3
    mode_names = ("cv", "ca", "ctrv")

    def __init__(
        self,
        obs_len,
        pred_len,
        transition_matrix,
        initial_mode_probabilities,
        alpha,
        beta,
        kappa,
        cv_process_position_std,
        cv_process_speed_std,
        cv_process_heading_std,
        cv_process_acceleration_std,
        cv_process_yaw_rate_std,
        ca_process_position_std,
        ca_process_speed_std,
        ca_process_heading_std,
        ca_process_acceleration_std,
        ca_process_yaw_rate_std,
        ctrv_process_position_std,
        ctrv_process_speed_std,
        ctrv_process_heading_std,
        ctrv_process_acceleration_std,
        ctrv_process_yaw_rate_std,
        measurement_position_std,
        initial_position_std,
        initial_speed_std,
        initial_heading_std,
        initial_acceleration_std,
        initial_yaw_rate_std,
        turn_rate_epsilon,
        speed_epsilon,
        probability_floor,
        input_dim,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.turn_rate_epsilon = float(turn_rate_epsilon)
        self.speed_epsilon = float(speed_epsilon)
        self.probability_floor = float(probability_floor)
        self.measurement_position_std = float(measurement_position_std)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)
        self.initial_stds = (
            float(initial_position_std),
            float(initial_speed_std),
            float(initial_heading_std),
            float(initial_acceleration_std),
            float(initial_yaw_rate_std),
        )
        self.process_stds = (
            (
                float(cv_process_position_std),
                float(cv_process_speed_std),
                float(cv_process_heading_std),
                float(cv_process_acceleration_std),
                float(cv_process_yaw_rate_std),
            ),
            (
                float(ca_process_position_std),
                float(ca_process_speed_std),
                float(ca_process_heading_std),
                float(ca_process_acceleration_std),
                float(ca_process_yaw_rate_std),
            ),
            (
                float(ctrv_process_position_std),
                float(ctrv_process_speed_std),
                float(ctrv_process_heading_std),
                float(ctrv_process_acceleration_std),
                float(ctrv_process_yaw_rate_std),
            ),
        )

        if transition_matrix is None:
            transition_matrix = [
                [0.95, 0.025, 0.025],
                [0.025, 0.95, 0.025],
                [0.025, 0.025, 0.95],
            ]
        self.transition_matrix = torch.as_tensor(
            transition_matrix,
            dtype=torch.float32,
        )

        if initial_mode_probabilities is None:
            initial_mode_probabilities = [
                1.0 / self.num_modes
            ] * self.num_modes
        self.initial_mode_probabilities = torch.as_tensor(
            initial_mode_probabilities,
            dtype=torch.float32,
        )
        self._validate_parameters()
        probabilities = (
            self.initial_mode_probabilities
            / self.initial_mode_probabilities.sum()
        )

        self._ukf = UKFCore(
            state_dim=self.state_dim,
            angle_index=3,
            alpha=self.alpha,
            beta=self.beta,
            kappa=self.kappa,
        )
        self.register_buffer(
            "_transition_matrix",
            self.transition_matrix,
            persistent=False,
        )
        self.register_buffer(
            "_initial_mode_probabilities", probabilities, persistent=False
        )
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def _validate_parameters(self):
        """Validate configured IMM parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.obs_len < self.minimum_observations:
            raise ValueError("IMM requires obs_len >= 3.")
        if self.pred_len < 1:
            raise ValueError("IMM requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError("IMM currently supports 2D positions only.")
        if self.measurement_position_std <= 0.0:
            raise ValueError("measurement_position_std must be positive.")
        if min(self.initial_stds) < 0.0:
            raise ValueError(
                "Initial-state standard deviations must be nonnegative."
            )
        if min(
            value for mode in self.process_stds for value in mode
        ) < 0.0:
            raise ValueError(
                "Process standard deviations must be nonnegative."
            )
        if min(
            self.turn_rate_epsilon,
            self.speed_epsilon,
            self.probability_floor,
        ) <= 0.0:
            raise ValueError(
                "Motion thresholds and probability_floor must be positive."
            )
        if self.transition_matrix.shape != (
            self.num_modes,
            self.num_modes,
        ):
            raise ValueError("transition_matrix must have shape [3, 3].")
        if (
            (self.transition_matrix < 0.0).any()
            or not torch.isfinite(self.transition_matrix).all()
        ):
            raise ValueError("transition_matrix must be finite and nonnegative.")
        if not torch.allclose(
            self.transition_matrix.sum(dim=-1),
            torch.ones(self.num_modes),
            atol=1e-6,
        ):
            raise ValueError("Each transition_matrix row must sum to one.")
        if self.initial_mode_probabilities.shape != (self.num_modes,):
            raise ValueError("initial_mode_probabilities must have shape [3].")
        if (
            (self.initial_mode_probabilities < 0.0).any()
            or not torch.isfinite(self.initial_mode_probabilities).all()
        ):
            raise ValueError(
                "initial_mode_probabilities must be finite and nonnegative."
            )
        if self.initial_mode_probabilities.sum() <= 0.0:
            raise ValueError("initial_mode_probabilities must contain positive mass.")

    def preprocess(self, batch):
        """Convert a raw track-layout batch into filter inputs and targets."""
        if not isinstance(batch, dict):
            raise TypeError("IMM.preprocess expects a batch dict.")
        if batch.get("layout") != "track":
            raise ValueError("IMM expects the track dataloader layout.")

        observations = []
        observation_masks = []
        last_positions = []
        future_trajectories = []
        future_masks = []
        target_agents = []
        use_as_context = []
        track_ids = []
        class_names = []
        selected_indices = []
        objects = batch.get("objects", [])

        for object_index, obj in enumerate(objects):
            if not bool(obj.get("use_as_past", True)):
                continue
            observation = self._object_observation(obj)
            if observation is None:
                continue
            obs_traj, obs_mask, last_position = observation
            future_traj, future_mask = self._object_future(obj)

            observations.append(obs_traj)
            observation_masks.append(obs_mask)
            last_positions.append(last_position)
            future_trajectories.append(future_traj)
            future_masks.append(future_mask)
            target_agents.append(bool(obj.get("target_agent", True)))
            use_as_context.append(bool(obj.get("use_as_context", True)))
            track_ids.append(obj.get("track_id"))
            class_names.append(obj.get("agent_class"))
            selected_indices.append(object_index)

        model_input = {
            "obs_traj": self._stack_or_empty(
                observations, self.obs_len, self.input_dim
            ),
            "obs_mask": self._stack_or_empty(
                observation_masks, self.obs_len, dtype=torch.bool
            ),
            "last_position": self._stack_or_empty(last_positions, self.input_dim),
            "target_agent": torch.tensor(target_agents, dtype=torch.bool),
            "use_as_context": torch.tensor(use_as_context, dtype=torch.bool),
            "pred_len": self.pred_len,
        }
        future_traj = self._stack_or_empty(
            future_trajectories, self.pred_len, self.input_dim
        )
        future_mask = self._stack_or_empty(
            future_masks, self.pred_len, dtype=torch.bool
        )
        model_output = {
            "target": future_traj,
            "mask": future_mask,
            "future_traj": future_traj,
            "future_mask": future_mask,
            "last_position": model_input["last_position"],
            "target_agent": model_input["target_agent"],
        }

        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = model_output
        model_batch["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "ego_states": batch.get("ego_states", []),
            "track_ids": track_ids,
            "class_names": class_names,
            "selected_indices": selected_indices,
            "num_objects": len(objects),
        }
        return model_batch

    def forward(self, inputs):
        """Run IMM filtering and return fused future Gaussian predictions."""
        obs_traj = inputs["obs_traj"]
        obs_mask = inputs.get("obs_mask")
        if obs_traj.dim() != 3 or obs_traj.size(-1) != self.input_dim:
            raise ValueError("obs_traj must have shape [B, T, 2].")
        if not obs_traj.is_floating_point():
            raise TypeError("IMM requires floating-point trajectories.")
        if obs_mask is None:
            obs_mask = torch.ones(
                obs_traj.shape[:-1], dtype=torch.bool, device=obs_traj.device
            )
        elif obs_mask.shape != obs_traj.shape[:-1]:
            raise ValueError("obs_mask must have shape [B, T].")
        obs_mask = obs_mask.to(device=obs_traj.device, dtype=torch.bool)

        observations, valid_mask = self._compact_observations(obs_traj, obs_mask)
        if (valid_mask.sum(dim=-1) < self.minimum_observations).any():
            raise ValueError("Every IMM trajectory must contain at least three points.")
        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len < 1:
            raise ValueError("pred_len must be at least 1.")

        process_noises, measurement_noise, initial_covariance = self._covariances(
            obs_traj
        )
        component_means = self._initialize_component_means(observations[:, :3])
        component_covariances = initial_covariance.expand(
            obs_traj.size(0), self.num_modes, -1, -1
        ).clone()
        mode_probabilities = self._initial_mode_probabilities.to(obs_traj).expand(
            obs_traj.size(0), -1
        ).clone()

        for timestep in range(3, observations.size(1)):
            active = valid_mask[:, timestep]
            if not active.any():
                break
            predicted_means, predicted_covariances, predicted_probabilities = (
                self._interact_and_predict(
                    component_means,
                    component_covariances,
                    mode_probabilities,
                    process_noises,
                )
            )
            corrected_means, corrected_covariances, log_likelihoods = (
                self._update_components(
                    predicted_means,
                    predicted_covariances,
                    observations[:, timestep],
                    measurement_noise,
                )
            )
            corrected_probabilities = self._posterior_mode_probabilities(
                predicted_probabilities, log_likelihoods
            )
            component_means = torch.where(
                active[:, None, None], corrected_means, component_means
            )
            component_covariances = torch.where(
                active[:, None, None, None],
                corrected_covariances,
                component_covariances,
            )
            mode_probabilities = torch.where(
                active[:, None], corrected_probabilities, mode_probabilities
            )

        future_means = []
        future_covariances = []
        future_probabilities = []
        for _ in range(pred_len):
            component_means, component_covariances, mode_probabilities = (
                self._interact_and_predict(
                    component_means,
                    component_covariances,
                    mode_probabilities,
                    process_noises,
                )
            )
            fused_mean, fused_covariance = self._fuse_states(
                component_means, component_covariances, mode_probabilities
            )
            future_means.append(fused_mean[:, :2])
            future_covariances.append(fused_covariance[:, :2, :2])
            future_probabilities.append(mode_probabilities)

        return {
            "pred_traj": torch.stack(future_means, dim=1),
            "covariance": torch.stack(future_covariances, dim=1),
            "mode_probabilities": torch.stack(future_probabilities, dim=1),
        }

    def postprocess(self, raw_output, model_input):
        """Return absolute Gaussian predictions unchanged."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict from one observed trajectory or a trajectory collection."""
        trajectories = self._normalize_prediction_samples(samples)
        observations = []
        masks = []
        for trajectory in trajectories:
            obs_traj, obs_mask, _ = self._prepare_observation(trajectory)
            observations.append(obs_traj)
            masks.append(obs_mask)

        inputs = {
            "obs_traj": torch.stack(observations).to(self._device_anchor.device),
            "obs_mask": torch.stack(masks).to(self._device_anchor.device),
            "pred_len": self.pred_len,
        }
        output = self.postprocess(self.forward(inputs), inputs)
        trajectories = output["pred_traj"].unsqueeze(-3)
        return {
            "trajectories": trajectories,
            "probabilities": torch.ones(
                trajectories.shape[:-2],
                device=trajectories.device,
                dtype=trajectories.dtype,
            ),
            "covariances": output["covariance"].unsqueeze(-4),
        }

    def _interact_and_predict(
        self, means, covariances, probabilities, process_noises
    ):
        mixed_means, mixed_covariances, predicted_probabilities = self._mix_states(
            means, covariances, probabilities
        )
        predicted_means = []
        predicted_covariances = []
        transitions = (
            self._transition_cv,
            self._transition_ca,
            self._transition_ctrv,
        )
        for mode_index, transition in enumerate(transitions):
            mode_input_mean = mixed_means[:, mode_index]
            if mode_index == 1:
                mode_input_mean = mode_input_mean.clone()
                mode_input_mean[:, 2] = mode_input_mean[:, 2].clamp_min(0.0)
                mode_input_mean[:, 4] = torch.maximum(
                    mode_input_mean[:, 4], -mode_input_mean[:, 2]
                )
            mode_mean, mode_covariance = self._ukf.predict(
                mode_input_mean,
                mixed_covariances[:, mode_index],
                transition,
                process_noises[mode_index],
            )
            predicted_means.append(mode_mean)
            predicted_covariances.append(mode_covariance)
        return (
            torch.stack(predicted_means, dim=1),
            torch.stack(predicted_covariances, dim=1),
            predicted_probabilities,
        )

    def _mix_states(self, means, covariances, probabilities):
        transition = self._transition_matrix.to(means)
        predicted_probabilities = probabilities @ transition
        safe_probabilities = predicted_probabilities.clamp_min(self.probability_floor)
        mixing_weights = (
            probabilities.unsqueeze(-1) * transition.unsqueeze(0)
        ) / safe_probabilities.unsqueeze(1)
        mixing_weights = mixing_weights / mixing_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(self.probability_floor)

        mixed_means = torch.einsum("bij,bid->bjd", mixing_weights, means)
        headings = means[..., 3]
        mixed_means[..., 3] = torch.atan2(
            torch.einsum("bij,bi->bj", mixing_weights, torch.sin(headings)),
            torch.einsum("bij,bi->bj", mixing_weights, torch.cos(headings)),
        )
        residuals = means.unsqueeze(2) - mixed_means.unsqueeze(1)
        residuals[..., 3] = self._ukf.wrap_angle(residuals[..., 3])
        expanded_covariances = covariances.unsqueeze(2).expand(
            -1, -1, self.num_modes, -1, -1
        )
        mixed_covariances = torch.einsum(
            "bij,bijxy->bjxy",
            mixing_weights,
            expanded_covariances
            + residuals.unsqueeze(-1) @ residuals.unsqueeze(-2),
        )
        return (
            mixed_means,
            self._ukf.symmetrize(mixed_covariances),
            predicted_probabilities / predicted_probabilities.sum(
                dim=-1, keepdim=True
            ).clamp_min(self.probability_floor),
        )

    def _update_components(
        self, means, covariances, observation, measurement_noise
    ):
        corrected_means = []
        corrected_covariances = []
        log_likelihoods = []
        for mode_index in range(self.num_modes):
            mean, covariance, log_likelihood = self._ukf.update_position(
                means[:, mode_index],
                covariances[:, mode_index],
                observation,
                measurement_noise,
                return_log_likelihood=True,
            )
            corrected_means.append(mean)
            corrected_covariances.append(covariance)
            log_likelihoods.append(log_likelihood)
        return (
            torch.stack(corrected_means, dim=1),
            torch.stack(corrected_covariances, dim=1),
            torch.stack(log_likelihoods, dim=1),
        )

    def _posterior_mode_probabilities(self, predicted_probabilities, log_likelihoods):
        log_prior = torch.log(
            predicted_probabilities.clamp_min(self.probability_floor)
        )
        return torch.softmax(log_prior + log_likelihoods, dim=-1)

    def _fuse_states(self, means, covariances, probabilities):
        fused_mean = torch.einsum("bi,bid->bd", probabilities, means)
        headings = means[..., 3]
        fused_mean[..., 3] = torch.atan2(
            torch.einsum("bi,bi->b", probabilities, torch.sin(headings)),
            torch.einsum("bi,bi->b", probabilities, torch.cos(headings)),
        )
        residuals = means - fused_mean.unsqueeze(1)
        residuals[..., 3] = self._ukf.wrap_angle(residuals[..., 3])
        fused_covariance = torch.einsum(
            "bi,bijx->bjx",
            probabilities,
            covariances + residuals.unsqueeze(-1) @ residuals.unsqueeze(-2),
        )
        return fused_mean, self._ukf.symmetrize(fused_covariance)

    def _initialize_component_means(self, observations):
        first_displacement = observations[:, 1] - observations[:, 0]
        final_displacement = observations[:, 2] - observations[:, 1]
        first_chord = torch.linalg.vector_norm(first_displacement, dim=-1)
        final_chord = torch.linalg.vector_norm(final_displacement, dim=-1)
        first_valid = first_chord > self.speed_epsilon
        final_valid = final_chord > self.speed_epsilon
        first_heading = torch.atan2(first_displacement[:, 1], first_displacement[:, 0])
        final_heading = torch.atan2(final_displacement[:, 1], final_displacement[:, 0])
        both_valid = first_valid & final_valid
        yaw_rate = torch.where(
            both_valid,
            self._ukf.wrap_angle(final_heading - first_heading),
            torch.zeros_like(final_heading),
        )

        heading = torch.zeros_like(final_heading)
        heading = torch.where(first_valid, first_heading, heading)
        heading = torch.where(final_valid, final_heading, heading)
        heading = torch.where(
            both_valid,
            self._ukf.wrap_angle(final_heading + 0.5 * yaw_rate),
            heading,
        )
        first_speed = self._arc_speed(first_chord, yaw_rate, first_valid)
        final_speed = self._arc_speed(final_chord, yaw_rate, final_valid)
        acceleration = torch.where(
            both_valid, final_speed - first_speed, torch.zeros_like(final_speed)
        )

        zeros = torch.zeros_like(final_speed)
        position_x = observations[:, 2, 0]
        position_y = observations[:, 2, 1]
        cv = torch.stack([
            position_x, position_y, final_speed, heading, zeros, zeros
        ], dim=-1)
        ca = torch.stack([
            position_x, position_y, final_speed, heading, acceleration, zeros
        ], dim=-1)
        ctrv = torch.stack([
            position_x, position_y, final_speed, heading, zeros, yaw_rate
        ], dim=-1)
        return torch.stack([cv, ca, ctrv], dim=1)

    def _arc_speed(self, chord, yaw_rate, valid):
        turning = valid & (yaw_rate.abs() >= self.turn_rate_epsilon)
        denominator = torch.where(
            turning,
            2.0 * torch.sin(0.5 * yaw_rate),
            torch.ones_like(yaw_rate),
        )
        arc_speed = chord * yaw_rate / denominator
        speed = torch.where(turning, arc_speed, chord)
        return torch.where(valid, speed, torch.zeros_like(speed))

    def _transition_cv(self, sigma_points):
        x, y, speed, heading, _, _ = sigma_points.unbind(dim=-1)
        zeros = torch.zeros_like(speed)
        return torch.stack([
            x + speed * torch.cos(heading),
            y + speed * torch.sin(heading),
            speed,
            heading,
            zeros,
            zeros,
        ], dim=-1)

    def _transition_ca(self, sigma_points):
        x, y, speed, heading, acceleration, _ = sigma_points.unbind(dim=-1)
        distance = speed + 0.5 * acceleration
        next_speed = speed + acceleration
        zeros = torch.zeros_like(speed)
        return torch.stack([
            x + distance * torch.cos(heading),
            y + distance * torch.sin(heading),
            next_speed,
            heading,
            acceleration,
            zeros,
        ], dim=-1)

    def _transition_ctrv(self, sigma_points):
        x, y, speed, heading, _, yaw_rate = sigma_points.unbind(dim=-1)
        turning = yaw_rate.abs() >= self.turn_rate_epsilon
        safe_rate = torch.where(turning, yaw_rate, torch.ones_like(yaw_rate))
        next_heading = heading + yaw_rate
        curved_x = x + speed / safe_rate * (
            torch.sin(next_heading) - torch.sin(heading)
        )
        curved_y = y + speed / safe_rate * (
            -torch.cos(next_heading) + torch.cos(heading)
        )
        straight_x = x + speed * torch.cos(heading)
        straight_y = y + speed * torch.sin(heading)
        return torch.stack([
            torch.where(turning, curved_x, straight_x),
            torch.where(turning, curved_y, straight_y),
            speed,
            self._ukf.wrap_angle(next_heading),
            torch.zeros_like(speed),
            yaw_rate,
        ], dim=-1)

    def _covariances(self, reference):
        process_noises = []
        for position, speed, heading, acceleration, yaw_rate in self.process_stds:
            process_noises.append(torch.diag(reference.new_tensor([
                position ** 2,
                position ** 2,
                speed ** 2,
                heading ** 2,
                acceleration ** 2,
                yaw_rate ** 2,
            ])))
        measurement_noise = torch.eye(
            2, device=reference.device, dtype=reference.dtype
        ) * self.measurement_position_std ** 2
        position, speed, heading, acceleration, yaw_rate = self.initial_stds
        initial_covariance = torch.diag(reference.new_tensor([
            position ** 2,
            position ** 2,
            speed ** 2,
            heading ** 2,
            acceleration ** 2,
            yaw_rate ** 2,
        ]))
        return torch.stack(process_noises), measurement_noise, initial_covariance

    @staticmethod
    def _compact_observations(obs_traj, obs_mask):
        time_indices = torch.arange(obs_traj.size(1), device=obs_traj.device)
        time_indices = time_indices.unsqueeze(0).expand_as(obs_mask)
        ordered_indices = torch.where(
            obs_mask,
            time_indices,
            torch.full_like(time_indices, obs_traj.size(1)),
        ).sort(dim=-1).values
        gather_indices = ordered_indices.clamp_max(obs_traj.size(1) - 1)
        observations = obs_traj.gather(
            1, gather_indices.unsqueeze(-1).expand(-1, -1, obs_traj.size(-1))
        )
        counts = obs_mask.sum(dim=-1)
        compact_mask = time_indices < counts.unsqueeze(-1)
        return observations, compact_mask

    def _object_observation(self, obj):
        past = torch.as_tensor(obj.get("past_traj", []), dtype=torch.float32)
        if past.numel() == 0:
            past = torch.empty(0, self.input_dim, dtype=torch.float32)
        current_state = obj.get("current_state")
        if current_state is not None:
            current = torch.as_tensor(current_state["center"], dtype=torch.float32)
            past = torch.cat([past, current.unsqueeze(0)], dim=0)
        if (
            past.dim() != 2
            or past.size(-1) != self.input_dim
            or past.size(0) < self.minimum_observations
        ):
            return None
        return self._prepare_observation(past)

    def _prepare_observation(self, trajectory):
        trajectory = trajectory[-self.obs_len:]
        obs_traj = torch.zeros(
            self.obs_len,
            self.input_dim,
            dtype=trajectory.dtype,
            device=trajectory.device,
        )
        obs_mask = torch.zeros(
            self.obs_len, dtype=torch.bool, device=trajectory.device
        )
        obs_traj[-trajectory.size(0):] = trajectory
        obs_mask[-trajectory.size(0):] = True
        return obs_traj, obs_mask, trajectory[-1]

    def _object_future(self, obj):
        future = torch.as_tensor(obj.get("future_traj", []), dtype=torch.float32)
        if future.numel() == 0:
            future = torch.empty(0, self.input_dim, dtype=torch.float32)
        if future.dim() != 2 or future.size(-1) != self.input_dim:
            raise ValueError("Future trajectory must have shape [T, 2].")

        future = future[:self.pred_len]
        future_traj = torch.zeros(self.pred_len, self.input_dim, dtype=torch.float32)
        future_mask = torch.zeros(self.pred_len, dtype=torch.bool)
        if future.size(0):
            future_traj[:future.size(0)] = future
            future_mask[:future.size(0)] = True
        return future_traj, future_mask

    def _normalize_prediction_samples(self, samples):
        if isinstance(samples, torch.Tensor):
            dense = samples
        else:
            try:
                dense = torch.as_tensor(samples, dtype=torch.float32)
            except (TypeError, ValueError):
                dense = None

        if dense is None:
            if not isinstance(samples, (list, tuple)):
                raise TypeError("Expected one [T, 2] trajectory or a collection.")
            trajectories = [torch.as_tensor(item, dtype=torch.float32) for item in samples]
        elif dense.dim() == 2:
            trajectories = [dense]
        elif dense.dim() == 3:
            trajectories = list(dense)
        else:
            raise ValueError("Expected one [T, 2] trajectory or a collection.")

        if not trajectories:
            raise ValueError("Prediction received no trajectories.")
        for trajectory in trajectories:
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError("Each IMM trajectory must have shape [T, 2].")
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError("Each IMM trajectory must contain at least three points.")
            if not trajectory.is_floating_point():
                raise TypeError("IMM requires floating-point trajectories.")
        return trajectories

    @staticmethod
    def _stack_or_empty(values, *shape, dtype=torch.float32):
        return torch.stack(values) if values else torch.empty(0, *shape, dtype=dtype)
