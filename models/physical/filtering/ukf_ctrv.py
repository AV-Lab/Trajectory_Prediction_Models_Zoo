#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from models.base_model import BaseModel
from models.physical.filtering.ukf_core import UKFCore


class UKFCTRV(BaseModel):
    """Unscented Kalman filter with constant turn rate and velocity.

    The state is ``[x, y, speed, heading, yaw_rate]`` and one trajectory
    sample is treated as one time unit. The nonlinear CTRV transition follows
    a circular arc when the yaw rate is significant and reduces explicitly to
    straight constant-velocity motion below ``turn_rate_epsilon``.

    Process noise is an additive diagonal state-noise approximation. The model
    filters observed 2D positions and returns a single Gaussian future mode;
    it is an independent predictor and does not include IMM state conversion.
    """

    minimum_observations = 3
    state_dim = 5

    def __init__(
        self,
        obs_len,
        pred_len,
        alpha,
        beta,
        kappa,
        process_position_std,
        process_speed_std,
        process_heading_std,
        process_yaw_rate_std,
        measurement_position_std,
        initial_position_std,
        initial_speed_std,
        initial_heading_std,
        initial_yaw_rate_std,
        turn_rate_epsilon,
        speed_epsilon,
        input_dim,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)
        self.process_position_std = float(process_position_std)
        self.process_speed_std = float(process_speed_std)
        self.process_heading_std = float(process_heading_std)
        self.process_yaw_rate_std = float(process_yaw_rate_std)
        self.measurement_position_std = float(measurement_position_std)
        self.initial_position_std = float(initial_position_std)
        self.initial_speed_std = float(initial_speed_std)
        self.initial_heading_std = float(initial_heading_std)
        self.initial_yaw_rate_std = float(initial_yaw_rate_std)
        self.turn_rate_epsilon = float(turn_rate_epsilon)
        self.speed_epsilon = float(speed_epsilon)

        self._validate_parameters()

        self._ukf = UKFCore(
            state_dim=self.state_dim,
            angle_index=3,
            alpha=self.alpha,
            beta=self.beta,
            kappa=self.kappa,
        )
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def _validate_parameters(self):
        """Validate configured UKF-CTRV parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.obs_len < self.minimum_observations:
            raise ValueError("UKFCTRV requires obs_len >= 3.")
        if self.pred_len < 1:
            raise ValueError("UKFCTRV requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError("UKFCTRV currently supports 2D positions only.")
        if self.alpha <= 0.0 or self.beta < 0.0:
            raise ValueError("alpha must be positive and beta must be nonnegative.")
        if self.alpha ** 2 * (self.state_dim + self.kappa) <= 0.0:
            raise ValueError("UKF scaling requires state_dim + kappa > 0.")
        noise_stds = (
            self.process_position_std,
            self.process_speed_std,
            self.process_heading_std,
            self.process_yaw_rate_std,
            self.initial_position_std,
            self.initial_speed_std,
            self.initial_heading_std,
            self.initial_yaw_rate_std,
        )
        if min(noise_stds) < 0.0:
            raise ValueError("Process and initial-state standard deviations must be nonnegative.")
        if self.measurement_position_std <= 0.0:
            raise ValueError("measurement_position_std must be positive.")
        if self.turn_rate_epsilon <= 0.0 or self.speed_epsilon <= 0.0:
            raise ValueError("Motion thresholds must be positive.")

    def preprocess(self, batch):
        """Convert a raw track-layout batch into filter inputs and targets."""
        if not isinstance(batch, dict):
            raise TypeError("UKFCTRV.preprocess expects a batch dict.")
        if batch.get("layout") != "track":
            raise ValueError("UKFCTRV expects the track dataloader layout.")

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
        """Filter observed positions and propagate the future CTRV state."""
        obs_traj = inputs["obs_traj"]
        obs_mask = inputs.get("obs_mask")
        if obs_traj.dim() != 3 or obs_traj.size(-1) != self.input_dim:
            raise ValueError("obs_traj must have shape [B, T, 2].")
        if not obs_traj.is_floating_point():
            raise TypeError("UKFCTRV requires floating-point trajectories.")
        if obs_mask is None:
            obs_mask = torch.ones(
                obs_traj.shape[:-1], dtype=torch.bool, device=obs_traj.device
            )
        elif obs_mask.shape != obs_traj.shape[:-1]:
            raise ValueError("obs_mask must have shape [B, T].")
        obs_mask = obs_mask.to(device=obs_traj.device, dtype=torch.bool)

        observations, valid_mask = self._compact_observations(obs_traj, obs_mask)
        if (valid_mask.sum(dim=-1) < self.minimum_observations).any():
            raise ValueError("Every UKFCTRV trajectory must contain at least three points.")

        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len < 1:
            raise ValueError("pred_len must be at least 1.")

        process_noise, measurement_noise, initial_covariance = self._covariances(
            obs_traj
        )
        state_mean = self._initialize_state(observations[:, :3])
        state_covariance = initial_covariance.expand(
            obs_traj.size(0), -1, -1
        ).clone()

        for timestep in range(3, observations.size(1)):
            active = valid_mask[:, timestep]
            if not active.any():
                break
            predicted_mean, predicted_covariance = self._predict_state(
                state_mean, state_covariance, process_noise
            )
            corrected_mean, corrected_covariance = self._correct_state(
                predicted_mean,
                predicted_covariance,
                observations[:, timestep],
                measurement_noise,
            )
            state_mean = torch.where(active.unsqueeze(-1), corrected_mean, state_mean)
            state_covariance = torch.where(
                active[:, None, None], corrected_covariance, state_covariance
            )

        future_means = []
        future_covariances = []
        for _ in range(pred_len):
            state_mean, state_covariance = self._predict_state(
                state_mean, state_covariance, process_noise
            )
            future_means.append(state_mean[:, :2])
            future_covariances.append(state_covariance[:, :2, :2])

        return {
            "pred_traj": torch.stack(future_means, dim=1),
            "covariance": torch.stack(future_covariances, dim=1),
            "mode_probabilities": None,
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

    def _initialize_state(self, observations):
        first_displacement = observations[:, 1] - observations[:, 0]
        final_displacement = observations[:, 2] - observations[:, 1]
        first_speed = torch.linalg.vector_norm(first_displacement, dim=-1)
        final_chord = torch.linalg.vector_norm(final_displacement, dim=-1)
        first_valid = first_speed > self.speed_epsilon
        final_valid = final_chord > self.speed_epsilon

        first_heading = torch.atan2(first_displacement[:, 1], first_displacement[:, 0])
        final_heading = torch.atan2(final_displacement[:, 1], final_displacement[:, 0])
        both_valid = first_valid & final_valid
        yaw_rate = torch.where(
            both_valid,
            self._wrap_angle(final_heading - first_heading),
            torch.zeros_like(final_heading),
        )

        heading = torch.zeros_like(final_heading)
        heading = torch.where(first_valid, first_heading, heading)
        heading = torch.where(final_valid, final_heading, heading)
        heading = torch.where(
            both_valid,
            self._wrap_angle(final_heading + 0.5 * yaw_rate),
            heading,
        )

        turning = final_valid & (yaw_rate.abs() >= self.turn_rate_epsilon)
        half_rate = 0.5 * yaw_rate
        safe_denominator = torch.where(
            turning,
            2.0 * torch.sin(half_rate),
            torch.ones_like(yaw_rate),
        )
        arc_speed = final_chord * yaw_rate / safe_denominator
        speed = torch.where(turning, arc_speed, final_chord)
        speed = torch.where(final_valid, speed, torch.zeros_like(speed))

        return torch.stack([
            observations[:, 2, 0],
            observations[:, 2, 1],
            speed,
            self._wrap_angle(heading),
            yaw_rate,
        ], dim=-1)

    def _predict_state(self, state_mean, state_covariance, process_noise):
        return self._ukf.predict(
            state_mean,
            state_covariance,
            self._transition_sigma_points,
            process_noise,
        )

    def _correct_state(
        self, predicted_mean, predicted_covariance, observation, measurement_noise
    ):
        return self._ukf.update_position(
            predicted_mean,
            predicted_covariance,
            observation,
            measurement_noise,
        )

    def _transition_sigma_points(self, sigma_points):
        x, y, speed, heading, yaw_rate = sigma_points.unbind(dim=-1)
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
            self._wrap_angle(next_heading),
            yaw_rate,
        ], dim=-1)

    @staticmethod
    def _wrap_angle(angle):
        return UKFCore.wrap_angle(angle)

    def _covariances(self, reference):
        process_noise = torch.diag(reference.new_tensor([
            self.process_position_std ** 2,
            self.process_position_std ** 2,
            self.process_speed_std ** 2,
            self.process_heading_std ** 2,
            self.process_yaw_rate_std ** 2,
        ]))
        measurement_noise = torch.eye(
            2, device=reference.device, dtype=reference.dtype
        ) * self.measurement_position_std ** 2
        initial_covariance = torch.diag(reference.new_tensor([
            self.initial_position_std ** 2,
            self.initial_position_std ** 2,
            self.initial_speed_std ** 2,
            self.initial_heading_std ** 2,
            self.initial_yaw_rate_std ** 2,
        ]))
        return process_noise, measurement_noise, initial_covariance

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
                raise ValueError("Each UKFCTRV trajectory must have shape [T, 2].")
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError("Each UKFCTRV trajectory must contain at least three points.")
            if not trajectory.is_floating_point():
                raise TypeError("UKFCTRV requires floating-point trajectories.")
        return trajectories

    @staticmethod
    def _stack_or_empty(values, *shape, dtype=torch.float32):
        return torch.stack(values) if values else torch.empty(0, *shape, dtype=dtype)
