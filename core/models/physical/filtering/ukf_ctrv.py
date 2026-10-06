#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from core.models.base_model import BaseModel
from core.models.physical.filtering.ukf import UKFCore


class UKFCTRV(BaseModel):
    """Filter 2D positions with an unscented CTRV state model.

    The state is ``[x, y, speed, heading, yaw_rate]``. Three observations
    initialize the nonlinear state, later observations correct it, and future
    positions are propagated without measurements.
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
        self._ukf = UKFCore(self.state_dim, 3, self.alpha, self.beta, self.kappa)
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def _validate_parameters(self):
        """Validate configured UKF-CTRV parameters."""
        if self.obs_len < 3:
            raise ValueError("UKFCTRV requires obs_len >= 3.")
        if self.pred_len < 1:
            raise ValueError("UKFCTRV requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError("UKFCTRV requires input_dim = 2.")
        if self.alpha <= 0.0 or self.beta < 0.0:
            raise ValueError("alpha must be positive and beta must be nonnegative.")
        if self.alpha**2 * (self.state_dim + self.kappa) <= 0.0:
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
            raise ValueError(
                "Process and initial-state standard deviations must be nonnegative."
            )
        if self.measurement_position_std <= 0.0:
            raise ValueError("measurement_position_std must be positive.")
        if self.turn_rate_epsilon <= 0.0 or self.speed_epsilon <= 0.0:
            raise ValueError("Motion thresholds must be positive.")

    def prepare_batch(self, samples):
        """Convert a canonical sample or trajectory input to track layout.

        Args:
            samples: Canonical sample, trajectory ``[T,2]``, or collection.

        Returns:
            dict: Raw track-layout batch.
        """
        if isinstance(samples, dict):
            objects = [obj for obj in samples["objects"] if obj["use_as_past"]]
            if not objects:
                raise ValueError("The dataset sample contains no usable track objects.")
            return {"layout": "track", "objects": objects}
        if torch.is_tensor(samples):
            if samples.dim() == 2:
                trajectories = [samples]
            elif samples.dim() == 3:
                trajectories = list(samples)
            else:
                raise ValueError("Trajectory tensors must have shape [T,2] or [N,T,2].")
        elif isinstance(samples, (list, tuple)):
            if not samples:
                raise ValueError("Prediction received no trajectories.")
            first = torch.as_tensor(samples[0])
            if first.dim() == 1:
                trajectories = [samples]
            elif first.dim() == 2:
                trajectories = list(samples)
            else:
                raise ValueError("Expected one [T,2] trajectory or a collection.")
        else:
            raise TypeError("UKFCTRV expects a canonical sample or trajectories.")
        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
            if trajectory.dim() != 2:
                raise ValueError("Each trajectory must have shape [T,2].")
            objects.append({"track_id": None, "past_traj": trajectory.tolist()})
        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Collect and left-align variable-length observation histories.

        Args:
            batch (dict): Raw track-layout batch.

        Returns:
            dict: Observations, validity mask, and aligned track IDs.
        """
        if batch["layout"] != "track":
            raise ValueError("UKFCTRV expects track layout.")
        trajectories, track_ids = [], []
        for obj in batch["objects"]:
            points = list(obj.get("past_traj") or [])
            current = (obj.get("current_state") or {}).get("center")
            if current is not None:
                points.append(current)
            trajectory = torch.as_tensor(points[-self.obs_len :], dtype=torch.float32)
            if trajectory.dim() != 2 or trajectory.size(-1) != 2:
                raise ValueError("UKFCTRV observations must have shape [T,2].")
            if len(trajectory) < 3:
                raise ValueError("UKFCTRV requires at least three positions per track.")
            trajectories.append(trajectory)
            track_ids.append(obj.get("track_id"))
        if not trajectories:
            raise ValueError("UKFCTRV received no track objects.")
        maximum_length = max(map(len, trajectories))
        observations = torch.zeros(len(trajectories), maximum_length, 2)
        observation_mask = torch.zeros(
            len(trajectories), maximum_length, dtype=torch.bool
        )
        for index, trajectory in enumerate(trajectories):
            observations[index, : len(trajectory)] = trajectory
            observation_mask[index, : len(trajectory)] = True
        return {
            "observations": observations,
            "observation_mask": observation_mask,
            "track_ids": track_ids,
        }

    def forward(self, inputs):
        """Filter observations and propagate the future Gaussian state.

        Args:
            inputs (dict): Left-aligned observations and validity mask.

        Returns:
            dict: Absolute future positions and position covariances.
        """
        observations = inputs["observations"]
        observation_mask = inputs["observation_mask"]
        process_noise, measurement_noise, initial_covariance = self._covariances(
            observations
        )
        state_mean = self._initialize_state(observations[:, :3])
        state_covariance = initial_covariance.expand(len(observations), -1, -1).clone()
        for timestep in range(3, observations.size(1)):
            active = observation_mask[:, timestep]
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
            state_mean = torch.where(active[:, None], corrected_mean, state_mean)
            state_covariance = torch.where(
                active[:, None, None], corrected_covariance, state_covariance
            )
        positions, covariances = [], []
        for _ in range(self.pred_len):
            state_mean, state_covariance = self._predict_state(
                state_mean, state_covariance, process_noise
            )
            positions.append(state_mean[:, :2])
            covariances.append(state_covariance[:, :2, :2])
        return {
            "trajectories": torch.stack(positions, 1),
            "covariances": torch.stack(covariances, 1),
        }

    def postprocess(self, raw_output, model_input):
        """Return absolute Gaussian predictions unchanged."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict one Gaussian future per input track.

        Args:
            samples: Canonical sample, trajectory ``[T,2]``, or collection.

        Returns:
            dict: Trajectories, covariances, no probabilities, and track IDs.
        """
        prepared = self.preprocess(self.prepare_batch(samples))
        device = self._device_anchor.device
        model_input = {
            "observations": prepared["observations"].to(device),
            "observation_mask": prepared["observation_mask"].to(device),
        }
        prediction = self.postprocess(self.forward(model_input), model_input)
        return {
            "trajectories": prediction["trajectories"].unsqueeze(1),
            "probabilities": None,
            "covariances": prediction["covariances"].unsqueeze(1),
            "track_ids": prepared["track_ids"],
        }

    def _initialize_state(self, observations):
        """Initialize ``[x,y,speed,heading,yaw_rate]`` from three points."""
        first_delta = observations[:, 1] - observations[:, 0]
        final_delta = observations[:, 2] - observations[:, 1]
        first_speed = torch.linalg.vector_norm(first_delta, dim=-1)
        final_chord = torch.linalg.vector_norm(final_delta, dim=-1)
        first_valid = first_speed > self.speed_epsilon
        final_valid = final_chord > self.speed_epsilon
        first_heading = torch.atan2(first_delta[:, 1], first_delta[:, 0])
        final_heading = torch.atan2(final_delta[:, 1], final_delta[:, 0])
        both_valid = first_valid & final_valid
        yaw_rate = torch.where(
            both_valid,
            self._wrap_angle(final_heading - first_heading),
            torch.zeros_like(final_heading),
        )
        heading = torch.where(
            first_valid, first_heading, torch.zeros_like(final_heading)
        )
        heading = torch.where(final_valid, final_heading, heading)
        heading = torch.where(
            both_valid, self._wrap_angle(final_heading + 0.5 * yaw_rate), heading
        )
        turning = final_valid & (yaw_rate.abs() >= self.turn_rate_epsilon)
        denominator = torch.where(
            turning, 2.0 * torch.sin(0.5 * yaw_rate), torch.ones_like(yaw_rate)
        )
        arc_speed = final_chord * yaw_rate / denominator
        speed = torch.where(turning, arc_speed, final_chord)
        speed = torch.where(final_valid, speed, torch.zeros_like(speed))
        return torch.stack(
            (
                observations[:, 2, 0],
                observations[:, 2, 1],
                speed,
                self._wrap_angle(heading),
                yaw_rate,
            ),
            dim=-1,
        )

    def _predict_state(self, mean, covariance, process_noise):
        """Apply one unscented CTRV prediction step."""
        return self._ukf.predict(
            mean, covariance, self._transition_sigma_points, process_noise
        )

    def _correct_state(self, mean, covariance, observation, measurement_noise):
        """Correct the predicted state with a 2D position measurement."""
        return self._ukf.update_position(
            mean, covariance, observation, measurement_noise
        )

    def _transition_sigma_points(self, sigma_points):
        """Propagate sigma points through one CTRV transition."""
        x, y, speed, heading, yaw_rate = sigma_points.unbind(-1)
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
        return torch.stack(
            (
                torch.where(turning, curved_x, straight_x),
                torch.where(turning, curved_y, straight_y),
                speed,
                self._wrap_angle(next_heading),
                yaw_rate,
            ),
            dim=-1,
        )

    @staticmethod
    def _wrap_angle(angle):
        """Wrap angles to ``[-pi, pi)``."""
        return UKFCore.wrap_angle(angle)

    def _covariances(self, reference):
        """Construct process, measurement, and initial covariances."""
        process = torch.diag(
            reference.new_tensor(
                [
                    self.process_position_std**2,
                    self.process_position_std**2,
                    self.process_speed_std**2,
                    self.process_heading_std**2,
                    self.process_yaw_rate_std**2,
                ]
            )
        )
        measurement = torch.eye(2, device=reference.device, dtype=reference.dtype)
        measurement = measurement * self.measurement_position_std**2
        initial = torch.diag(
            reference.new_tensor(
                [
                    self.initial_position_std**2,
                    self.initial_position_std**2,
                    self.initial_speed_std**2,
                    self.initial_heading_std**2,
                    self.initial_yaw_rate_std**2,
                ]
            )
        )
        return process, measurement, initial
