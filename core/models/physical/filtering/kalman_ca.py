#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from core.models.base_model import BaseModel


class KalmanCA(BaseModel):
    """Filter observed 2D positions with a constant-acceleration state model."""

    minimum_observations = 3

    def __init__(
        self,
        obs_len,
        pred_len,
        process_noise_std,
        measurement_noise_std,
        initial_position_std,
        initial_velocity_std,
        initial_acceleration_std,
        input_dim,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.process_noise_std = float(process_noise_std)
        self.measurement_noise_std = float(measurement_noise_std)
        self.initial_position_std = float(initial_position_std)
        self.initial_velocity_std = float(initial_velocity_std)
        self.initial_acceleration_std = float(initial_acceleration_std)

        self._validate_parameters()
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self.register_buffer(
            "_transition",
            torch.tensor([
                [1.0, 0.0, 1.0, 0.0, 0.5, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 0.5],
                [0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]),
            persistent=False,
        )
        self.register_buffer(
            "_measurement",
            torch.tensor([
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ]),
            persistent=False,
        )
        self.register_buffer(
            "_process_noise_base",
            torch.tensor([
                [1.0 / 36.0, 0.0, 1.0 / 12.0, 0.0, 1.0 / 6.0, 0.0],
                [0.0, 1.0 / 36.0, 0.0, 1.0 / 12.0, 0.0, 1.0 / 6.0],
                [1.0 / 12.0, 0.0, 1.0 / 4.0, 0.0, 1.0 / 2.0, 0.0],
                [0.0, 1.0 / 12.0, 0.0, 1.0 / 4.0, 0.0, 1.0 / 2.0],
                [1.0 / 6.0, 0.0, 1.0 / 2.0, 0.0, 1.0, 0.0],
                [0.0, 1.0 / 6.0, 0.0, 1.0 / 2.0, 0.0, 1.0],
            ]),
            persistent=False,
        )

    def _validate_parameters(self):
        """Validate configured Kalman-CA parameters."""
        if self.obs_len < 3:
            raise ValueError("KalmanCA requires obs_len >= 3.")
        if self.pred_len < 1:
            raise ValueError("KalmanCA requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError("KalmanCA requires input_dim = 2.")
        if self.process_noise_std < 0.0:
            raise ValueError("process_noise_std must be nonnegative.")
        if self.measurement_noise_std <= 0.0:
            raise ValueError("measurement_noise_std must be positive.")
        if min(
            self.initial_position_std,
            self.initial_velocity_std,
            self.initial_acceleration_std,
        ) < 0.0:
            raise ValueError("Initial-state standard deviations must be nonnegative.")

    def prepare_batch(self, samples):
        """Convert supported public inputs into a raw track-layout batch.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, 2]``, or a collection of observed trajectories.

        Returns:
            dict: Raw track-layout batch containing ``layout`` and ``objects``.
        """
        if isinstance(samples, dict):
            objects = [
                obj
                for obj in samples["objects"]
                if bool(obj["use_as_past"])
            ]
            if not objects:
                raise ValueError(
                    "The dataset sample contains no usable track objects."
                )
            return {"layout": "track", "objects": objects}

        if torch.is_tensor(samples):
            if samples.dim() == 2:
                trajectories = [samples]
            elif samples.dim() == 3:
                trajectories = list(samples)
            else:
                raise ValueError(
                    "Trajectory tensors must have shape [T, 2] or [N, T, 2]."
                )
        elif isinstance(samples, (list, tuple)):
            if not samples:
                raise ValueError("Prediction received no trajectories.")
            first = torch.as_tensor(samples[0])
            if first.dim() == 1:
                trajectories = [samples]
            elif first.dim() == 2:
                trajectories = list(samples)
            else:
                raise ValueError(
                    "Expected one [T, 2] trajectory or a collection of them."
                )
        else:
            raise TypeError(
                "KalmanCA prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
            if trajectory.dim() != 2:
                raise ValueError("Each trajectory must have shape [T, 2].")
            objects.append({
                "track_id": None,
                "past_traj": trajectory.tolist(),
            })
        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Collect and pad the available observation histories.

        Args:
            batch (dict): Raw track-layout batch.

        Returns:
            dict: Left-aligned observations, their validity mask, and track IDs.
        """
        if batch["layout"] != "track":
            raise ValueError("KalmanCA expects track layout.")

        trajectories = []
        track_ids = []
        for obj in batch["objects"]:
            points = list(obj.get("past_traj") or [])
            current_state = obj.get("current_state") or {}
            current = current_state.get("center")
            if current is not None:
                points.append(current)

            trajectory = torch.as_tensor(
                points[-self.obs_len:],
                dtype=torch.float32,
            )
            if trajectory.dim() != 2 or trajectory.size(-1) != 2:
                raise ValueError("KalmanCA observations must have shape [T, 2].")
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError(
                    "KalmanCA requires at least three observed positions per track."
                )
            trajectories.append(trajectory)
            track_ids.append(obj.get("track_id"))

        if not trajectories:
            raise ValueError("KalmanCA received no track objects.")

        maximum_length = max(len(trajectory) for trajectory in trajectories)
        observations = torch.zeros(
            len(trajectories), maximum_length, 2, dtype=torch.float32
        )
        observation_mask = torch.zeros(
            len(trajectories), maximum_length, dtype=torch.bool
        )
        for track_index, trajectory in enumerate(trajectories):
            length = len(trajectory)
            observations[track_index, :length] = trajectory
            observation_mask[track_index, :length] = True

        return {
            "observations": observations,
            "observation_mask": observation_mask,
            "track_ids": track_ids,
        }

    def forward(self, inputs):
        """Filter observed positions and propagate the future Gaussian state.

        Args:
            inputs (dict): Left-aligned observations and validity mask.

        Returns:
            dict: Absolute future means and latent position covariances.
        """
        observations = inputs["observations"]
        observation_mask = inputs["observation_mask"]
        transition, measurement, process_noise, measurement_noise, identity = (
            self._matrices(observations)
        )
        initial_covariance = torch.diag(observations.new_tensor([
            self.initial_position_std ** 2,
            self.initial_position_std ** 2,
            self.initial_velocity_std ** 2,
            self.initial_velocity_std ** 2,
            self.initial_acceleration_std ** 2,
            self.initial_acceleration_std ** 2,
        ]))

        previous_displacement = observations[:, 1] - observations[:, 0]
        final_displacement = observations[:, 2] - observations[:, 1]
        acceleration = final_displacement - previous_displacement
        velocity = final_displacement + 0.5 * acceleration
        state_mean = torch.cat(
            [observations[:, 2], velocity, acceleration], dim=-1
        )
        state_covariance = initial_covariance.expand(
            observations.size(0), -1, -1
        ).clone()

        for timestep in range(3, observations.size(1)):
            active = observation_mask[:, timestep]
            if not active.any():
                break
            predicted_mean, predicted_covariance = self._predict_state(
                state_mean, state_covariance, transition, process_noise
            )
            corrected_mean, corrected_covariance = self._correct_state(
                predicted_mean,
                predicted_covariance,
                observations[:, timestep],
                measurement,
                measurement_noise,
                identity,
            )
            state_mean = torch.where(active.unsqueeze(-1), corrected_mean, state_mean)
            state_covariance = torch.where(
                active[:, None, None], corrected_covariance, state_covariance
            )

        future_positions = []
        future_covariances = []
        for _ in range(self.pred_len):
            state_mean, state_covariance = self._predict_state(
                state_mean, state_covariance, transition, process_noise
            )
            future_positions.append(state_mean[:, :2])
            future_covariances.append(state_covariance[:, :2, :2])

        return {
            "trajectories": torch.stack(future_positions, dim=1),
            "covariances": torch.stack(future_covariances, dim=1),
        }

    def postprocess(self, raw_output, model_input):
        """Return absolute Gaussian predictions unchanged."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict Gaussian futures from supported public inputs.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, 2]``, or a collection of observed trajectories.

        Returns:
            dict: One trajectory and covariance sequence per track.
        """
        batch = self.prepare_batch(samples)
        prepared = self.preprocess(batch)
        device = self._device_anchor.device
        model_input = {
            "observations": prepared["observations"].to(device),
            "observation_mask": prepared["observation_mask"].to(device),
        }
        raw_output = self.forward(model_input)
        prediction = self.postprocess(raw_output, model_input)
        return {
            "trajectories": prediction["trajectories"].unsqueeze(1),
            "probabilities": None,
            "covariances": prediction["covariances"].unsqueeze(1),
            "track_ids": prepared["track_ids"],
        }

    def _matrices(self, reference):
        """Construct filter matrices on the input device and dtype."""
        transition = self._transition.to(reference)
        measurement = self._measurement.to(reference)
        process_noise = (
            self._process_noise_base.to(reference) * self.process_noise_std ** 2
        )
        measurement_noise = (
            torch.eye(2, device=reference.device, dtype=reference.dtype)
            * self.measurement_noise_std ** 2
        )
        identity = torch.eye(6, device=reference.device, dtype=reference.dtype)
        return transition, measurement, process_noise, measurement_noise, identity

    @staticmethod
    def _predict_state(state_mean, state_covariance, transition, process_noise):
        """Apply one linear Kalman prediction step."""
        predicted_mean = state_mean @ transition.transpose(-1, -2)
        predicted_covariance = (
            transition @ state_covariance @ transition.transpose(-1, -2)
            + process_noise
        )
        predicted_covariance = 0.5 * (
            predicted_covariance + predicted_covariance.transpose(-1, -2)
        )
        return predicted_mean, predicted_covariance

    @staticmethod
    def _correct_state(
        predicted_mean,
        predicted_covariance,
        observation,
        measurement,
        measurement_noise,
        identity,
    ):
        """Apply one position-measurement Kalman correction step."""
        covariance_measurement_t = (
            predicted_covariance @ measurement.transpose(-1, -2)
        )
        innovation_covariance = (
            measurement @ covariance_measurement_t + measurement_noise
        )
        kalman_gain = torch.linalg.solve(
            innovation_covariance,
            covariance_measurement_t.transpose(-1, -2),
        ).transpose(-1, -2)
        innovation = observation - predicted_mean @ measurement.transpose(-1, -2)
        corrected_mean = predicted_mean + (
            kalman_gain @ innovation.unsqueeze(-1)
        ).squeeze(-1)

        residual_transform = identity - kalman_gain @ measurement
        corrected_covariance = (
            residual_transform
            @ predicted_covariance
            @ residual_transform.transpose(-1, -2)
            + kalman_gain @ measurement_noise @ kalman_gain.transpose(-1, -2)
        )
        corrected_covariance = 0.5 * (
            corrected_covariance + corrected_covariance.transpose(-1, -2)
        )
        return corrected_mean, corrected_covariance
