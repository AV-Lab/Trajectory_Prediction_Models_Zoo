#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from core.models.base_model import BaseModel
from core.models.physical.filtering.ukf import UKFCore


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
            initial_mode_probabilities = [1.0 / self.num_modes] * self.num_modes
        self.initial_mode_probabilities = torch.as_tensor(
            initial_mode_probabilities,
            dtype=torch.float32,
        )
        self._validate_parameters()
        probabilities = (
            self.initial_mode_probabilities / self.initial_mode_probabilities.sum()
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
            raise ValueError("Initial-state standard deviations must be nonnegative.")
        if min(value for mode in self.process_stds for value in mode) < 0.0:
            raise ValueError("Process standard deviations must be nonnegative.")
        if (
            min(
                self.turn_rate_epsilon,
                self.speed_epsilon,
                self.probability_floor,
            )
            <= 0.0
        ):
            raise ValueError(
                "Motion thresholds and probability_floor must be positive."
            )
        if self.transition_matrix.shape != (
            self.num_modes,
            self.num_modes,
        ):
            raise ValueError("transition_matrix must have shape [3, 3].")
        if (self.transition_matrix < 0.0).any() or not torch.isfinite(
            self.transition_matrix
        ).all():
            raise ValueError("transition_matrix must be finite and nonnegative.")
        if not torch.allclose(
            self.transition_matrix.sum(dim=-1),
            torch.ones(self.num_modes),
            atol=1e-6,
        ):
            raise ValueError("Each transition_matrix row must sum to one.")
        if self.initial_mode_probabilities.shape != (self.num_modes,):
            raise ValueError("initial_mode_probabilities must have shape [3].")
        if (self.initial_mode_probabilities < 0.0).any() or not torch.isfinite(
            self.initial_mode_probabilities
        ).all():
            raise ValueError(
                "initial_mode_probabilities must be finite and nonnegative."
            )
        if self.initial_mode_probabilities.sum() <= 0.0:
            raise ValueError("initial_mode_probabilities must contain positive mass.")

    def prepare_batch(self, samples):
        """Convert supported public inputs into a raw track-layout batch.

        Args:
            samples: Canonical dataset sample, one trajectory shaped
                ``[T, 2]``, or a trajectory collection.

        Returns:
            dict: Raw track-layout batch containing ``layout`` and ``objects``.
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
                "IMM prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
            if trajectory.dim() != 2:
                raise ValueError("Each trajectory must have shape [T, 2].")
            objects.append(
                {
                    "track_id": None,
                    "past_traj": trajectory.tolist(),
                }
            )
        return {"layout": "track", "objects": objects}

    def preprocess(self, batch):
        """Collect and pad the available observation histories.

        Args:
            batch (dict): Raw track-layout batch.

        Returns:
            dict: Left-aligned observations, their validity mask, and track IDs.
        """
        if batch["layout"] != "track":
            raise ValueError("IMM expects track layout.")

        trajectories = []
        track_ids = []
        for obj in batch["objects"]:
            points = list(obj.get("past_traj") or [])
            current = (obj.get("current_state") or {}).get("center")
            if current is not None:
                points.append(current)

            trajectory = torch.as_tensor(
                points[-self.obs_len :],
                dtype=torch.float32,
            )
            if trajectory.dim() != 2 or trajectory.size(-1) != 2:
                raise ValueError("IMM observations must have shape [T, 2].")
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError(
                    "IMM requires at least three observed positions per track."
                )
            trajectories.append(trajectory)
            track_ids.append(obj.get("track_id"))

        if not trajectories:
            raise ValueError("IMM received no track objects.")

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
        """Run IMM filtering and return fused future Gaussian predictions.

        Args:
            inputs (dict): Left-aligned observations and validity mask.

        Returns:
            dict: Fused future positions, covariances, and internal mode weights.
        """
        observations = inputs["observations"]
        observation_mask = inputs["observation_mask"]

        process_noises, measurement_noise, initial_covariance = self._covariances(
            observations
        )
        component_means = self._initialize_component_means(observations[:, :3])
        component_covariances = initial_covariance.expand(
            observations.size(0), self.num_modes, -1, -1
        ).clone()
        mode_probabilities = (
            self._initial_mode_probabilities.to(observations)
            .expand(observations.size(0), -1)
            .clone()
        )

        for timestep in range(3, observations.size(1)):
            active = observation_mask[:, timestep]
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
        for _ in range(self.pred_len):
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
            "trajectories": torch.stack(future_means, dim=1),
            "covariances": torch.stack(future_covariances, dim=1),
            "internal_mode_probabilities": torch.stack(future_probabilities, dim=1),
        }

    def postprocess(self, raw_output, model_input):
        """Return absolute Gaussian predictions unchanged."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict a fused Gaussian future from supported public inputs.

        Args:
            samples: Canonical dataset sample, one trajectory shaped
                ``[T, 2]``, or a trajectory collection.

        Returns:
            dict: One fused trajectory and covariance sequence per track.
        """
        prepared = self.preprocess(self.prepare_batch(samples))
        device = self._device_anchor.device
        model_input = {
            "observations": prepared["observations"].to(device),
            "observation_mask": prepared["observation_mask"].to(device),
        }
        output = self.postprocess(self.forward(model_input), model_input)
        return {
            "trajectories": output["trajectories"].unsqueeze(1),
            "probabilities": None,
            "covariances": output["covariances"].unsqueeze(1),
            "track_ids": prepared["track_ids"],
        }

    def _interact_and_predict(self, means, covariances, probabilities, process_noises):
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
            expanded_covariances + residuals.unsqueeze(-1) @ residuals.unsqueeze(-2),
        )
        return (
            mixed_means,
            self._ukf.symmetrize(mixed_covariances),
            predicted_probabilities
            / predicted_probabilities.sum(dim=-1, keepdim=True).clamp_min(
                self.probability_floor
            ),
        )

    def _update_components(self, means, covariances, observation, measurement_noise):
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
        log_prior = torch.log(predicted_probabilities.clamp_min(self.probability_floor))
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
        cv = torch.stack(
            [position_x, position_y, final_speed, heading, zeros, zeros], dim=-1
        )
        ca = torch.stack(
            [position_x, position_y, final_speed, heading, acceleration, zeros], dim=-1
        )
        ctrv = torch.stack(
            [position_x, position_y, final_speed, heading, zeros, yaw_rate], dim=-1
        )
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
        return torch.stack(
            [
                x + speed * torch.cos(heading),
                y + speed * torch.sin(heading),
                speed,
                heading,
                zeros,
                zeros,
            ],
            dim=-1,
        )

    def _transition_ca(self, sigma_points):
        x, y, speed, heading, acceleration, _ = sigma_points.unbind(dim=-1)
        distance = speed + 0.5 * acceleration
        next_speed = speed + acceleration
        zeros = torch.zeros_like(speed)
        return torch.stack(
            [
                x + distance * torch.cos(heading),
                y + distance * torch.sin(heading),
                next_speed,
                heading,
                acceleration,
                zeros,
            ],
            dim=-1,
        )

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
        return torch.stack(
            [
                torch.where(turning, curved_x, straight_x),
                torch.where(turning, curved_y, straight_y),
                speed,
                self._ukf.wrap_angle(next_heading),
                torch.zeros_like(speed),
                yaw_rate,
            ],
            dim=-1,
        )

    def _covariances(self, reference):
        process_noises = []
        for position, speed, heading, acceleration, yaw_rate in self.process_stds:
            process_noises.append(
                torch.diag(
                    reference.new_tensor(
                        [
                            position**2,
                            position**2,
                            speed**2,
                            heading**2,
                            acceleration**2,
                            yaw_rate**2,
                        ]
                    )
                )
            )
        measurement_noise = (
            torch.eye(2, device=reference.device, dtype=reference.dtype)
            * self.measurement_position_std**2
        )
        position, speed, heading, acceleration, yaw_rate = self.initial_stds
        initial_covariance = torch.diag(
            reference.new_tensor(
                [
                    position**2,
                    position**2,
                    speed**2,
                    heading**2,
                    acceleration**2,
                    yaw_rate**2,
                ]
            )
        )
        return torch.stack(process_noises), measurement_noise, initial_covariance
