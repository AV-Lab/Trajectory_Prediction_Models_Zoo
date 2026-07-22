#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from models.base_model import BaseModel


def wrap_to_pi(angle):
    """Wrap tensor angles to the half-open interval [-pi, pi)."""
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


class ConstantTurnRateAccelerationModel(BaseModel):
    """
    Extrapolate 2D motion with constant longitudinal acceleration and turn rate.

    Acceleration changes scalar speed along a rotating heading; it is not a
    Cartesian second difference. Nonzero acceleration and turn rate therefore
    produce a curved path with changing radius. With zero acceleration, CTRA
    reduces exactly to CTRV. When ``abs(turn_rate) < turn_rate_epsilon``, the
    model uses its internal straight continuous-acceleration limit, traveling
    ``speed + 0.5 * acceleration`` during one step. That convention differs
    from the separate discrete CA model, which updates velocity before moving.
    With zero acceleration and turn rate, last-estimator CTRA reduces to
    CV-last. CTRA never instantiates or calls CV, CA, or CTRV.

    Last estimators react to the most recent valid observation. Mean estimators
    average valid displacement magnitudes, scalar speed changes, or wrapped
    heading changes. Optional nonnegative speed clamping prevents unintended
    reverse motion. Nearly stationary tracks remain at their final position.
    """

    VALID_ESTIMATORS = {"last", "mean"}
    minimum_observations = 3

    def __init__(
        self,
        obs_len,
        pred_len,
        speed_estimator="last",
        acceleration_estimator="last",
        turn_rate_estimator="last",
        turn_rate_epsilon=1.0e-4,
        speed_epsilon=1.0e-6,
        clamp_speed_nonnegative=True,
        input_dim=2,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.speed_estimator = str(speed_estimator).lower()
        self.acceleration_estimator = str(acceleration_estimator).lower()
        self.turn_rate_estimator = str(turn_rate_estimator).lower()
        self.turn_rate_epsilon = float(turn_rate_epsilon)
        self.speed_epsilon = float(speed_epsilon)
        self.clamp_speed_nonnegative = bool(clamp_speed_nonnegative)

        if self.obs_len < self.minimum_observations:
            raise ValueError("ConstantTurnRateAccelerationModel requires obs_len >= 3.")
        if self.pred_len < 1:
            raise ValueError("ConstantTurnRateAccelerationModel requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError(
                "ConstantTurnRateAccelerationModel currently supports 2D positions only."
            )
        if self.speed_estimator not in self.VALID_ESTIMATORS:
            raise ValueError("speed_estimator must be either 'last' or 'mean'.")
        if self.acceleration_estimator not in self.VALID_ESTIMATORS:
            raise ValueError(
                "acceleration_estimator must be either 'last' or 'mean'."
            )
        if self.turn_rate_estimator not in self.VALID_ESTIMATORS:
            raise ValueError(
                "turn_rate_estimator must be either 'last' or 'mean'."
            )
        if self.turn_rate_epsilon <= 0.0:
            raise ValueError("turn_rate_epsilon must be positive.")
        if self.speed_epsilon < 0.0:
            raise ValueError("speed_epsilon must be nonnegative.")

        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def preprocess(self, batch):
        """Convert a raw track-layout batch into CTRA inputs and metric targets."""
        if not isinstance(batch, dict):
            raise TypeError(
                "ConstantTurnRateAccelerationModel.preprocess expects a batch dict."
            )
        if batch.get("layout") != "track":
            raise ValueError(
                "ConstantTurnRateAccelerationModel expects the track dataloader layout."
            )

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
            "last_position": self._stack_or_empty(
                last_positions, self.input_dim
            ),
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
        """Predict absolute future positions from masked observations."""
        obs_traj = inputs["obs_traj"]
        obs_mask = inputs["obs_mask"]
        if (
            obs_traj.dim() < 3
            or obs_traj.size(-2) < self.minimum_observations
            or obs_traj.size(-1) != self.input_dim
        ):
            raise ValueError("obs_traj must have shape [..., T, 2] with T >= 3.")
        if obs_mask.shape != obs_traj.shape[:-1]:
            raise ValueError("obs_mask must match obs_traj without its coordinate axis.")

        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len < 1:
            raise ValueError("pred_len must be at least 1.")

        obs_mask = obs_mask.to(device=obs_traj.device, dtype=torch.bool)
        velocity_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        velocity_counts = velocity_mask.sum(dim=-1)
        speed_change_mask = velocity_mask[..., 1:] & velocity_mask[..., :-1]
        speed_change_counts = speed_change_mask.sum(dim=-1)
        if (velocity_counts < 1).any() or (speed_change_counts < 1).any():
            raise ValueError(
                "Every CTRA trajectory must contain three adjacent valid points."
            )

        displacements = obs_traj[..., 1:, :] - obs_traj[..., :-1, :]
        speeds = torch.linalg.vector_norm(displacements, dim=-1)
        speed_changes = speeds[..., 1:] - speeds[..., :-1]
        headings = torch.atan2(displacements[..., 1], displacements[..., 0])
        moving_velocity_mask = velocity_mask & (speeds >= self.speed_epsilon)

        final_displacement = self._last_valid(displacements, velocity_mask)
        final_speed = torch.linalg.vector_norm(final_displacement, dim=-1)
        current_heading = torch.atan2(
            final_displacement[..., 1],
            final_displacement[..., 0],
        )
        current_position = self._last_valid(obs_traj, obs_mask)

        if self.speed_estimator == "mean":
            speed = (speeds * velocity_mask).sum(dim=-1) / velocity_counts
        else:
            speed = final_speed

        if self.acceleration_estimator == "mean":
            acceleration = (
                speed_changes * speed_change_mask
            ).sum(dim=-1) / speed_change_counts
        else:
            acceleration = self._last_valid(
                speed_changes.unsqueeze(-1),
                speed_change_mask,
            ).squeeze(-1)

        heading_changes = wrap_to_pi(headings[..., 1:] - headings[..., :-1])
        turn_mask = (
            moving_velocity_mask[..., 1:]
            & moving_velocity_mask[..., :-1]
        )
        turn_counts = turn_mask.sum(dim=-1)
        if self.turn_rate_estimator == "mean":
            turn_rate = (
                heading_changes * turn_mask
            ).sum(dim=-1) / turn_counts.clamp_min(1)
        else:
            turn_rate = self._last_valid_or_zero(heading_changes, turn_mask)
        turn_rate = torch.where(
            turn_counts > 0,
            turn_rate,
            torch.zeros_like(turn_rate),
        )

        stationary = (
            (final_speed < self.speed_epsilon)
            | (speed < self.speed_epsilon)
        )
        speed = torch.where(stationary, torch.zeros_like(speed), speed)
        acceleration = torch.where(
            stationary,
            torch.zeros_like(acceleration),
            acceleration,
        )
        turn_rate = torch.where(stationary, torch.zeros_like(turn_rate), turn_rate)

        predictions = []
        current_speed = speed
        for _ in range(pred_len):
            if self.clamp_speed_nonnegative:
                next_speed = torch.clamp(current_speed + acceleration, min=0.0)
                step_acceleration = next_speed - current_speed
            else:
                next_speed = current_speed + acceleration
                step_acceleration = acceleration

            turning = (~stationary) & (
                turn_rate.abs() >= self.turn_rate_epsilon
            )
            safe_turn_rate = torch.where(
                turning,
                turn_rate,
                torch.ones_like(turn_rate),
            )
            next_heading = current_heading + turn_rate

            turn_dx = (
                current_speed / safe_turn_rate
                * (torch.sin(next_heading) - torch.sin(current_heading))
                + step_acceleration / safe_turn_rate * torch.sin(next_heading)
                + step_acceleration / safe_turn_rate.square()
                * (torch.cos(next_heading) - torch.cos(current_heading))
            )
            turn_dy = (
                current_speed / safe_turn_rate
                * (-torch.cos(next_heading) + torch.cos(current_heading))
                - step_acceleration / safe_turn_rate * torch.cos(next_heading)
                + step_acceleration / safe_turn_rate.square()
                * (torch.sin(next_heading) - torch.sin(current_heading))
            )
            straight_distance = current_speed + 0.5 * step_acceleration
            straight_dx = straight_distance * torch.cos(current_heading)
            straight_dy = straight_distance * torch.sin(current_heading)

            displacement = torch.stack([
                torch.where(turning, turn_dx, straight_dx),
                torch.where(turning, turn_dy, straight_dy),
            ], dim=-1)
            next_position = current_position + displacement
            next_position = torch.where(
                stationary.unsqueeze(-1),
                current_position,
                next_position,
            )
            next_speed = torch.where(
                stationary,
                torch.zeros_like(next_speed),
                next_speed,
            )
            next_heading = torch.where(
                stationary,
                current_heading,
                wrap_to_pi(next_heading),
            )

            predictions.append(next_position)
            current_position = next_position
            current_speed = next_speed
            current_heading = next_heading

        return torch.stack(predictions, dim=-2)

    def postprocess(self, raw_output, model_input):
        """Return CTRA output unchanged because it is already absolute."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict from one observed trajectory or a collection of trajectories."""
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
        raw_output = self.forward(inputs)
        prediction = self.postprocess(raw_output, inputs)
        trajectories = prediction.unsqueeze(-3)
        return {
            "trajectories": trajectories,
            "probabilities": torch.ones(
                trajectories.shape[:-2],
                device=trajectories.device,
                dtype=trajectories.dtype,
            ),
            "covariances": None,
        }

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
        obs_traj = trajectory.new_zeros(self.obs_len, self.input_dim)
        obs_mask = torch.zeros(
            self.obs_len,
            dtype=torch.bool,
            device=trajectory.device,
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
            dense = samples if samples.is_floating_point() else samples.float()
        else:
            try:
                dense = torch.as_tensor(samples, dtype=torch.float32)
            except (TypeError, ValueError):
                dense = None

        if dense is None:
            if not isinstance(samples, (list, tuple)):
                raise TypeError(
                    "Expected one [T, 2] trajectory or a collection of them."
                )
            trajectories = [self._as_trajectory(item) for item in samples]
        elif dense.dim() == 2:
            trajectories = [dense]
        elif dense.dim() == 3:
            trajectories = list(dense)
        else:
            raise ValueError(
                "Expected one [T, 2] trajectory or a collection of them."
            )

        if not trajectories:
            raise ValueError("Prediction received no trajectories.")
        for trajectory in trajectories:
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError("Each CTRA trajectory must have shape [T, 2].")
            if trajectory.size(0) < self.minimum_observations:
                raise ValueError(
                    "Each CTRA trajectory must contain at least three points."
                )
        return trajectories

    @staticmethod
    def _as_trajectory(value):
        trajectory = torch.as_tensor(value)
        return trajectory if trajectory.is_floating_point() else trajectory.float()

    @staticmethod
    def _last_valid(values, mask):
        indices = torch.arange(mask.size(-1), device=values.device).expand_as(mask)
        last_index = torch.where(
            mask,
            indices,
            torch.full_like(indices, -1),
        ).max(dim=-1).values
        return values.gather(
            dim=-2,
            index=last_index[..., None, None].expand(
                *last_index.shape,
                1,
                values.size(-1),
            ),
        ).squeeze(-2)

    @classmethod
    def _last_valid_or_zero(cls, values, mask):
        has_value = mask.any(dim=-1)
        safe_mask = mask.clone()
        safe_mask[..., 0] |= ~has_value
        selected = cls._last_valid(values.unsqueeze(-1), safe_mask).squeeze(-1)
        return torch.where(has_value, selected, torch.zeros_like(selected))

    @staticmethod
    def _stack_or_empty(values, *shape, dtype=torch.float32):
        return torch.stack(values) if values else torch.empty(0, *shape, dtype=dtype)
