#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from core.models.base_model import BaseModel


def wrap_to_pi(angle):
    """Wrap tensor angles to the half-open interval [-pi, pi)."""
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


class ConstantTurnRateAccelerationModel(BaseModel):
    """Extrapolate 2D motion with final acceleration and turn rate."""

    minimum_observations = 3

    def __init__(
        self,
        obs_len,
        pred_len,
        turn_rate_epsilon,
        speed_epsilon,
        clamp_speed_nonnegative,
        input_dim,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.turn_rate_epsilon = float(turn_rate_epsilon)
        self.speed_epsilon = float(speed_epsilon)
        self.clamp_speed_nonnegative = bool(clamp_speed_nonnegative)

        self._validate_parameters()
        # The model has no parameters. This non-persistent buffer gives its
        # public prediction path a device that follows model.to(device).
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def _validate_parameters(self):
        """Validate configured CTRA parameters."""
        if self.obs_len < 3:
            raise ValueError("ConstantTurnRateAccelerationModel requires obs_len >= 3.")
        if self.pred_len < 1:
            raise ValueError("ConstantTurnRateAccelerationModel requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError("ConstantTurnRateAccelerationModel requires input_dim = 2.")
        if self.turn_rate_epsilon <= 0.0:
            raise ValueError("turn_rate_epsilon must be positive.")
        if self.speed_epsilon < 0.0:
            raise ValueError("speed_epsilon must be nonnegative.")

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
                "CTRA prediction expects a dataset sample, one trajectory, "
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
        """Extract the final three positions from each track-layout object.

        Args:
            batch (dict): Raw track-layout batch.

        Returns:
            dict: Three aligned 2D positions and their track IDs.
        """
        if batch["layout"] != "track":
            raise ValueError("ConstantTurnRateAccelerationModel expects track layout.")

        positions = []
        track_ids = []
        for obj in batch["objects"]:
            past = obj.get("past_traj") or []
            current_state = obj.get("current_state") or {}
            current = current_state.get("center")

            if current is None:
                if len(past) < 3:
                    raise ValueError(
                        "ConstantTurnRateAccelerationModel requires three past "
                        "positions when current_state.center is unavailable."
                    )
                final_positions = past[-3:]
            else:
                if len(past) < 2:
                    raise ValueError(
                        "ConstantTurnRateAccelerationModel requires two past "
                        "positions before current_state.center."
                    )
                final_positions = [past[-2], past[-1], current]

            final_positions = torch.as_tensor(
                final_positions,
                dtype=torch.float32,
            )
            if final_positions.shape != (3, 2):
                raise ValueError(
                    "ConstantTurnRateAccelerationModel positions must have shape [3, 2]."
                )
            positions.append(final_positions)
            track_ids.append(obj.get("track_id"))

        if not positions:
            raise ValueError(
                "ConstantTurnRateAccelerationModel received no track objects."
            )
        positions = torch.stack(positions)
        return {
            "previous_position": positions[:, 0],
            "middle_position": positions[:, 1],
            "current_position": positions[:, 2],
            "track_ids": track_ids,
        }

    def forward(self, inputs):
        """Extrapolate the final acceleration and turn rate.

        Args:
            inputs (dict): Final three observed positions shaped ``[N, 2]``.

        Returns:
            torch.Tensor: Absolute trajectories shaped ``[N, pred_len, 2]``.
        """
        previous_position = inputs["previous_position"]
        middle_position = inputs["middle_position"]
        current_position = inputs["current_position"]

        previous_displacement = middle_position - previous_position
        current_displacement = current_position - middle_position
        previous_speed = torch.linalg.vector_norm(previous_displacement, dim=-1)
        speed = torch.linalg.vector_norm(current_displacement, dim=-1)
        acceleration = speed - previous_speed
        previous_heading = torch.atan2(
            previous_displacement[:, 1], previous_displacement[:, 0]
        )
        current_heading = torch.atan2(
            current_displacement[:, 1], current_displacement[:, 0]
        )
        turn_rate = wrap_to_pi(current_heading - previous_heading)

        stationary = speed < self.speed_epsilon
        valid_turn = (
            (previous_speed >= self.speed_epsilon)
            & (speed >= self.speed_epsilon)
        )
        turn_rate = torch.where(
            valid_turn, turn_rate, torch.zeros_like(turn_rate)
        )
        acceleration = torch.where(
            stationary, torch.zeros_like(acceleration), acceleration
        )

        predictions = []
        current_speed = speed
        for _ in range(self.pred_len):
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
                turning, turn_rate, torch.ones_like(turn_rate)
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

            current_position = torch.where(
                stationary.unsqueeze(-1),
                current_position,
                current_position + displacement,
            )
            next_speed = torch.where(
                stationary, torch.zeros_like(next_speed), next_speed
            )
            predictions.append(current_position)
            current_speed = next_speed
            current_heading = torch.where(
                stationary,
                current_heading,
                wrap_to_pi(next_heading),
            )

        return torch.stack(predictions, dim=1)

    def postprocess(self, raw_output, model_input):
        """Return CTRA output unchanged because it is already absolute."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict constant-turn-rate futures from supported public inputs.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, 2]``, or a collection of observed trajectories.

        Returns:
            dict: Absolute single-mode trajectories and aligned track IDs.
                CTRA does not estimate probabilities or covariances.
        """
        batch = self.prepare_batch(samples)
        prepared = self.preprocess(batch)
        device = self._device_anchor.device
        model_input = {
            "previous_position": prepared["previous_position"].to(device),
            "middle_position": prepared["middle_position"].to(device),
            "current_position": prepared["current_position"].to(device),
        }
        raw_output = self.forward(model_input)
        prediction = self.postprocess(raw_output, model_input)
        return {
            "trajectories": prediction.unsqueeze(1),
            "probabilities": None,
            "covariances": None,
            "track_ids": prepared["track_ids"],
        }
