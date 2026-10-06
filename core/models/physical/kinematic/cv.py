#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from core.models.base_model import BaseModel


class ConstantVelocityModel(BaseModel):
    """Extrapolate observed motion with a constant velocity."""

    minimum_observations = 2

    def __init__(
        self,
        obs_len,
        pred_len,
        input_dim,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)

        self._validate_parameters()
        # The model has no parameters. This non-persistent buffer gives its
        # public prediction path a device that follows model.to(device).
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def _validate_parameters(self):
        """Validate configured constant-velocity parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.obs_len < 2:
            raise ValueError("ConstantVelocityModel requires obs_len >= 2.")
        if self.pred_len < 1:
            raise ValueError("ConstantVelocityModel requires pred_len >= 1.")
        if self.input_dim < 1:
            raise ValueError("ConstantVelocityModel requires input_dim >= 1.")

    def prepare_batch(self, samples):
        """Convert supported public inputs into a raw track-layout batch.

        Accepted formats:
            1. One canonical dataset sample containing an ``objects`` list.
            2. One observed trajectory shaped ``[T, D]``.
            3. A dense or variable-length collection of observed trajectories.

        The final point of a raw trajectory is its latest observed position.
        Raw trajectories do not provide track IDs, so their ``track_id`` is
        None.

        Args:
            samples: Canonical dataset sample, one observed trajectory, or a
                collection of observed trajectories.

        Returns:
            dict: Raw track-layout batch containing ``layout`` and ``objects``.
        """
        if isinstance(samples, dict):
            objects = samples.get("objects")
            if not isinstance(objects, (list, tuple)):
                raise TypeError("A dataset sample must contain an objects list.")

            objects = [
                obj
                for obj in objects
                if bool(obj["use_as_past"])
            ]
            if not objects:
                raise ValueError(
                    "The dataset sample contains no usable track objects."
                )
            return {
                "layout": "track",
                "objects": objects,
            }

        if torch.is_tensor(samples):
            if samples.dim() == 2:
                trajectories = [samples]
            elif samples.dim() == 3:
                trajectories = list(samples)
            else:
                raise ValueError(
                    "Trajectory tensors must have shape [T, D] or [N, T, D]."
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
                    "Expected one [T, D] trajectory or a collection of them."
                )
        else:
            raise TypeError(
                "CV prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(
                trajectory,
                dtype=torch.float32,
            )
            if trajectory.dim() != 2:
                raise ValueError("Each trajectory must have shape [T, D].")
            objects.append({
                "track_id": None,
                "past_traj": trajectory.tolist(),
            })

        return {
            "layout": "track",
            "objects": objects,
        }

    def preprocess(self, batch):
        """Extract the final two positions from each track-layout object."""
        if not isinstance(batch, dict):
            raise TypeError("ConstantVelocityModel.preprocess expects a batch dict.")
        if batch.get("layout") != "track":
            raise ValueError("ConstantVelocityModel expects the track dataloader layout.")

        objects = batch.get("objects", [])
        if not objects:
            raise ValueError("ConstantVelocityModel received no track objects.")

        previous_positions = []
        current_positions = []
        track_ids = []

        for obj in objects:
            past = obj.get("past_traj") or []
            current_state = obj.get("current_state") or {}
            current = current_state.get("center")

            if current is None:
                if len(past) < 2:
                    raise ValueError(
                        "ConstantVelocityModel requires two past positions "
                        "when current_state.center is unavailable."
                    )
                pair = [past[-2], past[-1]]
            else:
                if not past:
                    raise ValueError(
                        "ConstantVelocityModel requires one past position "
                        "before current_state.center."
                    )
                pair = [past[-1], current]

            positions = torch.as_tensor(
                pair,
                dtype=torch.float32,
            )
            if positions.shape != (2, self.input_dim):
                raise ValueError(
                    "ConstantVelocityModel positions must have shape "
                    f"[2, {self.input_dim}]."
                )

            previous_positions.append(positions[0])
            current_positions.append(positions[1])
            track_ids.append(obj.get("track_id"))

        return {
            "previous_position": torch.stack(previous_positions),
            "current_position": torch.stack(current_positions),
            "track_ids": track_ids,
        }

    def forward(self, inputs):
        """Extrapolate the final displacement for ``pred_len`` steps."""
        previous_position = inputs["previous_position"]
        current_position = inputs["current_position"]
        if (
            previous_position.shape != current_position.shape
            or current_position.dim() != 2
            or current_position.size(-1) != self.input_dim
        ):
            raise ValueError(
                "CV previous_position and current_position must both have "
                f"shape [N, {self.input_dim}]."
            )

        velocity = current_position - previous_position

        horizons = torch.arange(
            1,
            self.pred_len + 1,
            device=current_position.device,
            dtype=current_position.dtype,
        )
        return (
            current_position.unsqueeze(-2)
            + horizons.view(1, self.pred_len, 1)
            * velocity.unsqueeze(-2)
        )

    def postprocess(self, raw_output, model_input):
        """Return CV output unchanged because it is already absolute."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict constant-velocity futures from supported public inputs.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, D]``, or a collection of observed trajectories.

        Returns:
            dict: Absolute single-mode trajectories and aligned track IDs.
                CV does not estimate probabilities or covariances.
        """
        batch = self.prepare_batch(samples)
        prepared = self.preprocess(batch)
        device = self._device_anchor.device
        model_input = {
            "previous_position": prepared["previous_position"].to(device),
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
