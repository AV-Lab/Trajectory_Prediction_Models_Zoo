#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from core.models.base_model import BaseModel


class ConstantAccelerationModel(BaseModel):
    """Extrapolate observed motion with a constant acceleration."""

    minimum_observations = 3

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
        """Validate configured constant-acceleration parameters."""
        if self.obs_len < 3:
            raise ValueError("ConstantAccelerationModel requires obs_len >= 3.")
        if self.pred_len < 1:
            raise ValueError("ConstantAccelerationModel requires pred_len >= 1.")
        if self.input_dim < 1:
            raise ValueError("ConstantAccelerationModel requires input_dim >= 1.")

    def prepare_batch(self, samples):
        """Convert supported public inputs into a raw track-layout batch.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, D]``, or a collection of observed trajectories.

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
                "CA prediction expects a dataset sample, one trajectory, "
                "or a trajectory collection."
            )

        objects = []
        for trajectory in trajectories:
            trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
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
        """Extract the final three positions from each track-layout object.

        Args:
            batch (dict): Raw track-layout batch.

        Returns:
            dict: Three aligned positions and their track IDs.
        """
        if batch["layout"] != "track":
            raise ValueError("ConstantAccelerationModel expects track layout.")

        positions = []
        track_ids = []
        for obj in batch["objects"]:
            past = obj.get("past_traj") or []
            current_state = obj.get("current_state") or {}
            current = current_state.get("center")

            if current is None:
                if len(past) < 3:
                    raise ValueError(
                        "ConstantAccelerationModel requires three past positions "
                        "when current_state.center is unavailable."
                    )
                final_positions = past[-3:]
            else:
                if len(past) < 2:
                    raise ValueError(
                        "ConstantAccelerationModel requires two past positions "
                        "before current_state.center."
                    )
                final_positions = [past[-2], past[-1], current]

            final_positions = torch.as_tensor(
                final_positions,
                dtype=torch.float32,
            )
            if final_positions.shape != (3, self.input_dim):
                raise ValueError(
                    "ConstantAccelerationModel positions must have shape "
                    f"[3, {self.input_dim}]."
                )

            positions.append(final_positions)
            track_ids.append(obj.get("track_id"))

        if not positions:
            raise ValueError("ConstantAccelerationModel received no track objects.")

        positions = torch.stack(positions)
        return {
            "previous_position": positions[:, 0],
            "middle_position": positions[:, 1],
            "current_position": positions[:, 2],
            "track_ids": track_ids,
        }

    def forward(self, inputs):
        """Extrapolate the final velocity and acceleration.

        Args:
            inputs (dict): Final three observed positions shaped ``[N, D]``.

        Returns:
            torch.Tensor: Absolute trajectories shaped ``[N, pred_len, D]``.
        """
        previous_position = inputs["previous_position"]
        middle_position = inputs["middle_position"]
        current_position = inputs["current_position"]

        previous_velocity = middle_position - previous_position
        current_velocity = current_position - middle_position
        acceleration = current_velocity - previous_velocity

        horizons = torch.arange(
            1,
            self.pred_len + 1,
            device=current_position.device,
            dtype=current_position.dtype,
        ).view(1, self.pred_len, 1)
        return (
            current_position.unsqueeze(1)
            + horizons * current_velocity.unsqueeze(1)
            + 0.5 * horizons * (horizons + 1.0) * acceleration.unsqueeze(1)
        )

    def postprocess(self, raw_output, model_input):
        """Return CA output unchanged because it is already absolute."""
        return raw_output

    @torch.no_grad()
    def predict(self, samples):
        """Predict constant-acceleration futures from supported public inputs.

        Args:
            samples: Canonical dataset sample, one observed trajectory shaped
                ``[T, D]``, or a collection of observed trajectories.

        Returns:
            dict: Absolute single-mode trajectories and aligned track IDs.
                CA does not estimate probabilities or covariances.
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
