#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from models.base_model import BaseModel


class ConstantVelocityModel(BaseModel):
    """Extrapolate observed 2D motion with a constant velocity."""

    VALID_ESTIMATORS = {"last", "average"}

    def __init__(
        self,
        obs_len,
        pred_len,
        velocity_estimator="last",
        input_dim=2,
    ):
        super().__init__()

        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.input_dim = int(input_dim)
        self.velocity_estimator = str(velocity_estimator).lower()

        if self.obs_len < 2:
            raise ValueError("ConstantVelocityModel requires obs_len >= 2.")
        if self.pred_len < 1:
            raise ValueError("ConstantVelocityModel requires pred_len >= 1.")
        if self.input_dim != 2:
            raise ValueError("ConstantVelocityModel currently supports 2D positions only.")
        if self.velocity_estimator not in self.VALID_ESTIMATORS:
            raise ValueError(
                "velocity_estimator must be either 'last' or 'average'."
            )

        # The model has no parameters. This non-persistent buffer gives its
        # public prediction path a device that follows model.to(device).
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def preprocess(self, batch):
        """Convert a raw track-layout batch into CV inputs and metric targets."""
        if not isinstance(batch, dict):
            raise TypeError("ConstantVelocityModel.preprocess expects a batch dict.")
        if batch.get("layout") != "track":
            raise ValueError("ConstantVelocityModel expects the track dataloader layout.")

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
        if not isinstance(inputs, dict):
            raise TypeError("ConstantVelocityModel.forward expects an input dict.")

        obs_traj = inputs.get("obs_traj")
        obs_mask = inputs.get("obs_mask")
        if obs_traj is None or obs_mask is None:
            raise ValueError("CV input requires obs_traj and obs_mask.")
        if obs_traj.dim() < 3 or obs_traj.size(-1) != self.input_dim:
            raise ValueError("obs_traj must have shape [..., T, 2].")
        if obs_mask.shape != obs_traj.shape[:-1]:
            raise ValueError("obs_mask must match obs_traj without its coordinate axis.")

        pred_len = int(inputs.get("pred_len", self.pred_len))
        if pred_len < 1:
            raise ValueError("pred_len must be at least 1.")

        obs_mask = obs_mask.to(device=obs_traj.device, dtype=torch.bool)
        pair_mask = obs_mask[..., 1:] & obs_mask[..., :-1]
        pair_counts = pair_mask.sum(dim=-1)
        if (pair_counts < 1).any():
            raise ValueError("Every CV trajectory must contain two adjacent valid points.")

        displacements = obs_traj[..., 1:, :] - obs_traj[..., :-1, :]
        if self.velocity_estimator == "average":
            velocity = (
                displacements * pair_mask.unsqueeze(-1)
            ).sum(dim=-2) / pair_counts.unsqueeze(-1)
        else:
            pair_indices = torch.arange(
                pair_mask.size(-1), device=obs_traj.device
            )
            pair_indices = pair_indices.expand_as(pair_mask)
            last_pair = torch.where(
                pair_mask, pair_indices, torch.full_like(pair_indices, -1)
            ).max(dim=-1).values
            velocity = displacements.gather(
                dim=-2,
                index=last_pair[..., None, None].expand(*last_pair.shape, 1, self.input_dim),
            ).squeeze(-2)

        point_indices = torch.arange(
            obs_mask.size(-1), device=obs_traj.device
        ).expand_as(obs_mask)
        last_point = torch.where(
            obs_mask, point_indices, torch.full_like(point_indices, -1)
        ).max(dim=-1).values
        current_position = obs_traj.gather(
            dim=-2,
            index=last_point[..., None, None].expand(
                *last_point.shape, 1, self.input_dim
            ),
        ).squeeze(-2)

        horizons = torch.arange(
            1,
            pred_len + 1,
            device=obs_traj.device,
            dtype=obs_traj.dtype,
        )
        return (
            current_position.unsqueeze(-2)
            + horizons.view(*([1] * (current_position.dim() - 1)), pred_len, 1)
            * velocity.unsqueeze(-2)
        )

    def postprocess(self, raw_output, model_input):
        """Return CV output unchanged because it is already absolute."""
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
        return raw_output, self.postprocess(raw_output, inputs)

    def _object_observation(self, obj):
        past = torch.as_tensor(obj.get("past_traj", []), dtype=torch.float32)
        if past.numel() == 0:
            past = torch.empty(0, self.input_dim, dtype=torch.float32)
        current_state = obj.get("current_state")
        if current_state is not None:
            current = torch.as_tensor(current_state["center"], dtype=torch.float32)
            past = torch.cat([past, current.unsqueeze(0)], dim=0)
        if past.dim() != 2 or past.size(-1) != self.input_dim or past.size(0) < 2:
            return None
        return self._prepare_observation(past)

    def _prepare_observation(self, trajectory):
        trajectory = torch.as_tensor(trajectory, dtype=torch.float32)
        if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
            raise ValueError("Each CV trajectory must have shape [T, 2].")
        if trajectory.size(0) < 2:
            raise ValueError("Each CV trajectory must contain at least two points.")

        trajectory = trajectory[-self.obs_len:]
        obs_traj = torch.zeros(self.obs_len, self.input_dim, dtype=torch.float32)
        obs_mask = torch.zeros(self.obs_len, dtype=torch.bool)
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
        if isinstance(samples, dict):
            raise TypeError("CV prediction expects coordinates, not a dataset dict.")

        try:
            dense = torch.as_tensor(samples, dtype=torch.float32)
        except (TypeError, ValueError):
            dense = None

        if dense is not None and dense.dim() == 2:
            trajectories = [dense]
        elif dense is not None and dense.dim() == 3:
            trajectories = list(dense)
        elif isinstance(samples, (list, tuple)):
            trajectories = [torch.as_tensor(item, dtype=torch.float32) for item in samples]
        else:
            raise TypeError("Expected one [T, 2] trajectory or a collection of them.")

        if not trajectories:
            raise ValueError("Prediction received no trajectories.")
        for trajectory in trajectories:
            if trajectory.dim() != 2 or trajectory.size(-1) != self.input_dim:
                raise ValueError("Each CV trajectory must have shape [T, 2].")
            if trajectory.size(0) < 2:
                raise ValueError("Each CV trajectory must contain at least two points.")
        return trajectories

    @staticmethod
    def _stack_or_empty(values, *shape, dtype=torch.float32):
        return torch.stack(values) if values else torch.empty(0, *shape, dtype=dtype)
