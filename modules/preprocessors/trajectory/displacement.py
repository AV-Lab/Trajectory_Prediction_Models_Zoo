#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class DisplacementPreprocessor:
    """Convert one trajectory into fixed-length position and displacement tensors.

    The coordinate dimension is inferred from the supplied trajectory. The
    preprocessor only performs padding, masking, and consecutive differences;
    models remain responsible for iterating over objects and preserving IDs or
    metadata.
    """

    observation_field = "obs_disp"
    target_field = "future_disp"
    sequence_length_offset = -1

    def __init__(self, cache_features=True):
        """Record the fit-time cache preference without activating caching."""
        if not isinstance(cache_features, bool):
            raise TypeError("cache_features must be a boolean.")
        self.cache_features = cache_features

    def _build_observation(self, past_traj, current_center, obs_len):
        """
        Assemble, pad, and mask the observation sequence (past + current), and
        compute its displacements.

        Args:
            past_traj (torch.Tensor): Past positions of shape [P, D].
            current_center (torch.Tensor or None): Current position of shape
                [D]. When None, past_traj already includes the current point.
            obs_len (int): Fixed observation length.

        Returns:
            dict or None: Keys "obs_traj" ([obs_len, D]), "obs_mask" ([obs_len]),
                "obs_disp" ([obs_len - 1, D]), and "last_position" ([D]).
                Returns None if the assembled observation has fewer than two
                points (displacement is undefined).
        """
        if current_center is None:
            obs = past_traj
        else:
            if past_traj.dim() != 2:
                raise ValueError("Past trajectory must have shape [T, D].")
            if (
                current_center.dim() != 1
                or current_center.size(0) != past_traj.size(-1)
            ):
                raise ValueError(
                    "Current center must have the same coordinate dimension "
                    "as the past trajectory."
                )
            obs = torch.cat([past_traj, current_center.unsqueeze(0)], dim=0)

        if obs.dim() != 2 or obs.size(-1) < 1:
            raise ValueError("Observation must have shape [T, D].")
        if obs.shape[0] < 2:
            return None

        dimension = obs.size(-1)
        obs_traj = obs.new_zeros(obs_len, dimension)
        obs_mask = torch.zeros(obs_len, dtype=torch.bool, device=obs.device)

        obs_length = obs.shape[0]
        if obs_length >= obs_len:
            # Keep the most recent obs_len points.
            obs_traj[:] = obs[-obs_len:]
            obs_mask[:] = True
        else:
            # Left-pad: real points occupy the tail so the current point stays last.
            obs_traj[-obs_length:] = obs
            obs_mask[-obs_length:] = True

        valid_obs = obs_traj[obs_mask]
        valid_disp = valid_obs[1:] - valid_obs[:-1]

        obs_disp = obs.new_zeros(obs_len - 1, dimension)
        obs_disp[-valid_disp.shape[0]:] = valid_disp

        return {
            "obs_traj": obs_traj,
            "obs_mask": obs_mask,
            "obs_disp": obs_disp,
            "last_position": valid_obs[-1],
        }

    def _build_future(self, future_traj, last_position, pred_len):
        """
        Trim/pad and mask the future sequence, and compute its displacements,
        bridging the first displacement from the last observed position.

        Args:
            future_traj (torch.Tensor): Future positions of shape [F, D].
            last_position (torch.Tensor): Last observed position of shape [D].
            pred_len (int): Fixed prediction length.

        Returns:
            dict or None: Keys "future_traj" ([pred_len, D]),
                "future_mask" ([pred_len]), and "future_disp" ([pred_len, D]).
                Returns None if there is no valid future point.
        """
        if (
            future_traj.dim() != 2
            or future_traj.size(-1) != last_position.size(0)
        ):
            raise ValueError(
                "Future trajectory must have shape [T, D] and match the "
                "observation coordinate dimension."
            )

        future_length = min(future_traj.shape[0], pred_len)
        if future_length < 1:
            return None

        dimension = future_traj.size(-1)
        future_pad = future_traj.new_zeros(pred_len, dimension)
        future_mask = torch.zeros(
            pred_len,
            dtype=torch.bool,
            device=future_traj.device,
        )
        future_pad[:future_length] = future_traj[:future_length]
        future_mask[:future_length] = True

        valid_future = future_pad[future_mask]
        future_disp = future_traj.new_zeros(pred_len, dimension)

        # First future displacement bridges from the last observed position.
        future_disp[0] = valid_future[0] - last_position
        if valid_future.shape[0] > 1:
            future_disp[1:valid_future.shape[0]] = valid_future[1:] - valid_future[:-1]

        return {
            "future_traj": future_pad,
            "future_mask": future_mask,
            "future_disp": future_disp,
        }

    def process(self, past_traj, current_state, future_traj, obs_len, pred_len):
        """
        Transform one agent's trajectory into fixed-length observation and
        future tensors in displacement form, with validity masks.

        Args:
            past_traj (Sequence[Sequence[float]]): Past positions, [P, D].
            current_state (dict or None): When provided, its "center" ([D]) is
                appended to past_traj. When None, past_traj is assumed to
                already include the current observation.
            future_traj (Sequence[Sequence[float]] or None): Future positions,
                [F, D]. When None or empty, only observation fields are returned.
            obs_len (int): Fixed observation length.
            pred_len (int): Fixed prediction length.

        Returns:
            dict or None: Always contains "obs_traj", "obs_disp", "obs_mask",
                and "last_position". When future_traj is provided, also contains
                "future_traj", "future_disp", and "future_mask". Returns None
                if the observation has fewer than two points.
        """
        past = torch.as_tensor(past_traj, dtype=torch.float32)
        current_center = None
        if current_state is not None:
            current_center = torch.as_tensor(current_state["center"], dtype=torch.float32)

        observation = self._build_observation(past, current_center, obs_len)
        if observation is None:
            return None

        if future_traj is None:
            return observation

        future = torch.as_tensor(future_traj, dtype=torch.float32)
        if future.numel() == 0:
            return observation
        future_out = self._build_future(future, observation["last_position"], pred_len)
        if future_out is None:
            return None

        return {**observation, **future_out}
