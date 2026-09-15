#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class RelativePositionPreprocessor:
    """Express observed and future positions relative to the current position.

    The final observed position is the translation anchor. Observations are
    left-padded so the current point remains at the final observation index;
    future positions are right-padded. Masks identify real points. The same
    anchor is returned for the matching translation postprocessor.
    """

    observation_field = "obs_traj"
    target_field = "future_traj"
    sequence_length_offset = 0

    def __init__(self, cache_features=True):
        """Record the fit-time cache preference without activating caching."""
        if not isinstance(cache_features, bool):
            raise TypeError("cache_features must be a boolean.")
        self.cache_features = cache_features

    def process(self, past_traj, current_state, future_traj, obs_len, pred_len):
        past = torch.as_tensor(past_traj, dtype=torch.float32)
        current = None
        if current_state is not None:
            current = torch.as_tensor(current_state["center"], dtype=torch.float32)

        observation = self._build_observation(past, current, obs_len)
        if observation is None:
            return None
        if future_traj is None:
            return observation

        future = torch.as_tensor(future_traj, dtype=torch.float32)
        if future.numel() == 0:
            return observation
        future_out = self._build_future(
            future,
            observation["last_position"],
            pred_len,
        )
        return {**observation, **future_out}

    @staticmethod
    def _build_observation(past, current, obs_len):
        if current is None:
            observation = past
        else:
            if past.dim() != 2:
                raise ValueError("Past trajectory must have shape [T,D].")
            if current.dim() != 1 or current.size(0) != past.size(-1):
                raise ValueError(
                    "Current center must have the same coordinate dimension "
                    "as the past trajectory."
                )
            observation = torch.cat([past, current.unsqueeze(0)], dim=0)
        if observation.dim() != 2:
            raise ValueError("Observation must have shape [T,D].")
        if observation.size(0) < 2:
            return None

        observation = observation[-obs_len:]
        anchor = observation[-1]
        relative = observation - anchor
        padded = torch.zeros(
            obs_len,
            observation.size(-1),
            dtype=observation.dtype,
            device=observation.device,
        )
        mask = torch.zeros(obs_len, dtype=torch.bool, device=observation.device)
        padded[-observation.size(0):] = relative
        mask[-observation.size(0):] = True
        return {
            "obs_traj": padded,
            "obs_mask": mask,
            "last_position": anchor,
        }

    @staticmethod
    def _build_future(future, anchor, pred_len):
        if future.dim() != 2 or future.size(-1) != anchor.size(-1):
            raise ValueError("Future trajectory must have shape [T,D].")
        future = future[:pred_len]
        if future.size(0) == 0:
            return None

        padded = torch.zeros(
            pred_len,
            future.size(-1),
            dtype=future.dtype,
            device=future.device,
        )
        mask = torch.zeros(pred_len, dtype=torch.bool, device=future.device)
        padded[:future.size(0)] = future - anchor
        mask[:future.size(0)] = True
        return {
            "future_traj": padded,
            "future_mask": mask,
        }
