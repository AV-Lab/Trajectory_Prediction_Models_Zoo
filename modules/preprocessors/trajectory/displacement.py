#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class DisplacementPreprocessor:
    """
    Transform a single agent's trajectory into fixed-length observation and
    future tensors in displacement form, with validity masks.

    Single responsibility: this preprocessor performs only the displacement
    transform for one agent. It accepts that agent's observed trajectory plus
    optional current and future data, together with the observation and
    prediction lengths, and produces fixed-length tensors (absolute and
    displacement) with validity masks. It is stateless: the observation and
    prediction lengths are supplied per call by the caller (the model, which
    owns them), not stored on the preprocessor. It does not iterate over samples,
    handle bounding boxes, derive headings, or carry metadata/flags/ids; those
    are the caller's responsibility.

    Accepts (process):
        past_traj ([P, 2]): Past positions.
        current_state (dict or None): When provided, its "center" ([2]) is
            appended after past_traj. When None, past_traj is assumed to already
            contain the current observation.
        future_traj ([F, 2] or None): Future positions. When None, future
            preprocessing is skipped.
        obs_len (int): Fixed observation length.
        pred_len (int): Fixed prediction length.

    Returns (dict):
        obs_traj ([obs_len, 2]): Observation (past + current), padded to obs_len.
        obs_disp ([obs_len - 1, 2]): Step-to-step observation displacements.
        obs_mask ([obs_len]): Validity mask (True for real, False for padded).
        future_traj ([pred_len, 2], optional): Future positions, padded to
            pred_len. Present only when future_traj is provided.
        future_disp ([pred_len, 2], optional): Future displacements; the first
            entry bridges from the last observed position. Present only when
            future_traj is provided.
        future_mask ([pred_len], optional): Validity mask for the future.
            Present only when future_traj is provided.
        last_position ([2]): Final observed position, used for the future
            displacement bridge and for downstream trajectory reconstruction.

    Procedure:
        1. Observation assembly: concatenate current_state.center when provided;
           otherwise use past_traj unchanged.
        2. Observation padding + mask: trim to the last obs_len points if longer,
           left-pad if shorter; produce obs_traj and obs_mask.
        3. Observation displacements: consecutive differences over the valid
           observation, padded to obs_len - 1.
        4. Future padding + mask: trim/pad future_traj to pred_len.
        5. Future displacements: first = future[0] - last_position (the bridge),
           subsequent = consecutive differences.

    Invariants:
        - Output shapes depend only on obs_len / pred_len, never on input length.
        - The first future displacement is measured from last_position, not zero.
        - Displacement is the only transform performed.

    Explicitly out of scope (handled by the caller):
        - Sample iteration / sample assembly.
        - Bounding-box handling.
        - Heading derivation.
        - Metadata / flag / id passthrough.
        - Parsing the raw object dict beyond the three trajectory inputs.
    """

    @staticmethod
    def _compute_displacements(traj):
        """
        Compute consecutive-position displacements for a trajectory.

        Args:
            traj (torch.Tensor): Positions of shape [T, 2].

        Returns:
            torch.Tensor: Displacements of shape [T - 1, 2].
        """
        return traj[1:] - traj[:-1]

    def _build_observation(self, past_traj, current_center, obs_len):
        """
        Assemble, pad, and mask the observation sequence (past + current), and
        compute its displacements.

        Args:
            past_traj (torch.Tensor): Past positions of shape [P, 2].
            current_center (torch.Tensor or None): Current position of shape
                [2]. When None, past_traj already includes the current point.
            obs_len (int): Fixed observation length.

        Returns:
            dict or None: Keys "obs_traj" ([obs_len, 2]), "obs_mask" ([obs_len]),
                "obs_disp" ([obs_len - 1, 2]), and "last_position" ([2]).
                Returns None if the assembled observation has fewer than two
                points (displacement is undefined).
        """
        if current_center is None:
            obs = past_traj
        else:
            obs = torch.cat([past_traj, current_center.unsqueeze(0)], dim=0)

        if obs.dim() != 2 or obs.size(-1) != 2:
            raise ValueError("Observation must have shape [T, 2].")
        if obs.shape[0] < 2:
            return None

        obs_traj = torch.zeros(obs_len, 2, dtype=torch.float32)
        obs_mask = torch.zeros(obs_len, dtype=torch.bool)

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
        valid_disp = self._compute_displacements(valid_obs)

        obs_disp = torch.zeros(obs_len - 1, 2, dtype=torch.float32)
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
            future_traj (torch.Tensor): Future positions of shape [F, 2].
            last_position (torch.Tensor): Last observed position of shape [2].
            pred_len (int): Fixed prediction length.

        Returns:
            dict or None: Keys "future_traj" ([pred_len, 2]),
                "future_mask" ([pred_len]), and "future_disp" ([pred_len, 2]).
                Returns None if there is no valid future point.
        """
        future_length = min(future_traj.shape[0], pred_len)
        if future_length < 1:
            return None

        future_pad = torch.zeros(pred_len, 2, dtype=torch.float32)
        future_mask = torch.zeros(pred_len, dtype=torch.bool)
        future_pad[:future_length] = future_traj[:future_length]
        future_mask[:future_length] = True

        valid_future = future_pad[future_mask]
        future_disp = torch.zeros(pred_len, 2, dtype=torch.float32)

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
            past_traj (Sequence[Sequence[float]]): Past positions, [P, 2].
            current_state (dict or None): When provided, its "center" ([2]) is
                appended to past_traj. When None, past_traj is assumed to
                already include the current observation.
            future_traj (Sequence[Sequence[float]] or None): Future positions,
                [F, 2]. When None or empty, only observation fields are returned.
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

        return {
            "obs_traj": observation["obs_traj"],
            "obs_disp": observation["obs_disp"],
            "obs_mask": observation["obs_mask"],
            "future_traj": future_out["future_traj"],
            "future_disp": future_out["future_disp"],
            "future_mask": future_out["future_mask"],
            "last_position": observation["last_position"],
        }
