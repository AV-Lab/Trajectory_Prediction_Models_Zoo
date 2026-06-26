#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class DisplacementPreprocessor:
    def __init__(self, obs_len, pred_len):
        self.obs_len = obs_len
        self.pred_len = pred_len

    @staticmethod
    def compute_displacements(traj):
        """
        traj: [T, 2]
        returns: [T-1, 2]
        """
        return traj[1:] - traj[:-1]

    def process_observation(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)

        if obs.dim() != 2 or obs.size(-1) != 2:
            raise ValueError("obs must have shape [T, 2].")

        obs_len = obs.shape[0]
        if obs_len < 2:
            return None

        obs_pad = torch.zeros(self.obs_len, 2, dtype=torch.float32)
        obs_valid = torch.zeros(self.obs_len, dtype=torch.bool)

        if obs_len >= self.obs_len:
            obs_trimmed = obs[-self.obs_len:]
            obs_pad[:] = obs_trimmed
            obs_valid[:] = True
        else:
            obs_pad[-obs_len:] = obs
            obs_valid[-obs_len:] = True

        valid_obs = obs_pad[obs_valid]
        obs_disp = self.compute_displacements(valid_obs)

        obs_disp_pad = torch.zeros(self.obs_len - 1, 2, dtype=torch.float32)
        obs_disp_valid_len = obs_disp.shape[0]
        obs_disp_pad[-obs_disp_valid_len:] = obs_disp

        return {
            "obs_traj": obs_pad,
            "obs_mask": obs_valid,
            "obs_disp": obs_disp_pad,
            "last_position": valid_obs[-1],
        }

    def process_object(self, obj):
        if not bool(obj.get("use_as_past", True)):
            return None

        past_traj = torch.tensor(obj["past_traj"], dtype=torch.float32)
        current_center = torch.tensor(obj["current_state"]["center"], dtype=torch.float32)
        current_bbox = obj["current_state"].get("bbox")
        if current_bbox is None:
            current_bbox = [0.0, 0.0, 0.0, 0.0]
        current_bbox = torch.tensor(current_bbox, dtype=torch.float32)
        future_traj = torch.tensor(obj["future_traj"], dtype=torch.float32)

        obs = torch.cat([past_traj, current_center.unsqueeze(0)], dim=0)
        fut_len = min(future_traj.shape[0], self.pred_len)

        if fut_len < 1:
            return None

        processed_obs = self.process_observation(obs)
        if processed_obs is None:
            return None

        fut_pad = torch.zeros(self.pred_len, 2, dtype=torch.float32)

        fut_valid = torch.zeros(self.pred_len, dtype=torch.bool)

        fut_trimmed = future_traj[:fut_len]
        fut_pad[:fut_len] = fut_trimmed
        fut_valid[:fut_len] = True

        valid_fut = fut_pad[fut_valid]
        last_position = processed_obs["last_position"]

        fut_disp = torch.zeros(self.pred_len, 2, dtype=torch.float32)
        if valid_fut.shape[0] > 0:
            first_disp = valid_fut[0] - last_position
            fut_disp[0] = first_disp

            if valid_fut.shape[0] > 1:
                fut_disp[1:valid_fut.shape[0]] = valid_fut[1:] - valid_fut[:-1]

        return {
            "track_id": obj["track_id"],
            "agent_class": obj.get("agent_class", obj.get("class", "unknown")),
            "target_agent": bool(obj.get("target_agent", True)),
            "use_as_context": bool(obj.get("use_as_context", True)),
            "use_as_past": bool(obj.get("use_as_past", True)),
            "obs_traj": processed_obs["obs_traj"],
            "future_traj": fut_pad,
            "obs_mask": processed_obs["obs_mask"],
            "future_mask": fut_valid,
            "current_bbox": current_bbox,
            "current_center": current_center,
            "obs_disp": processed_obs["obs_disp"],
            "future_disp": fut_disp,
            "last_position": last_position,
        }

    def process_sample(self, sample):
        processed_objects = []

        for obj in sample["objects"]:
            processed = self.process_object(obj)
            if processed is not None:
                processed_objects.append(processed)

        return {
            "sample_id": sample.get("sample_id"),
            "frame": sample.get("frame"),
            "sensors_data": sample.get("sensors_data"),
            "map_data": sample.get("map_data"),
            "objects": processed_objects,
        }
