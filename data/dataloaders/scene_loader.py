#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
from torch.utils.data import DataLoader


class SceneLoader(DataLoader):
    def __init__(
        self,
        dataset,
        preprocessor,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        use_sensors_data=False,
    ):
        self.use_sensors_data = use_sensors_data
        self.preprocessor = preprocessor

        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self._collate_fn,
        )

    def _stack_or_empty(self, items, *shape, dtype=torch.float32):
        if items:
            return torch.stack(items)
        return torch.empty(0, *shape, dtype=dtype)

    def _collate_fn(self, batch):
        sensors_data = []
        map_data = []
        sample_ids = []
        frames = []
        ego_states = []

        track_ids = []
        class_names = []
        target_agents = []
        use_as_context = []

        obs_traj = []
        future_traj = []
        obs_mask = []
        future_mask = []

        current_bbox = []
        current_center = []

        obs_disp = []
        future_disp = []
        last_position = []

        for batch_idx, sample in enumerate(batch):
            sample_ids.append(
                sample.get("sample_id")
                or sample.get("video_id")
                or sample.get("scenario_id")
                or f"sample_{batch_idx}"
            )
            frames.append(sample.get("frame"))
            ego_states.append(sample.get("ego_state"))

            if self.use_sensors_data:
                sensors_data.append(sample.get("sensors_data"))
                map_data.append(sample.get("map_data"))

            for obj in sample["objects"]:
                processed = self.preprocessor.process_object(obj)
                if processed is None:
                    continue

                track_ids.append(processed["track_id"])
                class_names.append(processed["agent_class"])
                target_agents.append(processed["target_agent"])
                use_as_context.append(processed.get("use_as_context", True))

                obs_traj.append(processed["obs_traj"])
                future_traj.append(processed["future_traj"])
                obs_mask.append(processed["obs_mask"])
                future_mask.append(processed["future_mask"])

                current_bbox.append(processed["current_bbox"])
                current_center.append(processed["current_center"])

                if "obs_disp" in processed:
                    obs_disp.append(processed["obs_disp"])

                if "future_disp" in processed:
                    future_disp.append(processed["future_disp"])

                if "last_position" in processed:
                    last_position.append(processed["last_position"])

        batch_dict = {
            "sample_ids": sample_ids,
            "frames": frames,
            "ego_states": ego_states,
            "track_ids": track_ids,
            "class_names": class_names,
            "target_agent": torch.tensor(target_agents, dtype=torch.bool),
            "use_as_context": torch.tensor(use_as_context, dtype=torch.bool),
            "obs_traj": self._stack_or_empty(
                obs_traj,
                self.dataset.obs_len,
                2,
                dtype=torch.float32,
            ),
            "future_traj": self._stack_or_empty(
                future_traj,
                self.dataset.pred_len,
                2,
                dtype=torch.float32,
            ),
            "obs_mask": self._stack_or_empty(
                obs_mask,
                self.dataset.obs_len,
                dtype=torch.bool,
            ),
            "future_mask": self._stack_or_empty(
                future_mask,
                self.dataset.pred_len,
                dtype=torch.bool,
            ),
            "current_bbox": self._stack_or_empty(
                current_bbox,
                4,
                dtype=torch.float32,
            ),
            "current_center": self._stack_or_empty(
                current_center,
                2,
                dtype=torch.float32,
            ),
        }

        if obs_disp:
            batch_dict["obs_disp"] = self._stack_or_empty(
                obs_disp,
                self.dataset.obs_len - 1,
                2,
                dtype=torch.float32,
            )

        if future_disp:
            batch_dict["future_disp"] = self._stack_or_empty(
                future_disp,
                self.dataset.pred_len,
                2,
                dtype=torch.float32,
            )

        if last_position:
            batch_dict["last_position"] = self._stack_or_empty(
                last_position,
                2,
                dtype=torch.float32,
            )

        if self.use_sensors_data:
            batch_dict["sensors_data"] = sensors_data
            batch_dict["map_data"] = map_data

        return batch_dict
