#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from data.datasets.categories import CANONICAL_CLASSES, UNKNOWN


class VectorNetScenePreprocessor:
    """Build target-relative agent and map tensors for the complete model."""

    def __init__(
        self,
        trajectory_preprocessor,
        map_preprocessor,
        obs_len,
        pred_len,
    ):
        self.trajectory_preprocessor = trajectory_preprocessor
        self.map_preprocessor = map_preprocessor
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self._agent_type_ids = {
            name: index for index, name in enumerate(CANONICAL_CLASSES)
        }

    def process(self, batch):
        if not isinstance(batch, dict):
            raise TypeError("VectorNet preprocess expects a batch dict.")
        if batch.get("layout") != "scene":
            raise ValueError("VectorNet expects the scene dataloader layout.")

        raw_scenes = batch.get("objects", [])
        selected_indices = [
            [
                index
                for index, obj in enumerate(objects)
                if bool(obj.get("use_as_past", True))
            ]
            for objects in raw_scenes
        ]
        scenes = [
            [objects[index] for index in indices]
            for objects, indices in zip(raw_scenes, selected_indices)
        ]
        samples = batch.get("samples", [])
        batch_size = len(scenes)
        max_agents = max(max((len(scene) for scene in scenes), default=0), 1)

        obs_world = torch.zeros(batch_size, max_agents, self.obs_len, 2)
        obs_mask = torch.zeros(
            batch_size,
            max_agents,
            self.obs_len,
            dtype=torch.bool,
        )
        last_position = torch.zeros(batch_size, max_agents, 2)
        future_relative = torch.zeros(
            batch_size,
            max_agents,
            self.pred_len,
            2,
        )
        future_mask = torch.zeros(
            batch_size,
            max_agents,
            self.pred_len,
            dtype=torch.bool,
        )
        agent_mask = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        target_agent = torch.zeros(batch_size, max_agents, dtype=torch.bool)
        agent_types = torch.full(
            (batch_size, max_agents),
            self._agent_type_ids[UNKNOWN],
            dtype=torch.long,
        )

        valid_indices_by_scene = []
        for batch_index, objects in enumerate(scenes):
            valid_indices = []
            for agent_index, obj in enumerate(objects):
                processed = self.trajectory_preprocessor.process(
                    past_traj=obj.get("past_traj", []),
                    current_state=obj.get("current_state"),
                    future_traj=obj.get("future_traj"),
                    obs_len=self.obs_len,
                    pred_len=self.pred_len,
                )
                if processed is None:
                    continue

                anchor = processed["last_position"]
                valid_obs = processed["obs_mask"]
                obs_world[batch_index, agent_index] = (
                    processed["obs_traj"] + anchor
                )
                obs_mask[batch_index, agent_index] = valid_obs
                last_position[batch_index, agent_index] = anchor
                agent_mask[batch_index, agent_index] = True
                target_agent[batch_index, agent_index] = bool(
                    obj.get("target_agent", True)
                )
                class_name = obj.get(
                    "agent_class",
                    obj.get("class", UNKNOWN),
                )
                agent_types[batch_index, agent_index] = self._agent_type_ids.get(
                    str(class_name),
                    self._agent_type_ids[UNKNOWN],
                )
                if "future_traj" in processed:
                    future_relative[batch_index, agent_index] = processed[
                        "future_traj"
                    ]
                    future_mask[batch_index, agent_index] = processed[
                        "future_mask"
                    ]
                valid_indices.append(agent_index)
            valid_indices_by_scene.append(valid_indices)

        target_slot_mask = agent_mask & target_agent
        target_centers = last_position.unsqueeze(-2).unsqueeze(-2)
        source_points = obs_world.unsqueeze(1)
        relative_points = source_points - target_centers
        starts = relative_points[..., :-1, :]
        ends = relative_points[..., 1:, :]
        agent_vectors = torch.cat([starts, ends], dim=-1)
        consecutive_mask = obs_mask[..., :-1] & obs_mask[..., 1:]
        agent_vector_mask = (
            consecutive_mask.unsqueeze(1)
            & agent_mask.unsqueeze(1).unsqueeze(-1)
            & target_slot_mask.unsqueeze(-1).unsqueeze(-1)
        )
        agent_vectors = agent_vectors * agent_vector_mask.unsqueeze(-1).to(
            dtype=agent_vectors.dtype
        )
        scene_agent_types = agent_types.unsqueeze(1).expand(
            batch_size,
            max_agents,
            max_agents,
        )
        target_indicator = torch.eye(
            max_agents,
            dtype=torch.bool,
        ).unsqueeze(0).expand(batch_size, -1, -1)
        target_indicator = target_indicator & target_slot_mask.unsqueeze(-1)
        target_indices = torch.arange(max_agents).unsqueeze(0).expand(
            batch_size,
            -1,
        )
        agent_identifiers = self._minimum_start_coordinates(
            agent_vectors,
            agent_vector_mask,
        )

        map_shape = (
            batch_size,
            max_agents,
            self.map_preprocessor.max_polylines,
            self.map_preprocessor.max_vectors,
        )
        map_vectors = torch.zeros(*map_shape, 4)
        vector_mask = torch.zeros(*map_shape, dtype=torch.bool)
        polyline_mask = torch.zeros(*map_shape[:3], dtype=torch.bool)
        polyline_types = torch.zeros(*map_shape[:3], dtype=torch.long)
        map_positions = torch.zeros(*map_shape[:3], 2)

        for batch_index, valid_indices in enumerate(valid_indices_by_scene):
            if not valid_indices:
                continue
            sample = samples[batch_index] if batch_index < len(samples) else {}
            if not isinstance(sample, dict) or sample.get("map_data") is None:
                continue
            valid_objects = [scenes[batch_index][index] for index in valid_indices]
            features = self.map_preprocessor.process_sample(
                sample,
                objects=valid_objects,
            )
            for local_index, agent_index in enumerate(valid_indices):
                if not target_slot_mask[batch_index, agent_index]:
                    continue
                map_vectors[batch_index, agent_index] = features[
                    "map_vectors"
                ][local_index]
                vector_mask[batch_index, agent_index] = features[
                    "vector_mask"
                ][local_index]
                polyline_mask[batch_index, agent_index] = features[
                    "polyline_mask"
                ][local_index]
                polyline_types[batch_index, agent_index] = features[
                    "polyline_types"
                ][local_index]
                map_positions[batch_index, agent_index] = features[
                    "map_positions"
                ][local_index]

        map_identifiers = self._minimum_start_coordinates(
            map_vectors,
            vector_mask,
        )
        training_mask = (
            future_mask
            & target_slot_mask.unsqueeze(-1)
        )
        model_input = {
            "agent_vectors": agent_vectors,
            "agent_vector_mask": agent_vector_mask,
            "agent_types": scene_agent_types,
            "target_indicator": target_indicator,
            "target_indices": target_indices,
            "target_agent": target_slot_mask,
            "agent_identifiers": agent_identifiers,
            "map_vectors": map_vectors,
            "vector_mask": vector_mask,
            "polyline_mask": polyline_mask,
            "polyline_types": polyline_types,
            "map_positions": map_positions,
            "map_identifiers": map_identifiers,
            "last_position": last_position,
        }
        model_output = {
            "target": future_relative,
            "mask": training_mask,
            "future_mask": future_mask,
            "last_position": last_position,
            "target_agent": target_slot_mask,
            "agent_mask": agent_mask,
        }
        model_batch = dict(batch)
        model_batch["input"] = model_input
        model_batch["output"] = model_output
        model_batch["metadata"] = {
            "sample_ids": batch.get("sample_ids", []),
            "scene_ids": batch.get("scene_ids", []),
            "selected_indices": selected_indices,
            "track_ids": [
                [obj.get("track_id") for obj in scene] for scene in scenes
            ],
            "num_agents": [len(scene) for scene in scenes],
        }
        return model_batch

    @staticmethod
    def _minimum_start_coordinates(vectors, vector_mask):
        starts = vectors[..., :2]
        masked = starts.masked_fill(
            ~vector_mask.unsqueeze(-1),
            torch.finfo(starts.dtype).max,
        )
        identifiers = masked.min(dim=-2).values
        valid = vector_mask.any(dim=-1).unsqueeze(-1)
        return torch.where(valid, identifiers, torch.zeros_like(identifiers))
