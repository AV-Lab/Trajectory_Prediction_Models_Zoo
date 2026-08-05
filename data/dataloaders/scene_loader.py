#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .base_loader import BaseTrajectoryLoader


class SceneLoader(BaseTrajectoryLoader):
    """
    Preserve scene grouping and apply the configured agent-selection policy.

    Prediction targets with trusted history are always retained. When
    ``include_context_agents`` is enabled, agents marked for contextual use
    are retained as well. The loader records their indices in the original
    sample so model outputs remain aligned with raw objects.
    """

    layout = "scene"

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle,
        num_workers,
        load_sensors,
        include_context_agents,
    ):
        """
        Initialize the scene loader.

        Args:
            dataset: Dataset yielding raw scene dictionaries.
            batch_size: Number of scenes per batch.
            shuffle: Whether to shuffle samples.
            num_workers: Number of data-loading worker processes.
            load_sensors: Whether referenced sensor data should be loaded.
            include_context_agents: Whether non-target agents marked
                ``use_as_context`` are included in addition to valid targets.

        Returns:
            None.
        """
        self.include_context_agents = bool(include_context_agents)
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            load_sensors=load_sensors,
        )

    def arrange_samples(self, samples):
        """
        Select agents and arrange raw samples into a scene-layout batch.

        Args:
            samples: Sequence of raw scene dictionaries.

        Returns:
            A scene-layout batch containing selected object lists, original
            object indices, counts, identifiers, and shared sample metadata.
        """
        batch = self._batch_metadata(samples)
        scenes = []
        selected_indices = []
        num_objects = []

        for sample_index, sample in enumerate(samples):
            objects = []
            indices = []
            raw_objects = sample.get("objects", [])
            num_objects.append(len(raw_objects))
            for object_index, obj in enumerate(raw_objects):
                include = (
                    bool(obj.get("target_agent", True))
                    and bool(obj.get("use_as_past", True))
                )
                if self.include_context_agents:
                    include = include or bool(
                        obj.get("use_as_context", False)
                    )
                if not include:
                    continue

                item = dict(obj)
                item["sample_index"] = sample_index
                item["sample_id"] = batch["sample_ids"][sample_index]
                item["scenario_id"] = batch["scenario_ids"][sample_index]
                item["scene_id"] = batch["scene_ids"][sample_index]
                objects.append(item)
                indices.append(object_index)
            scenes.append(objects)
            selected_indices.append(indices)

        batch.update({
            "layout": self.layout,
            "objects": scenes,
            "selected_indices": selected_indices,
            "num_objects": num_objects,
            "num_agents": [len(objects) for objects in scenes],
            "track_ids": [
                [obj.get("track_id") for obj in objects]
                for objects in scenes
            ],
            "class_names": [
                [
                    obj.get("agent_class", obj.get("class", "unknown"))
                    for obj in objects
                ]
                for objects in scenes
            ],
            "target_agent": [
                [bool(obj.get("target_agent", True)) for obj in objects]
                for objects in scenes
            ],
            "use_as_context": [
                [bool(obj.get("use_as_context", True)) for obj in objects]
                for objects in scenes
            ],
            "use_as_past": [
                [bool(obj.get("use_as_past", True)) for obj in objects]
                for objects in scenes
            ],
        })
        return batch
