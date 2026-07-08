#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .base_loader import BaseTrajectoryLoader


class SceneLoader(BaseTrajectoryLoader):
    """
    Preserve each scene sample and keep its raw objects grouped.
    """

    layout = "scene"

    def arrange_samples(self, samples):
        batch = self._batch_metadata(samples)
        scenes = []

        for sample_index, sample in enumerate(samples):
            objects = []
            for obj in sample.get("objects", []):
                item = dict(obj)
                item["sample_index"] = sample_index
                item["sample_id"] = batch["sample_ids"][sample_index]
                item["scenario_id"] = batch["scenario_ids"][sample_index]
                item["scene_id"] = batch["scene_ids"][sample_index]
                objects.append(item)
            scenes.append(objects)

        batch.update({
            "layout": self.layout,
            "objects": scenes,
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
        })
        return batch
