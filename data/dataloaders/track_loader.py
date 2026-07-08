#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .base_loader import BaseTrajectoryLoader


class TrackLoader(BaseTrajectoryLoader):
    """
    Flatten each batch of scene samples into one raw object list.
    """

    layout = "track"

    def arrange_samples(self, samples):
        batch = self._batch_metadata(samples)
        objects = []
        sample_indices = []

        for sample_index, sample in enumerate(samples):
            for obj in sample.get("objects", []):
                item = dict(obj)
                item["sample_index"] = sample_index
                item["sample_id"] = batch["sample_ids"][sample_index]
                item["scenario_id"] = batch["scenario_ids"][sample_index]
                item["scene_id"] = batch["scene_ids"][sample_index]
                objects.append(item)
                sample_indices.append(sample_index)

        batch.update({
            "layout": self.layout,
            "objects": objects,
            "sample_indices": sample_indices,
            "track_ids": [obj.get("track_id") for obj in objects],
            "class_names": [
                obj.get("agent_class", obj.get("class", "unknown"))
                for obj in objects
            ],
            "target_agent": [
                bool(obj.get("target_agent", True))
                for obj in objects
            ],
            "use_as_context": [
                bool(obj.get("use_as_context", True))
                for obj in objects
            ],
        })
        return batch
