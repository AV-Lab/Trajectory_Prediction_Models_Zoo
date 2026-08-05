#!/usr/bin/env python3
"""Batch already-indexed focal-agent scenes for MTP-GO."""

from .base_loader import BaseTrajectoryLoader


class MTPGOSceneLoader(BaseTrajectoryLoader):
    """Preserve LevelX focal graphs without applying generic target filtering.

    The ``levelx_mtp_go`` dataset alias constructs one focal graph per item.
    This loader keeps its focal target and context neighbors together so its
    configured batch size counts focal graphs, matching the official training
    protocol.
    """

    layout = "scene"

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle,
        num_workers,
        load_sensors,
    ):
        """Initialize focal-graph batching.

        Args:
            dataset: Dataset yielding preselected focal graph dictionaries.
            batch_size: Number of focal graphs per batch.
            shuffle: Whether focal graphs are shuffled.
            num_workers: Number of data-loading worker processes.
            load_sensors: Whether referenced sensors are materialized.

        Returns:
            None.
        """
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            load_sensors=load_sensors,
        )

    def arrange_samples(self, samples):
        """Arrange focal graphs into the standard scene-layout contract.

        Args:
            samples: Sequence of focal graph dictionaries.

        Returns:
            Scene-layout batch preserving every preselected graph node.
        """
        batch = self._batch_metadata(samples)
        scenes = [list(sample.get("objects", [])) for sample in samples]
        for objects in scenes:
            if not objects or not bool(objects[0].get("target_agent", False)):
                raise ValueError(
                    "mtp_go_scene requires dataset items with a focal target first."
                )
        batch.update(
            {
                "layout": self.layout,
                "objects": scenes,
                "selected_indices": [
                    [
                        int(obj.get("source_object_index", index))
                        for index, obj in enumerate(objects)
                    ]
                    for objects in scenes
                ],
                "num_objects": [len(objects) for objects in scenes],
                "num_agents": [len(objects) for objects in scenes],
                "track_ids": [
                    [obj.get("track_id") for obj in objects] for objects in scenes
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
            }
        )
        return batch
