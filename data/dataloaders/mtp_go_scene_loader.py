#!/usr/bin/env python3
"""Batch complete interaction scenes for MTP-GO."""

from .base_loader import BaseTrajectoryLoader


class MTPGOSceneLoader(BaseTrajectoryLoader):
    """Preserve complete scenes for MTP-GO graph construction.

    This loader keeps each scene's targets and context agents together for the
    MTP-GO graph preprocessor.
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
        """Initialize scene batching.

        Args:
            dataset: Dataset yielding preselected focal graph dictionaries.
            batch_size: Number of scenes per batch.
            shuffle: Whether scenes are shuffled.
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
        """Arrange complete scenes into the standard scene-layout contract.

        Args:
            samples: Sequence of canonical scene dictionaries.

        Returns:
            Scene-layout batch preserving every scene agent.
        """
        batch = self._batch_metadata(samples)
        scenes = [list(sample.get("objects", [])) for sample in samples]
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
