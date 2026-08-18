#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from torch.utils.data import Dataset

from .base_loader import BaseTrajectoryLoader


class TrackDatasetView(Dataset):
    """Expose every object trajectory in a scene dataset as one dataset item.

    TrajZoo datasets retain their unified scene-window contract: one dataset
    item contains scene metadata and an ``objects`` collection. Track models,
    however, require ``batch_size`` to count trajectories rather than scenes.
    This view provides that boundary without changing any dataset class.

    Args:
        dataset: Scene-window dataset whose items contain an ``objects`` list.

    Returns:
        A dataset with one parent-scene/trajectory pair per item.
    """

    def __init__(self, dataset):
        """Build the mapping from track indices to scene object indices.

        Args:
            dataset: Scene-window dataset to expose at track granularity.

        Returns:
            None.
        """
        self.scene_dataset = dataset
        self.track_index = []

        for sample_index in range(len(dataset)):
            sample = dataset[sample_index]
            if not isinstance(sample, dict):
                raise TypeError("Track datasets must return sample dictionaries.")
            objects = sample.get("objects", [])
            if not isinstance(objects, (list, tuple)):
                raise TypeError("Track dataset samples must contain an objects list.")
            self.track_index.extend(
                (sample_index, object_index)
                for object_index in range(len(objects))
            )

    def __len__(self):
        """Return the number of indexed object trajectories.

        Args:
            None.

        Returns:
            Number of tracks across all parent scene windows.
        """
        return len(self.track_index)

    def __getitem__(self, index):
        """Return one trajectory while preserving its scene metadata.

        Args:
            index: Track-level dataset index.

        Returns:
            A shallow copy of the parent scene sample whose ``objects`` list
            contains exactly the selected trajectory.
        """
        sample_index, object_index = self.track_index[int(index)]
        sample = self.scene_dataset[sample_index]
        item = dict(sample)
        item["objects"] = [sample["objects"][object_index]]
        return item


class TrackLoader(BaseTrajectoryLoader):
    """Batch individual object trajectories into the track layout."""

    layout = "track"

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle,
        num_workers,
        load_sensors,
    ):
        """Initialize a loader whose batch size counts trajectories.

        Args:
            dataset: Unified scene-window trajectory dataset.
            batch_size: Maximum number of tracks per batch.
            shuffle: Whether to shuffle track indices each epoch.
            num_workers: Number of data-loading worker processes.
            load_sensors: Whether to materialize referenced sensor data.

        Returns:
            None.
        """
        super().__init__(
            dataset=TrackDatasetView(dataset),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            load_sensors=load_sensors,
        )

    def arrange_samples(self, samples):
        """Collate track-level samples into one model-facing raw batch.

        Args:
            samples: Track-view samples, each containing exactly one object.

        Returns:
            Track-layout batch with a flat ``objects`` list and aligned scene
            and object metadata.
        """
        batch = self._batch_metadata(samples)
        objects = []
        sample_indices = []

        for sample_index, sample in enumerate(samples):
            sample_objects = sample.get("objects", [])
            if len(sample_objects) != 1:
                raise ValueError(
                    "TrackDatasetView samples must contain exactly one object."
                )
            item = dict(sample_objects[0])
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
