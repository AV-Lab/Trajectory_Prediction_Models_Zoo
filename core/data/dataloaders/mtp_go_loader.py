#!/usr/bin/env python3
"""Batch complete interaction scenes for MTP-GO."""

from torch.utils.data import DataLoader

from core.data.sensors.sensor_io import load_sensors_data


class MTPGOSceneLoader(DataLoader):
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
        self.load_sensors = bool(load_sensors)
        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self._collate_fn,
        )

    def __iter__(self):
        iterator = super().__iter__()
        track_iterator = getattr(self.dataset, "track_iterator", None)
        if callable(track_iterator):
            track_iterator(iterator)
        return iterator

    def _collate_fn(self, samples):
        """Load optional sensors and arrange complete MTP-GO scenes.

        Args:
            samples: MTP-GO scene samples selected by PyTorch's DataLoader.

        Returns:
            A model-facing batch preserving every graph agent.
        """
        samples = list(samples)
        if self.load_sensors:
            loaded_samples = []
            for sample in samples:
                sensors_data = sample.get("sensors_data")
                if sensors_data is None:
                    loaded_samples.append(sample)
                    continue
                loaded_sample = dict(sample)
                loaded_sample["sensors_data"] = load_sensors_data(sensors_data)
                loaded_samples.append(loaded_sample)
            samples = loaded_samples
        return self.arrange_samples(samples)

    @staticmethod
    def _sample_id(sample, batch_index):
        """Return the best available identifier for one MTP-GO scene.

        Args:
            sample: Canonical MTP-GO scene sample.
            batch_index: Position of the sample in the current batch.

        Returns:
            Stable sample or scenario identifier, with a generated fallback.
        """
        return (
            sample.get("sample_id")
            or sample.get("scenario_id")
            or f"sample_{batch_index}"
        )

    def _batch_metadata(self, samples):
        """Collect metadata aligned with the MTP-GO scene batch.

        Args:
            samples: MTP-GO scene samples in current batch order.

        Returns:
            Dictionary containing raw samples and aligned scene metadata.
        """
        return {
            "samples": samples,
            "sample_ids": [
                self._sample_id(sample, batch_index)
                for batch_index, sample in enumerate(samples)
            ],
            "scenario_ids": [sample.get("scenario_id") for sample in samples],
            "scene_ids": [sample.get("scene_id") for sample in samples],
            "ego_states": [sample.get("ego_state") for sample in samples],
            "sensors_data": [sample.get("sensors_data") for sample in samples],
            "map_data": [sample.get("map_data") for sample in samples],
            "metadata": [sample.get("metadata") for sample in samples],
        }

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
                    [bool(obj["target_agent"]) for obj in objects]
                    for objects in scenes
                ],
                "use_as_context": [
                    [bool(obj["use_as_context"]) for obj in objects]
                    for objects in scenes
                ],
                "use_as_past": [
                    [bool(obj["use_as_past"]) for obj in objects]
                    for objects in scenes
                ],
            }
        )
        return batch
