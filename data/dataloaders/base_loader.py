#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from torch.utils.data import DataLoader

from data.sensors.sensor_io import load_sensors_data


class BaseTrajectoryLoader(DataLoader):
    """
    Shared DataLoader wrapper for TrajZoo raw samples.

    The loader owns runtime batching and optional sensor materialization. It
    does not call trajectory/map/interaction preprocessors and does not build
    model tensors; models own that through their preprocessing step.
    """

    layout = None

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle,
        num_workers,
        load_sensors,
    ):
        self.load_sensors = bool(load_sensors)
        self._validate_parameters()

        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self._collate_fn,
        )

    def _validate_parameters(self):
        """Validate configured loader parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.layout is None:
            raise ValueError("Subclasses must define a batching layout.")

    def _collate_fn(self, samples):
        samples = list(samples)
        if self.load_sensors:
            samples = [self._load_sample_sensors(sample) for sample in samples]
        return self.arrange_samples(samples)

    def arrange_samples(self, samples):
        raise NotImplementedError("Subclasses must implement arrange_samples.")

    @staticmethod
    def _load_sample_sensors(sample):
        sensors_data = sample.get("sensors_data")
        if sensors_data is None:
            return sample

        loaded_sample = dict(sample)
        loaded_sample["sensors_data"] = load_sensors_data(sensors_data)
        return loaded_sample

    @staticmethod
    def _sample_id(sample, batch_index):
        return (
            sample.get("sample_id")
            or sample.get("scenario_id")
            or f"sample_{batch_index}"
        )

    def _batch_metadata(self, samples):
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
