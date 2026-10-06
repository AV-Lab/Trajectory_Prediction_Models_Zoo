#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import json
import re
from pathlib import Path

from torch.utils.data import DataLoader

from core.data.sensors.sensor_io import load_sensors_data


class SceneLoader(DataLoader):
    """
    Preserve scene grouping and apply the configured agent-selection policy.

    Agents with trusted history are always retained. When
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
            include_context_agents: Whether agents marked ``use_as_context``
                are included in addition to agents with usable history.

        Returns:
            None.
        """
        self.include_context_agents = bool(include_context_agents)
        self.load_sensors = bool(load_sensors)
        self.cache_namespace = self._dataset_cache_namespace(dataset)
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

    @staticmethod
    def _dataset_cache_namespace(dataset):
        """Build a stable namespace without making the loader own caching."""
        source = dataset
        dataset_view = None
        visited = set()
        while (
            getattr(source, "dataset", None) is not None
            and id(source) not in visited
        ):
            if getattr(source, "view_id", None) is not None:
                dataset_view = {
                    "selection_id": source.selection_id,
                    "view_id": source.view_id,
                    "view": source.view_name,
                }
            visited.add(id(source))
            source = source.dataset
        if getattr(source, "view_id", None) is not None:
            dataset_view = {
                "selection_id": source.selection_id,
                "view_id": source.view_id,
                "view": source.view_name,
            }

        root = getattr(source, "root", None)
        split = getattr(source, "split", None)
        if root is None or split is None:
            return None

        root = Path(root).expanduser().resolve()
        source_path = root / f"{split}.pkl"
        source_state = None
        if source_path.is_file():
            stat = source_path.stat()
            source_state = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        dataset_name = getattr(
            source,
            "dataset_name",
            source.__class__.__name__,
        )
        sequence_config = {
            name: getattr(source, name, None)
            for name in (
                "obs_len",
                "pred_len",
                "min_obs_len",
                "min_pred_len",
                "sliding_window",
                "native_fps",
                "sample_fps",
                "load_map",
            )
        }
        payload = {
            "dataset_class": source.__class__.__qualname__,
            "dataset_name": str(dataset_name),
            "root": str(root),
            "split": str(split),
            "source_state": source_state,
            "sequence_config": sequence_config,
        }
        if getattr(source, "common_coordinates", False):
            payload["coordinates"] = {
                "common_coordinates": True,
                "source_profile": getattr(source, "coordinate_source_profile", None),
                "transform_version": getattr(source, "coordinate_transform_version", None),
            }
        if dataset_view is not None:
            payload["dataset_view"] = dataset_view
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        label = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "-",
            f"{dataset_name}-{split}",
        ).strip("-._")
        return f"{label or 'dataset'}-{digest}"

    def _collate_fn(self, samples):
        """Load optional sensors and arrange complete scene samples.

        Args:
            samples: Scene samples selected by PyTorch's DataLoader.

        Returns:
            A model-facing batch preserving scene grouping.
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
        """Return the best available identifier for one scene sample.

        Args:
            sample: Canonical scene sample.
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
        """Collect metadata aligned with the scene batch.

        Args:
            samples: Scene samples in current batch order.

        Returns:
            Dictionary containing raw samples and aligned scene metadata.
        """
        return {
            "samples": samples,
            "cache_namespace": self.cache_namespace,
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
                include = bool(obj["use_as_past"])
                if self.include_context_agents:
                    include = include or bool(
                        obj["use_as_context"]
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
        })
        return batch
