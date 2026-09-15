#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
from torch.utils.data import DataLoader


def _return_scene(sample):
    """Return one scene unchanged when automatic batching is disabled.

    Args:
        sample: Canonical scene sample loaded by a worker.

    Returns:
        The same scene sample without tensor conversion or collation.
    """
    return sample


class TrackLoader:
    """Stream scene objects into fixed-size independent-track batches.

    The source dataset retains the canonical scene-window contract. This loader
    reads every scene once per epoch, keeps objects whose ``use_as_past`` flag
    is true, and buffers those tracks until ``batch_size`` is reached. Map,
    sensor, ego, and surrounding-agent context are intentionally excluded; a
    model requiring any scene context must use ``SceneLoader`` instead. An
    optional track sampler filters epoch membership before this same buffering.
    """

    layout = "track"

    def __init__(
        self,
        dataset,
        batch_size,
        shuffle,
        num_workers,
        track_sampler=None,
        require_stable_ids=False,
    ):
        """Initialize buffered track batching over a scene dataset.

        Args:
            dataset: Dataset yielding canonical scene-window dictionaries.
            batch_size: Maximum number of independent tracks per output batch.
            shuffle: Whether to shuffle scene and within-scene track order.
            num_workers: Number of worker processes used to load scenes.
            track_sampler: Optional epoch selection over stable track-window IDs.
            require_stable_ids: Reject scenes without a real sample_id, including
                during the assignment pass before a sampler has been attached.

        Returns:
            None.
        """
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.num_workers = int(num_workers)
        self.track_sampler = track_sampler
        self.require_stable_ids = bool(require_stable_ids) or track_sampler is not None
        self._known_num_batches = None
        self._validate_parameters()

        self._scene_loader = DataLoader(
            dataset,
            batch_size=None,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            collate_fn=_return_scene,
        )

    def _validate_parameters(self):
        """Validate track-loader configuration.

        Args:
            None.

        Returns:
            None.
        """
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")

    def __iter__(self):
        """Yield buffered batches while loading every source scene once.

        Args:
            None.

        Yields:
            Track-layout dictionaries containing at most ``batch_size`` tracks.
        """
        buffer = []
        num_batches = 0
        if self.track_sampler is not None:
            self.track_sampler.start_iteration()

        scene_iterator = iter(self._scene_loader)
        track_iterator = getattr(self.dataset, "track_iterator", None)
        if callable(track_iterator):
            track_iterator(scene_iterator)
        for sample in scene_iterator:
            if not isinstance(sample, dict):
                raise TypeError("Track datasets must return sample dictionaries.")
            if self.require_stable_ids:
                sample_id = sample.get("sample_id")
                if sample_id is None or not str(sample_id):
                    raise ValueError("Track sampling requires a non-empty source sample_id.")

            objects = sample.get("objects", [])
            if not isinstance(objects, (list, tuple)):
                raise TypeError("Track dataset samples must contain an objects list.")

            eligible_objects = [
                obj for obj in objects
                if bool(obj["use_as_past"])
            ]
            if self.track_sampler is not None:
                eligible_objects = [
                    obj for obj in eligible_objects
                    if self.track_sampler.accept(sample["sample_id"], obj)
                ]
            if self.shuffle and len(eligible_objects) > 1:
                order = torch.randperm(len(eligible_objects)).tolist()
                eligible_objects = [eligible_objects[index] for index in order]

            buffer.extend((sample, obj) for obj in eligible_objects)
            while len(buffer) >= self.batch_size:
                records = buffer[:self.batch_size]
                del buffer[:self.batch_size]
                num_batches += 1
                yield self._build_batch(records)

        if self.track_sampler is not None:
            self.track_sampler.finish_iteration()
        if buffer:
            num_batches += 1
            yield self._build_batch(buffer)

        self._known_num_batches = num_batches

    def set_epoch(self, epoch):
        """Select an explicit sampling epoch without advancing it on iteration."""
        if self.track_sampler is not None:
            self.track_sampler.set_epoch(epoch)

    def __len__(self):
        """Return the selected count, or the ordinary loader's observed count.

        Args:
            None.

        Returns:
            Number of batches emitted by a complete epoch.

        Raises:
            TypeError: Without sampling, before the first complete iteration:
                determining the track count requires reading all scenes.
        """
        if self.track_sampler is not None:
            return (self.track_sampler.num_selected + self.batch_size - 1) // self.batch_size
        if self._known_num_batches is None:
            raise TypeError(
                "TrackLoader length is unknown until its first complete epoch."
            )
        return self._known_num_batches

    def _build_batch(self, records):
        """Convert buffered scene/object pairs into one track-layout batch.

        Args:
            records: Ordered ``(scene_sample, object)`` pairs.

        Returns:
            Dictionary containing independent tracks and their identifiers.
        """
        objects = []
        sample_ids = []
        scenario_ids = []
        scene_ids = []

        for batch_index, (sample, source_object) in enumerate(records):
            sample_id = sample["sample_id"] if self.require_stable_ids else (
                sample.get("sample_id")
                or sample.get("scenario_id")
                or f"sample_{batch_index}"
            )
            scenario_id = sample.get("scenario_id")
            scene_id = sample.get("scene_id")

            obj = dict(source_object)
            obj["sample_index"] = batch_index
            obj["sample_id"] = sample_id
            obj["scenario_id"] = scenario_id
            obj["scene_id"] = scene_id
            objects.append(obj)
            sample_ids.append(sample_id)
            scenario_ids.append(scenario_id)
            scene_ids.append(scene_id)

        return {
            "layout": self.layout,
            "objects": objects,
            "sample_ids": sample_ids,
            "scenario_ids": scenario_ids,
            "scene_ids": scene_ids,
            "track_ids": [obj.get("track_id") for obj in objects],
            "class_names": [
                obj.get("agent_class", obj.get("class", "unknown"))
                for obj in objects
            ],
        }
