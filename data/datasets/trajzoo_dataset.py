#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
from pathlib import Path

from torch.utils.data import Dataset


class TrajZooDataset(Dataset):
    """
    Dataset for converted TrajZoo track data.

    The pickle stores frame-level samples. This class groups frames by source
    scene, applies obs_len and pred_len at runtime, and returns the unified
    one-frame scene sample dict expected by SceneLoader.
    """

    FRAME_FORMAT = "trajzoo_frames_v1"
    LEGACY_SCENE_FORMAT = "trajzoo_tracks_v1"
    SUPPORTED_FORMATS = {FRAME_FORMAT, LEGACY_SCENE_FORMAT}

    def __init__(
        self,
        root,
        split,
        obs_len,
        pred_len,
        sliding_window=1,
        sample_obs_len=None,
        allow_partial_future=False,
        min_future_len=1,
    ):
        self.root = Path(root)
        self.split = split
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.sample_obs_len = self._resolve_sample_obs_len(sample_obs_len)
        self.min_obs = self.sample_obs_len - 1
        self.allow_partial_future = bool(allow_partial_future)
        self.min_future_len = self._resolve_min_future_len(min_future_len)
        self.has_future = True
        self.sliding_window = self._resolve_sliding_window(sliding_window)

        self.data_path = self._resolve_split_path(split)
        self.data = self._load_pickle(self.data_path)
        self.samples = self._build_samples()

    @staticmethod
    def _resolve_sliding_window(sliding_window):
        sliding_window = int(sliding_window)
        if sliding_window <= 0:
            raise ValueError("sliding_window must be positive.")
        return sliding_window

    def _resolve_sample_obs_len(self, sample_obs_len):
        if sample_obs_len is None:
            sample_obs_len = self.obs_len
        sample_obs_len = int(sample_obs_len)
        if sample_obs_len < 2:
            raise ValueError("sample_obs_len must be at least 2.")
        if sample_obs_len > self.obs_len:
            raise ValueError("sample_obs_len cannot be greater than obs_len.")
        return sample_obs_len

    def _resolve_min_future_len(self, min_future_len):
        min_future_len = int(min_future_len)
        if min_future_len < 1:
            raise ValueError("min_future_len must be at least 1.")
        if min_future_len > self.pred_len:
            raise ValueError("min_future_len cannot be greater than pred_len.")
        return min_future_len

    def _resolve_split_path(self, split):
        split = split.lower()
        aliases = {
            "val": ("val", "valid", "validation"),
            "valid": ("valid", "val", "validation"),
            "validation": ("validation", "valid", "val"),
        }

        candidates = aliases.get(split, (split,))
        for name in candidates:
            path = self.root / f"{name}.pkl"
            if path.is_file():
                return path

        expected = ", ".join(str(self.root / f"{name}.pkl") for name in candidates)
        raise FileNotFoundError(f"Could not find TrajZoo dataset split. Expected one of: {expected}")

    def _load_pickle(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)

        if data.get("format") not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported TrajZoo pickle format: {data.get('format')}")

        return data

    @staticmethod
    def _sample_sort_key(sample):
        metadata = sample.get("metadata") or {}
        if metadata.get("frame_index") is not None:
            return 0, int(metadata["frame_index"])

        frame = sample.get("frame")
        try:
            return 1, int(frame)
        except (TypeError, ValueError):
            return 2, str(frame)

    @staticmethod
    def _sequence_key(sample):
        metadata = sample.get("metadata") or {}
        return (
            metadata.get("source_scene_id")
            or sample.get("scenario_id")
            or sample.get("sample_id")
        )

    def _track_id(self, scene, obj):
        raw_id = obj.get("track_id", obj.get("object_id", obj.get("id")))
        metadata = scene.get("metadata") or {}
        source_agent_id = scene.get("agent_id", metadata.get("source_agent_id"))
        return f"{scene.get('scenario_id')}#{source_agent_id}#{raw_id}"

    def _center(self, obj):
        if "center" in obj:
            return obj["center"]
        if "x" in obj and "y" in obj:
            return [obj["x"], obj["y"]]
        raise ValueError(f"Object is missing center coordinates: {obj}")

    @staticmethod
    def _ego_state(frame, scene):
        ego_state = frame.get("ego_state", scene.get("ego_state"))
        if ego_state is not None:
            return ego_state

        ego_position = frame.get("ego_position", scene.get("ego_position"))
        if ego_position is None:
            return None

        return {"position": list(ego_position)}

    def _objects_by_track(self, scene, frame):
        objects = {}
        for obj in frame.get("objects", []):
            track_id = self._track_id(scene, obj)
            objects[track_id] = obj
        return objects

    @staticmethod
    def _object_state(obj):
        return obj.get("state") or {}

    def _heading(self, obj):
        state = self._object_state(obj)
        return obj.get("heading", state.get("heading", state.get("yaw")))

    def _velocity(self, obj):
        state = self._object_state(obj)
        return obj.get("velocity", state.get("velocity"))

    def _build_object(self, scene, frame_objects, track_id, past_indices, current_idx, future_indices):
        current_obj = frame_objects[current_idx][track_id]
        current_state = self._object_state(current_obj)
        class_name = current_obj.get("agent_class", current_obj.get("class", current_obj.get("label", "unknown")))
        target_agent = bool(current_obj.get("target_agent", True))
        use_as_context = target_agent or bool(current_obj.get("use_as_context", True))

        return {
            "track_id": track_id,
            "agent_class": class_name,
            "target_agent": target_agent,
            "use_as_context": use_as_context,
            "use_as_past": bool(current_obj.get("use_as_past", True)),
            "past_traj": [
                self._center(frame_objects[idx][track_id])
                for idx in past_indices
            ],
            "past_heading": [
                self._heading(frame_objects[idx][track_id])
                for idx in past_indices
            ],
            "past_velocity": [
                self._velocity(frame_objects[idx][track_id])
                for idx in past_indices
            ],
            "current_state": {
                "center": self._center(current_obj),
                "bbox": current_obj.get("bbox"),
                "heading": self._heading(current_obj),
                "velocity": self._velocity(current_obj),
                "z": current_state.get("z"),
                "size": current_state.get("size"),
                "state": current_state,
            },
            "future_traj": [
                self._center(frame_objects[idx][track_id])
                for idx in future_indices
            ],
            "future_heading": [
                self._heading(frame_objects[idx][track_id])
                for idx in future_indices
            ],
            "future_velocity": [
                self._velocity(frame_objects[idx][track_id])
                for idx in future_indices
            ],
            "metadata": {
                "class": class_name,
            },
        }

    def _build_scene_samples(self, scene):
        frames = list(scene.get("frames", []))
        required_future_len = self.min_future_len if self.allow_partial_future else self.pred_len
        if len(frames) < self.sample_obs_len + required_future_len:
            return []

        frame_objects = [
            self._objects_by_track(scene, frame)
            for frame in frames
        ]

        samples = []
        last_current_idx = len(frames) - required_future_len - 1

        for current_idx in range(self.min_obs, last_current_idx + 1, self.sliding_window):
            past_indices = range(current_idx - self.min_obs, current_idx)
            future_stop = min(len(frames), current_idx + self.pred_len + 1)
            future_indices = range(current_idx + 1, future_stop)

            objects = []
            for track_id in sorted(frame_objects[current_idx].keys()):
                needed_indices = list(past_indices) + [current_idx]
                if any(track_id not in frame_objects[idx] for idx in needed_indices):
                    continue

                object_future_indices = self._object_future_indices(frame_objects, track_id, future_indices)
                if object_future_indices is None:
                    continue

                objects.append(
                    self._build_object(
                        scene=scene,
                        frame_objects=frame_objects,
                        track_id=track_id,
                        past_indices=past_indices,
                        current_idx=current_idx,
                        future_indices=object_future_indices,
                    )
                )

            if not objects:
                continue

            frame = frames[current_idx]
            frame_id = frame.get("frame", current_idx)
            scene_metadata = scene.get("metadata") or {}
            frame_metadata = frame.get("metadata") or {}
            scene_id = (
                scene.get("sample_id")
                or scene.get("scene_id")
                or scene_metadata.get("source_scene_id")
                or scene.get("scenario_id")
            )
            agent_id = scene.get("agent_id", scene_metadata.get("source_agent_id"))
            samples.append({
                "sample_id": (
                    f"{self.data.get('dataset', 'trajzoo')}_{self.split}_"
                    f"{scene_id}_{frame_id}"
                ),
                "scenario_id": scene.get("scenario_id"),
                "frame": frame_id,
                "ego_state": self._ego_state(frame, scene),
                "sensors_data": frame.get("sensors_data"),
                "map_data": frame.get("map_data"),
                "metadata": {
                    "dataset": self.data.get("dataset", "trajzoo"),
                    "source_scene_id": scene_id,
                    "source_agent_id": agent_id,
                    **scene_metadata,
                    **frame_metadata,
                },
                "objects": objects,
            })

        return samples

    def _object_future_indices(self, frame_objects, track_id, candidate_indices):
        if not self.allow_partial_future:
            future_indices = list(candidate_indices)
            if len(future_indices) != self.pred_len:
                return None
            if any(track_id not in frame_objects[idx] for idx in future_indices):
                return None
            return future_indices

        future_indices = []
        for idx in candidate_indices:
            if track_id not in frame_objects[idx]:
                break
            future_indices.append(idx)
            if len(future_indices) >= self.pred_len:
                break
        if len(future_indices) < self.min_future_len:
            return None
        return future_indices

    def _build_samples_from_frame_records(self):
        grouped = {}
        for sample in self.data.get("samples", []):
            key = self._sequence_key(sample)
            grouped.setdefault(key, []).append(sample)

        samples = []
        for key, frames in grouped.items():
            frames = sorted(frames, key=self._sample_sort_key)
            first = frames[0]
            metadata = dict(first.get("metadata") or {})
            metadata.setdefault("source_scene_id", key)

            scene = {
                "sample_id": key,
                "scenario_id": first.get("scenario_id"),
                "metadata": metadata,
                "frames": frames,
            }
            samples.extend(self._build_scene_samples(scene))

        return samples

    def _build_samples(self):
        if self.data.get("format") == self.FRAME_FORMAT:
            return self._build_samples_from_frame_records()

        samples = []
        for scene in self.data.get("scenes", []):
            samples.extend(self._build_scene_samples(scene))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
