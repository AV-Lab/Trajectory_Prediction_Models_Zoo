#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from .categories import UNKNOWN, to_canonical


@dataclass(frozen=True, slots=True)
class _SDDAnnotation:
    center: tuple
    bbox_xyxy: tuple
    raw_class: str
    occluded: bool
    generated: bool


class SDDDataset(BaseTrajectoryDataset):
    """
    Native reader for Stanford Drone Dataset trajectory annotations.

    The raw root has eight physical scene directories, each containing several
    ``videoN`` recordings. A video is one TrajZoo scenario. This reader uses the
    TrajZoo scene-held-out protocol: ``fold`` names the test scene, the next
    scene in ``SCENES`` is validation, and the other six scenes are training.

    Annotation rows have ten fields::

        track_id x_min y_min x_max y_max frame lost occluded generated label

    Lost annotations are unavailable and excluded. Occluded and generated
    annotations remain usable because they carry valid source trajectories.
    Positions are bounding-box centers in reference-image pixels; no metric
    conversion is claimed. Every ``frame_step`` source frames become one model
    timestep, with the default 12-frame interval giving 2.5 Hz from 30 FPS.

    SDD has no focal-agent designation. Every track covering the requested
    observation/future window uses::

        target_agent=True, use_as_context=True, use_as_past=True

    Raw labels are preserved in metadata and normalized exclusively through
    the shared canonical category mapping.
    """

    SCENES = (
        "bookstore",
        "coupa",
        "deathCircle",
        "gates",
        "hyang",
        "little",
        "nexus",
        "quad",
    )
    SPLITS = ("train", "val", "test")
    SOURCE_FPS = 30.0
    DEFAULT_FRAME_STEP = 12

    def __init__(
        self,
        root,
        fold,
        split,
        obs_len,
        pred_len,
        frame_step=DEFAULT_FRAME_STEP,
        scenario_ids=None,
        max_scenarios=None,
        load_map=False,
        **kwargs,
    ):
        """
        Load one scene-held-out SDD fold.

        ``fold`` is the test scene. The next scene in ``SCENES`` is validation;
        the remaining six scenes are training. Every video directory is one
        scenario. Coordinates are bounding-box centers in source-image pixels.

        Args:
            root (str or Path): Directory containing the eight SDD scene folders.
            fold (str): Physical scene held out for testing.
            split (str): train, val, or test.
            obs_len (int): Full observation length including current.
            pred_len (int): Prediction horizon in sampled frames.
            frame_step (int): Source-frame interval. Twelve gives 2.5 Hz.
            scenario_ids (Iterable[str] or None): Optional ``scene/video`` filter.
            max_scenarios (int or None): Optional cap on selected videos.
            load_map (bool): Must remain False; this download has no vector map.
            **kwargs: Forwarded to ``BaseTrajectoryDataset``.
        """
        super().__init__(obs_len=obs_len, pred_len=pred_len, **kwargs)

        self.root = Path(root)
        self.fold = self._resolve_scene(fold)
        self.split = str(split).strip().lower()
        if self.split not in self.SPLITS:
            raise ValueError(f"Unknown SDD split {split!r}. Expected one of: {list(self.SPLITS)}.")
        if load_map:
            raise ValueError("SDD does not provide vector map data.")

        self.frame_step = int(frame_step)
        if self.frame_step <= 0:
            raise ValueError("frame_step must be positive.")
        self.time_step_seconds = self.frame_step / self.SOURCE_FPS
        self.max_scenarios = self._resolve_max_scenarios(max_scenarios)
        self.scenario_ids = (
            {str(value) for value in scenario_ids}
            if scenario_ids is not None
            else None
        )
        self.has_future = True

        video_specs = self._resolve_video_specs()
        video_specs = self.select_fraction(video_specs)
        if self.max_scenarios is not None:
            video_specs = video_specs[:self.max_scenarios]

        self.scenarios = [self._load_scenario(spec) for spec in video_specs]
        self.samples = self._build_index()

    @classmethod
    def _resolve_scene(cls, scene):
        """Resolve a scene case-insensitively to its canonical directory name."""
        normalized = str(scene).strip().lower()
        matches = [name for name in cls.SCENES if name.lower() == normalized]
        if not matches:
            raise ValueError(f"Unknown SDD fold {scene!r}. Expected one of: {list(cls.SCENES)}.")
        return matches[0]

    @staticmethod
    def _resolve_max_scenarios(max_scenarios):
        """Validate an optional positive cap on selected videos."""
        if max_scenarios is None:
            return None
        value = int(max_scenarios)
        if value <= 0:
            raise ValueError("max_scenarios must be positive.")
        return value

    @property
    def validation_scene(self):
        """Return the deterministic scene held out for validation in this fold."""
        fold_index = self.SCENES.index(self.fold)
        return self.SCENES[(fold_index + 1) % len(self.SCENES)]

    @property
    def split_scenes(self):
        """Return the physical scenes belonging to the configured partition."""
        if self.split == "test":
            return (self.fold,)
        if self.split == "val":
            return (self.validation_scene,)
        return tuple(
            scene
            for scene in self.SCENES
            if scene not in {self.fold, self.validation_scene}
        )

    def _resolve_video_specs(self):
        """Discover and validate the selected complete-video scenarios."""
        specs = []
        for scene in self.split_scenes:
            scene_path = self.root / scene
            if not scene_path.is_dir():
                raise FileNotFoundError(f"Missing SDD scene directory: {scene_path}")
            for video_path in sorted(scene_path.glob("video*"), key=self._video_sort_key):
                if not video_path.is_dir():
                    continue
                scenario_id = f"{scene}/{video_path.name}"
                if self.scenario_ids is not None and scenario_id not in self.scenario_ids:
                    continue
                annotations_path = video_path / "annotations.txt"
                if not annotations_path.is_file():
                    raise FileNotFoundError(f"Missing SDD annotations: {annotations_path}")
                specs.append({
                    "scenario_id": scenario_id,
                    "scene_name": scene,
                    "video_name": video_path.name,
                    "annotations_path": annotations_path,
                    "reference_image": video_path / "reference.jpg",
                })
        if not specs:
            raise ValueError(f"No SDD videos selected for fold={self.fold!r}, split={self.split!r}.")
        return specs

    @staticmethod
    def _video_sort_key(path):
        suffix = path.name.removeprefix("video")
        return (int(suffix) if suffix.isdigit() else math.inf, path.name)

    def _load_scenario(self, spec):
        """Parse and retain only visible annotations on sampled source frames."""
        frames = {}
        min_frame = None
        max_frame = None
        path = spec["annotations_path"]

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 10:
                    raise ValueError(
                        f"Expected ten SDD columns in {path} at line {line_number}, "
                        f"found {len(fields)}."
                    )

                track_id = self._parse_int(fields[0], "track_id", path, line_number)
                frame_id = self._parse_int(fields[5], "frame", path, line_number)
                lost = self._parse_flag(fields[6], "lost", path, line_number)
                min_frame = frame_id if min_frame is None else min(min_frame, frame_id)
                max_frame = frame_id if max_frame is None else max(max_frame, frame_id)

                if lost or frame_id % self.frame_step != 0:
                    continue

                x_min = self._parse_float(fields[1], "x_min", path, line_number)
                y_min = self._parse_float(fields[2], "y_min", path, line_number)
                x_max = self._parse_float(fields[3], "x_max", path, line_number)
                y_max = self._parse_float(fields[4], "y_max", path, line_number)
                if x_max < x_min or y_max < y_min:
                    raise ValueError(f"Invalid SDD bounding box in {path} at line {line_number}.")

                raw_class = fields[9].strip().strip('"')
                canonical_class = to_canonical(raw_class, "sdd")
                if canonical_class == UNKNOWN:
                    raise ValueError(
                        f"Unknown SDD label {raw_class!r} in {path} at line {line_number}."
                    )

                frame = frames.setdefault(frame_id, {})
                if track_id in frame:
                    raise ValueError(
                        f"Duplicate SDD track {track_id} at frame {frame_id} in {path}."
                    )
                frame[track_id] = _SDDAnnotation(
                    center=((x_min + x_max) * 0.5, (y_min + y_max) * 0.5),
                    bbox_xyxy=(x_min, y_min, x_max, y_max),
                    raw_class=raw_class,
                    occluded=self._parse_flag(fields[7], "occluded", path, line_number),
                    generated=self._parse_flag(fields[8], "generated", path, line_number),
                )

        if min_frame is None or max_frame is None:
            raise ValueError(f"SDD annotation file is empty: {path}")

        first_frame = min_frame + (-min_frame % self.frame_step)
        frame_ids = list(range(first_frame, max_frame + 1, self.frame_step))
        scenario = dict(spec)
        scenario.update({
            "frame_ids": frame_ids,
            "frames": frames,
        })
        return scenario

    @staticmethod
    def _parse_int(raw_value, field_name, path, line_number):
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {field_name} in {path} at line {line_number}: {raw_value!r}."
            ) from exc
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(
                f"{field_name} must be integer-valued in {path} at line {line_number}."
            )
        return int(value)

    @staticmethod
    def _parse_float(raw_value, field_name, path, line_number):
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {field_name} in {path} at line {line_number}: {raw_value!r}."
            ) from exc
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite in {path} at line {line_number}.")
        return value

    @classmethod
    def _parse_flag(cls, raw_value, field_name, path, line_number):
        value = cls._parse_int(raw_value, field_name, path, line_number)
        if value not in {0, 1}:
            raise ValueError(f"{field_name} must be 0 or 1 in {path} at line {line_number}.")
        return bool(value)

    def _build_index(self):
        """Build lightweight sample references without duplicating trajectories."""
        samples = []
        for scenario_index, scenario in enumerate(self.scenarios):
            frame_ids = scenario["frame_ids"]
            frames = scenario["frames"]
            for current_index in self.window_current_indices(len(frame_ids)):
                future_indices = self.future_indices(len(frame_ids), current_index)
                if future_indices is None:
                    continue
                past_indices = self.past_indices(current_index)
                current_frame = frame_ids[current_index]
                track_ids = [
                    track_id
                    for track_id in sorted(frames.get(current_frame, {}))
                    if self._track_is_eligible(
                        track_id,
                        frames,
                        frame_ids,
                        past_indices,
                        current_index,
                        future_indices,
                    )
                ]
                if track_ids:
                    samples.append({
                        "scenario_id": scenario["scenario_id"],
                        "scene_id": str(current_frame),
                        "scenario_index": scenario_index,
                        "current_index": current_index,
                        "past_indices": past_indices,
                        "future_indices": future_indices,
                        "track_ids": track_ids,
                    })
        return samples

    def _track_is_eligible(
        self,
        track_id,
        frames,
        frame_ids,
        past_indices,
        current_index,
        future_indices,
    ):
        """Return whether one track covers the protocol-required window."""
        observation_indices = [*past_indices, current_index]
        if any(track_id not in frames.get(frame_ids[index], {}) for index in observation_indices):
            return False

        available_future = 0
        for index in future_indices:
            if track_id not in frames.get(frame_ids[index], {}):
                break
            available_future += 1
        required = self.min_future_len if self.allow_partial_future else self.pred_len
        return available_future >= required

    def _build_sample(self, sample_ref):
        """Materialize one indexed window into the unified scene contract."""
        scenario = self.scenarios[sample_ref["scenario_index"]]
        frame_ids = scenario["frame_ids"]
        frames = scenario["frames"]
        current_index = sample_ref["current_index"]
        current_frame = frame_ids[current_index]
        past_frames = [frame_ids[index] for index in sample_ref["past_indices"]]
        requested_future = [frame_ids[index] for index in sample_ref["future_indices"]]

        objects = [
            self._build_object(
                track_id,
                frames,
                past_frames,
                current_frame,
                requested_future,
            )
            for track_id in sample_ref["track_ids"]
        ]
        reference_image = scenario["reference_image"]
        sensors_data = {"image": str(reference_image)} if reference_image.is_file() else None
        return {
            "sample_id": f"sdd_{self.fold}_{self.split}_{scenario['scenario_id']}_{current_frame}",
            "scenario_id": scenario["scenario_id"],
            "scene_id": str(current_frame),
            "ego_state": None,
            "sensors_data": sensors_data,
            "map_data": None,
            "metadata": {
                "dataset": "sdd",
                "fold": self.fold,
                "split": self.split,
                "scene_name": scenario["scene_name"],
                "video_name": scenario["video_name"],
                "frame_id": current_frame,
                "frame_step": self.frame_step,
                "source_fps": self.SOURCE_FPS,
                "time_step_seconds": self.time_step_seconds,
                "coordinate_frame": "reference_image",
                "distance_unit": "pixels",
            },
            "objects": objects,
        }

    @staticmethod
    def _build_object(track_id, frames, past_frames, current_frame, future_frames):
        """Build one target/context object from sampled annotation records."""
        kept_future = []
        for frame_id in future_frames:
            if track_id not in frames.get(frame_id, {}):
                break
            kept_future.append(frame_id)

        current = frames[current_frame][track_id]
        raw_class = current.raw_class
        return {
            "track_id": str(track_id),
            "agent_class": to_canonical(raw_class, "sdd"),
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [list(frames[frame_id][track_id].center) for frame_id in past_frames],
            "past_heading": [None for _ in past_frames],
            "past_velocity": [None for _ in past_frames],
            "current_state": {
                "center": list(current.center),
                "heading": None,
                "velocity": None,
                "bbox": {"xyxy": list(current.bbox_xyxy)},
            },
            "future_traj": [list(frames[frame_id][track_id].center) for frame_id in kept_future],
            "future_heading": [None for _ in kept_future],
            "future_velocity": [None for _ in kept_future],
            "metadata": {
                "raw_class": raw_class,
                "occluded": current.occluded,
                "generated": current.generated,
            },
        }

    def __getitem__(self, index):
        """Return one tagged unified SDD scene sample."""
        return self._apply_trajectory_tags(self._build_sample(self.samples[index]))
