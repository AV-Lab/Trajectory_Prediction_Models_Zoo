#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from core.utils.cache import get_lru, put_lru
from core.utils.categories import UNKNOWN, to_canonical
from core.utils.conversion import parse_float, parse_int


@dataclass(frozen=True)
class _SDDAnnotation:
    """One usable native SDD annotation after row-level validation.

    Attributes:
        center (tuple): Bounding-box center in reference-image pixels.
        bbox_xyxy (tuple): Native bounding box as ``(xmin, ymin, xmax, ymax)``.
        raw_class (str): Native SDD semantic label.
        occluded (bool): Whether the source annotation is marked occluded.
        generated (bool): Whether the source annotation is interpolated by SDD.
    """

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
    conversion is claimed. Native annotations are sampled onto the configured
    timeline, with the default 2.5 Hz preserving the established benchmark
    protocol from the 30 FPS source annotations.

    Initialization indexes only track presence and sample anchors. Complete
    video trajectories are parsed on demand and retained in a bounded LRU
    cache, so memory use does not grow with every selected recording.

    SDD has no focal-agent designation. Every track satisfying the configured
    minimum observation and future lengths uses::

        target_agent=True, use_as_context=True, use_as_past=True

    Raw labels are preserved in metadata and normalized exclusively through
    the shared canonical category mapping.
    """

    coordinate_frame = "reference_image"
    coordinate_units = "pixels"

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

    def __init__(
        self,
        root,
        category_mapping,
        fold,
        split,
        obs_len,
        pred_len,
        native_fps,
        sample_fps,
        min_obs_len,
        min_pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        max_scenarios,
        recording_cache_size,
        load_map,
        source_selection=None,
    ):
        """
        Load one scene-held-out SDD fold.

        ``fold`` is the test scene. The next scene in ``SCENES`` is validation;
        the remaining six scenes are training. Every video directory is one
        scenario. Coordinates are bounding-box centers in source-image pixels.

        Args:
            root (str or Path): Directory containing the eight SDD scene folders.
            category_mapping (str): XML category-mapping filename stem.
            fold (str): Physical scene held out for testing.
            split (str): train, val, or test.
            obs_len (int): Full observation length including current.
            pred_len (int): Prediction horizon in sampled frames.
            native_fps (float): Frequency of native trajectory states.
            sample_fps (float): Frequency returned by the dataset.
            min_obs_len (int): Minimum accepted observation length.
            min_pred_len (int): Minimum accepted future length.
            sliding_window (int): Stride between consecutive sample anchors.
            sample_fraction (float): Deterministic fraction of selected videos.
            sample_seed (int): Seed used for deterministic video subsampling.
            max_scenarios (int or None): Optional cap on selected videos.
            recording_cache_size (int): Maximum parsed videos retained in
                memory by the per-worker LRU cache.
            load_map (bool): Must remain False; this download has no vector map.

        Returns:
            None.
        """
        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            native_fps=native_fps,
            sample_fps=sample_fps,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            source_selection=source_selection,
        )

        self.root = Path(root)
        self.category_mapping = str(category_mapping)
        self.fold = self._resolve_scene(fold)
        self.split = str(split).strip().lower()
        self.load_map = bool(load_map)
        self.max_scenarios = (
            None if max_scenarios is None else int(max_scenarios)
        )
        self.recording_cache_size = int(recording_cache_size)
        self.has_future = True
        self._scenario_cache = OrderedDict()
        self._validate_parameters()

        video_specs = self._resolve_video_specs()
        video_specs = self.select_sources(
            video_specs, [spec["scenario_id"] for spec in video_specs],
            source_paths=[spec["annotations_path"] for spec in video_specs],
        )
        video_specs = self.select_fraction(video_specs)
        if self.max_scenarios is not None:
            video_specs = video_specs[:self.max_scenarios]

        self.scenario_specs = tuple(video_specs)
        self.samples = self._build_index()

    def _validate_parameters(self):
        """Validate configured SDD parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test.")
        if self.load_map:
            raise ValueError("SDD does not provide vector map data.")
        if self.max_scenarios is not None and self.max_scenarios <= 0:
            raise ValueError("max_scenarios must be positive.")
        if self.recording_cache_size <= 0:
            raise ValueError("recording_cache_size must be positive.")

    @classmethod
    def _resolve_scene(cls, scene):
        """Resolve a scene case-insensitively to its canonical directory name.

        Args:
            scene: User-provided physical scene name.

        Returns:
            Canonical scene directory name from ``SCENES``.

        Raises:
            ValueError: If the scene is not a supported SDD fold.
        """
        normalized = str(scene).strip().lower()
        scene_by_name = {name.lower(): name for name in cls.SCENES}
        try:
            return scene_by_name[normalized]
        except KeyError as exc:
            expected = ", ".join(cls.SCENES)
            raise ValueError(
                f"Unknown SDD fold: {scene!r}. Expected one of: {expected}."
            ) from exc

    @property
    def validation_scene(self):
        """Return the scene immediately following the test fold.

        Args:
            None.

        Returns:
            str: Canonical validation-scene name.
        """
        fold_index = self.SCENES.index(self.fold)
        return self.SCENES[(fold_index + 1) % len(self.SCENES)]

    @property
    def split_scenes(self):
        """Return physical scenes belonging to the configured partition.

        Args:
            None.

        Returns:
            tuple[str, ...]: Test, validation, or training scene names.
        """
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
        """Discover complete videos in the selected physical scenes.

        Args:
            None.

        Returns:
            list[dict]: Lightweight descriptors containing scenario identity,
                annotation path, and optional reference-image path.

        Raises:
            FileNotFoundError: If a selected scene or annotation file is absent.
            ValueError: If the configured partition contains no videos.
        """
        specs = []
        for scene in self.split_scenes:
            scene_path = self.root / scene
            if not scene_path.is_dir():
                raise FileNotFoundError(f"Missing SDD scene directory: {scene_path}")
            for video_path in sorted(scene_path.glob("video*"), key=self._video_sort_key):
                if not video_path.is_dir():
                    continue
                scenario_id = f"{scene}/{video_path.name}"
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
        """Return a numeric-first ordering key for ``videoN`` directories.

        Args:
            path (Path): Candidate video directory.

        Returns:
            tuple: Numeric video suffix followed by the directory name.
        """
        suffix = (
            path.name[len("video"):]
            if path.name.startswith("video")
            else path.name
        )
        return (int(suffix) if suffix.isdigit() else math.inf, path.name)

    def _load_scenario(self, spec):
        """Parse and resample all usable annotations from one video.

        Args:
            spec (dict): Lightweight video descriptor.

        Returns:
            dict: Video descriptor extended with sampled timestamps, source
                frame positions, and fully parsed sampled frames.
        """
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

                location = f"{path} at line {line_number}"
                track_id = parse_int(fields[0], "track_id", location)
                frame_id = parse_int(fields[5], "frame", location)
                lost = self._parse_flag(fields[6], "lost", path, line_number)
                min_frame = frame_id if min_frame is None else min(min_frame, frame_id)
                max_frame = frame_id if max_frame is None else max(max_frame, frame_id)

                if lost:
                    continue

                x_min = parse_float(fields[1], "x_min", location)
                y_min = parse_float(fields[2], "y_min", location)
                x_max = parse_float(fields[3], "x_max", location)
                y_max = parse_float(fields[4], "y_max", location)
                if x_max < x_min or y_max < y_min:
                    raise ValueError(f"Invalid SDD bounding box in {path} at line {line_number}.")

                raw_class = fields[9].strip().strip('"')
                canonical_class = to_canonical(raw_class, self.category_mapping)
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

        native_times = [
            frame_id / self.native_fps
            for frame_id in range(min_frame, max_frame + 1)
        ]
        sample_times = self._resampled_timestamps(native_times)
        source_frames = [time * self.native_fps for time in sample_times]
        sampled_frames = [
            self._sample_frame(frames, source_frame)
            for source_frame in source_frames
        ]
        scenario = dict(spec)
        scenario.update({
            "sample_times": sample_times.tolist(),
            "source_frames": source_frames,
            "frames": sampled_frames,
        })
        return scenario

    def _load_cached_scenario(self, scenario_index):
        """Return one fully parsed video through the bounded LRU cache.

        Args:
            scenario_index (int): Index into ``scenario_specs``.

        Returns:
            dict: Parsed and resampled SDD video.
        """
        cached = get_lru(self._scenario_cache, scenario_index)
        if cached is not None:
            return cached

        scenario = self._load_scenario(self.scenario_specs[scenario_index])
        put_lru(
            self._scenario_cache,
            scenario_index,
            scenario,
            self.recording_cache_size,
        )
        return scenario

    def _index_track_presence(self, spec):
        """Read only track/frame presence needed to index one video.

        This deliberately skips coordinates, boxes, categories, and coordinate
        interpolation. Full annotations are parsed lazily when a sample from
        the video is requested.

        Args:
            spec (dict): Video descriptor containing ``annotations_path``.

        Returns:
            list[set[int]]: Track identifiers present at each sampled time.
        """
        tracks_by_frame = {}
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
                        f"Expected ten SDD columns in {path} at line "
                        f"{line_number}, found {len(fields)}."
                    )
                location = f"{path} at line {line_number}"
                track_id = parse_int(fields[0], "track_id", location)
                frame_id = parse_int(fields[5], "frame", location)
                lost = self._parse_flag(
                    fields[6], "lost", path, line_number
                )
                min_frame = (
                    frame_id if min_frame is None else min(min_frame, frame_id)
                )
                max_frame = (
                    frame_id if max_frame is None else max(max_frame, frame_id)
                )
                if not lost:
                    tracks_by_frame.setdefault(frame_id, set()).add(track_id)

        if min_frame is None or max_frame is None:
            raise ValueError(f"SDD annotation file is empty: {path}")

        native_times = [
            frame_id / self.native_fps
            for frame_id in range(min_frame, max_frame + 1)
        ]
        sample_times = self._resampled_timestamps(native_times)
        return [
            self._sample_track_ids(
                tracks_by_frame,
                sample_time * self.native_fps,
            )
            for sample_time in sample_times
        ]

    @staticmethod
    def _sample_track_ids(tracks_by_frame, source_frame):
        """Return tracks available at one sampled native-frame position.

        Args:
            tracks_by_frame (dict[int, set[int]]): Available tracks per native
                frame.
            source_frame (float): Native-frame position of the sampled time.

        Returns:
            set[int]: Tracks with an exact state, or with states on both sides
                when interpolation is required.
        """
        rounded_frame = int(round(source_frame))
        if math.isclose(source_frame, rounded_frame, abs_tol=1e-9):
            return set(tracks_by_frame.get(rounded_frame, ()))

        left_tracks = tracks_by_frame.get(math.floor(source_frame), set())
        right_tracks = tracks_by_frame.get(math.ceil(source_frame), set())
        return left_tracks & right_tracks

    @staticmethod
    def _sample_frame(frames, source_frame):
        """Construct one sampled SDD frame from native annotations.

        Args:
            frames (dict[int, dict]): Native frame annotations keyed by frame
                and track identifiers.
            source_frame (float): Native-frame position of the requested time.

        Returns:
            dict[int, _SDDAnnotation]: Sampled annotations keyed by track id.
                Interpolation occurs only between adjacent native frames.
        """
        rounded_frame = int(round(source_frame))
        if math.isclose(source_frame, rounded_frame, abs_tol=1e-9):
            return dict(frames.get(rounded_frame, {}))

        left_frame = math.floor(source_frame)
        right_frame = math.ceil(source_frame)
        left_annotations = frames.get(left_frame, {})
        right_annotations = frames.get(right_frame, {})
        weight = source_frame - left_frame
        sampled = {}
        for track_id in left_annotations.keys() & right_annotations.keys():
            left = left_annotations[track_id]
            right = right_annotations[track_id]
            if left.raw_class != right.raw_class:
                raise ValueError(
                    f"SDD track {track_id} changes class between adjacent frames."
                )
            center = tuple(
                left_value + weight * (right_value - left_value)
                for left_value, right_value in zip(left.center, right.center)
            )
            bbox = tuple(
                left_value + weight * (right_value - left_value)
                for left_value, right_value in zip(
                    left.bbox_xyxy,
                    right.bbox_xyxy,
                )
            )
            sampled[track_id] = _SDDAnnotation(
                center=center,
                bbox_xyxy=bbox,
                raw_class=left.raw_class,
                occluded=left.occluded or right.occluded,
                generated=left.generated or right.generated,
            )
        return sampled

    @staticmethod
    def _parse_flag(raw_value, field_name, path, line_number):
        """Parse one native SDD annotation flag restricted to zero or one.

        Args:
            raw_value: Raw annotation-column value.
            field_name (str): Column name used in validation errors.
            path (Path): Source annotation path.
            line_number (int): One-based source line number.

        Returns:
            bool: Parsed flag value.

        Raises:
            ValueError: If the value is not zero or one.
        """
        location = f"{path} at line {line_number}"
        value = parse_int(raw_value, field_name, location)
        if value not in {0, 1}:
            raise ValueError(f"{field_name} must be 0 or 1 in {path} at line {line_number}.")
        return bool(value)

    def _build_index(self):
        """Build lightweight window references from track-presence data.

        Args:
            None.

        Returns:
            list[dict]: Sample references containing the video index, temporal
                indices, and tracks eligible for supervision in each window.
        """
        samples = []
        for scenario_index, spec in enumerate(self.scenario_specs):
            frames = self._index_track_presence(spec)
            for current_index in self.current_scene_indices(len(frames)):
                future_indices = self.future_scene_indices(len(frames), current_index)
                if future_indices is None:
                    continue
                past_indices = self.past_scene_indices(current_index)
                track_ids = [
                    track_id
                    for track_id in sorted(frames[current_index])
                    if self._track_is_eligible(
                        track_id,
                        frames,
                        past_indices,
                        current_index,
                        future_indices,
                    )
                ]
                if track_ids:
                    samples.append({
                        "scenario_id": spec["scenario_id"],
                        "scene_id": str(current_index),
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
        past_indices,
        current_index,
        future_indices,
    ):
        """Check whether one track covers the required consecutive window.

        Args:
            track_id (int): Native SDD track identifier.
            frames (list[set[int]]): Track presence at every sampled time.
            past_indices (list[int]): Observation indices before current time.
            current_index (int): Current sampled-scene index.
            future_indices (list[int]): Candidate future-scene indices.

        Returns:
            bool: True when a consecutive observation suffix satisfies
                ``required_obs_len`` and at least ``required_pred_len``
                consecutive future states are available.
        """
        if track_id not in frames[current_index]:
            return False

        kept_past = self.consecutive_agent_past_indices(
            past_indices,
            lambda index: track_id in frames[index],
        )
        if kept_past is None:
            return False

        kept_future = self.consecutive_agent_future_indices(
            future_indices,
            lambda index: track_id in frames[index],
        )
        return len(kept_future) >= self.required_pred_len

    def _build_sample(self, sample_ref):
        """Materialize one indexed window in the canonical scene contract.

        Args:
            sample_ref (dict): Lightweight reference produced by
                ``_build_index()``.

        Returns:
            dict: Canonical TrajZoo scene sample. The optional SDD reference
                image is exposed through ``sensors_data.images``.
        """
        scenario = self._load_cached_scenario(sample_ref["scenario_index"])
        frames = scenario["frames"]
        current_index = sample_ref["current_index"]
        source_frame = scenario["source_frames"][current_index]

        objects = [
            self._build_object(
                track_id,
                frames,
                sample_ref["past_indices"],
                current_index,
                sample_ref["future_indices"],
            )
            for track_id in sample_ref["track_ids"]
        ]
        reference_image = scenario["reference_image"]
        sensors_data = (
            {
                "images": [str(reference_image)],
                "lidar": None,
                "calibration": None,
            }
            if reference_image.is_file()
            else None
        )
        return {
            "sample_id": f"sdd_{self.fold}_{self.split}_{scenario['scenario_id']}_{current_index}",
            "scenario_id": scenario["scenario_id"],
            "scene_id": str(current_index),
            "ego_state": None,
            "sensors_data": sensors_data,
            "map_data": None,
            "metadata": {
                "dataset": "sdd",
                "fold": self.fold,
                "split": self.split,
                "scene_name": scenario["scene_name"],
                "video_name": scenario["video_name"],
                "sample_index": current_index,
                "source_frame": source_frame,
                "timestamp_seconds": scenario["sample_times"][current_index],
                **self._sampling_metadata(),
                "coordinate_frame": "reference_image",
                "distance_unit": "pixels",
            },
            "objects": objects,
        }

    def _build_object(
        self,
        track_id,
        frames,
        past_indices,
        current_index,
        future_indices,
    ):
        """Build one supervised object from sampled annotation records.

        Args:
            track_id (int): Native SDD track identifier.
            frames (list[dict]): Fully parsed sampled annotations.
            past_indices (list[int]): Observation indices before current time.
            current_index (int): Current sampled-scene index.
            future_indices (list[int]): Candidate future-scene indices.

        Returns:
            dict: Canonical target/context object with pixel-space trajectories,
                bounding box, native label, and annotation-quality flags.
        """
        kept_past = self.consecutive_agent_past_indices(
            past_indices,
            lambda index: track_id in frames[index],
        )
        kept_future = self.consecutive_agent_future_indices(
            future_indices,
            lambda index: track_id in frames[index],
        )

        current = frames[current_index][track_id]
        raw_class = current.raw_class
        x_min, y_min, x_max, y_max = current.bbox_xyxy
        return {
            "track_id": str(track_id),
            "agent_class": to_canonical(raw_class, self.category_mapping),
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [list(frames[index][track_id].center) for index in kept_past],
            "past_heading": [None for _ in kept_past],
            "past_velocity": [None for _ in kept_past],
            "current_state": {
                "center": list(current.center),
                "heading": None,
                "velocity": None,
                "bbox": None,
            },
            "future_traj": [list(frames[index][track_id].center) for index in kept_future],
            "future_heading": [None for _ in kept_future],
            "future_velocity": [None for _ in kept_future],
            "metadata": {
                "raw_class": raw_class,
                "image_bbox": [
                    float(current.center[0]),
                    float(current.center[1]),
                    float(x_max - x_min),
                    float(y_max - y_min),
                ],
                "occluded": current.occluded,
                "generated": current.generated,
            },
        }

    def __getitem__(self, index):
        """Load and return one indexed canonical SDD scene sample.

        Args:
            index (int): Position in the lazy sample index.

        Returns:
            dict: Canonical TrajZoo scene sample.
        """
        return self._build_sample(self.samples[index])
