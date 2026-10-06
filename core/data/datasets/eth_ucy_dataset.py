#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from core.utils.categories import to_canonical


class ETHUCYDataset(BaseTrajectoryDataset):
    """
    Read the five-fold ETH/UCY pedestrian benchmark into canonical scene
    windows. Each text file is one 2.5 Hz scenario under::

        root/<fold>/<split>/*.txt

    Rows use `frame_id pedestrian_id x y`. Every pedestrian covering the
    requested window is both a prediction target and context agent::

        target_agent=True, use_as_context=True, use_as_past=True

    The class parses native rows, preserves temporal gaps, applies the shared
    scene-window rules, and builds canonical samples and pedestrian objects.
    All train, validation, and test splits contain future ground truth.
    """

    coordinate_frame = "world"
    coordinate_units = "meters"

    def __init__(
        self,
        root,
        category_mapping,
        fold,
        split,
        obs_len,
        pred_len,
        native_fps,
        min_obs_len,
        min_pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        load_map,
        source_selection=None,
    ):
        """
        Load and window one ETH/UCY fold split.

        Args:
            root (str or Path): Root containing the five fold directories.
            category_mapping (str): XML category-mapping filename stem.
            fold (str): Held-out scene name: eth, hotel, univ, zara1, or zara2.
            split (str): Partition inside the fold: train, val, or test.
            obs_len (int or str): Full observation length as a point count or
                duration string; includes the current state.
            pred_len (int or str): Prediction horizon as a point count or
                duration string.
            native_fps (float): Frequency of native trajectory states.
            min_obs_len (int): Minimum accepted observation length; `-1`
                requires the full `obs_len`.
            min_pred_len (int): Minimum accepted future length; `-1` requires
                the full `pred_len`.
            sliding_window (int): Stride between current-scene sample anchors.
            sample_fraction (float): Deterministic fraction of scenarios kept.
            sample_seed (int): Seed used for deterministic scenario sampling.
            load_map (bool): Must remain False because ETH/UCY has no map data.

        Raises:
            ValueError: If a shared parameter is invalid or map data is
                requested.
            FileNotFoundError: If the split directory or trajectory files are
                missing.

        Returns:
            None.
        """
        super().__init__(
            obs_len=obs_len,
            pred_len=pred_len,
            min_obs_len=min_obs_len,
            min_pred_len=min_pred_len,
            sliding_window=sliding_window,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
            native_fps=native_fps,
            sample_fps=native_fps,
            source_selection=source_selection,
        )

        self.root = Path(root)
        self.category_mapping = str(category_mapping)
        self.fold = str(fold).strip().lower()
        self.split = str(split).strip().lower()
        self.load_map = bool(load_map)
        self.agent_class = to_canonical(
            "pedestrian",
            self.category_mapping,
        )
        # ETH/UCY test is a fully annotated held-out scene, not an
        # observation-only challenge split.
        self.has_future = True
        self._validate_parameters()

        self.split_path = self.root / self.fold / self.split
        if not self.split_path.is_dir():
            raise FileNotFoundError(f"ETH/UCY split directory not found: {self.split_path}")

        paths = sorted(self.split_path.glob("*.txt"))
        if not paths:
            raise FileNotFoundError(f"No ETH/UCY trajectory files found in: {self.split_path}")

        paths = self.select_sources(
            paths,
            [f"eth_ucy_{self.fold}_{self.split}_{self._source_sequence(path.stem)}" for path in paths],
            group_ids=[self._source_sequence(path.stem) for path in paths],
            source_paths=paths,
        )
        scenarios = [self._load_scenario(path) for path in paths]
        scenarios = self.select_fraction(scenarios)
        self.samples = self._build_samples(scenarios)

    def _validate_parameters(self):
        """Validate configured ETH/UCY parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.load_map:
            raise ValueError("ETH/UCY does not provide map data.")

    @staticmethod
    def _integer_identifier(raw_value, field_name, path, line_number):
        """Parse a finite integer-valued frame or pedestrian identifier.

        Args:
            raw_value: Source value to parse.
            field_name (str): Field name used in validation errors.
            path (Path): Source trajectory file.
            line_number (int): One-based source line number.

        Returns:
            int: Parsed identifier.

        Raises:
            ValueError: If the source value is not finite and integer-valued.
        """
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {field_name} in {path} at line {line_number}: {raw_value!r}."
            ) from exc
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(
                f"{field_name} must be an integer in {path} at line {line_number}: "
                f"{raw_value!r}."
            )
        return int(value)

    @staticmethod
    def _coordinate(raw_value, field_name, path, line_number):
        """Parse one finite trajectory coordinate.

        Args:
            raw_value: Source value to parse.
            field_name (str): Coordinate name used in validation errors.
            path (Path): Source trajectory file.
            line_number (int): One-based source line number.

        Returns:
            float: Parsed finite coordinate.

        Raises:
            ValueError: If the source value is not a finite number.
        """
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {field_name} in {path} at line {line_number}: {raw_value!r}."
            ) from exc
        if not math.isfinite(value):
            raise ValueError(
                f"{field_name} must be finite in {path} at line {line_number}: {raw_value!r}."
            )
        return value

    def _load_scenario(self, path):
        """
        Parse one trajectory file into one ordered scenario.

        Args:
            path (Path): Four-column ETH/UCY trajectory file.

        Returns:
            dict: Scenario containing its ordered frame identifiers and
                per-frame pedestrian positions.

        Raises:
            ValueError: If a row is malformed, duplicated, or the file is empty.
        """
        frames = {}
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 4:
                    raise ValueError(
                        f"Expected four columns in {path} at line {line_number}, "
                        f"found {len(fields)}."
                    )

                frame_id = self._integer_identifier(fields[0], "frame_id", path, line_number)
                track_id = self._integer_identifier(fields[1], "pedestrian_id", path, line_number)
                center = [
                    self._coordinate(fields[2], "x", path, line_number),
                    self._coordinate(fields[3], "y", path, line_number),
                ]
                frame = frames.setdefault(frame_id, {})
                if track_id in frame:
                    raise ValueError(
                        f"Duplicate pedestrian {track_id} at frame {frame_id} in {path}."
                    )
                frame[track_id] = center

        if not frames:
            raise ValueError(f"ETH/UCY trajectory file is empty: {path}")

        source_sequence = self._source_sequence(path.stem)
        frame_ids, source_frame_interval = self._complete_frame_timeline(frames)
        return {
            "scenario_id": (
                f"eth_ucy_{self.fold}_{self.split}_{source_sequence}"
            ),
            "source_sequence": source_sequence,
            "frame_ids": frame_ids,
            "source_frame_interval": source_frame_interval,
            "frames": frames,
        }

    @staticmethod
    def _complete_frame_timeline(frames):
        """Construct a continuous annotation timeline from raw frame IDs.

        The ETH/UCY text files retain original video frame identifiers even
        though annotations are provided at a lower fixed frequency. The
        smallest observed positive interval is treated as one native dataset
        timestep. Missing multiples of that interval are inserted as empty
        scenes so trajectory windows cannot silently cross temporal gaps.

        Args:
            frames (dict[int, dict]): Parsed annotations keyed by raw frame ID.

        Returns:
            tuple[list[int], int or None]: Complete ordered frame identifiers
                and the inferred raw-frame interval. The interval is `None`
                when the file contains only one frame.

        Raises:
            ValueError: If raw frame intervals are inconsistent with the
                smallest observed interval.
        """
        observed_frame_ids = sorted(frames)
        if len(observed_frame_ids) == 1:
            return observed_frame_ids, None

        differences = [
            right - left
            for left, right in zip(observed_frame_ids, observed_frame_ids[1:])
        ]
        source_frame_interval = min(differences)
        if source_frame_interval <= 0 or any(
            difference % source_frame_interval != 0
            for difference in differences
        ):
            raise ValueError(
                "ETH/UCY frame identifiers do not follow one consistent interval."
            )

        frame_ids = list(range(
            observed_frame_ids[0],
            observed_frame_ids[-1] + source_frame_interval,
            source_frame_interval,
        ))
        for frame_id in frame_ids:
            frames.setdefault(frame_id, {})
        return frame_ids, source_frame_interval

    @staticmethod
    def _source_sequence(stem):
        """Remove a partition suffix from a source filename stem.

        Args:
            stem (str): Filename stem, possibly ending in a split suffix.

        Returns:
            str: Source sequence name without `_train`, `_val`, or `_test`.
        """
        for suffix in ("_train", "_val", "_test"):
            if stem.endswith(suffix):
                return stem[:-len(suffix)]
        return stem

    def _build_samples(self, scenarios):
        """Build every non-empty window accepted by the base protocol.

        Windows with no pedestrian covering the requested observation/future
        interval are normal in multi-agent videos and do not become samples.

        Args:
            scenarios (list[dict]): Parsed ETH/UCY scenarios.

        Returns:
            list[dict]: Materialized canonical scene-window samples.
        """
        samples = []
        for scenario in scenarios:
            frame_ids = scenario["frame_ids"]
            for current_index in self.current_scene_indices(len(frame_ids)):
                future_indices = self.future_scene_indices(len(frame_ids), current_index)
                if future_indices is None:
                    continue
                sample = self._build_sample(
                    scenario,
                    current_index,
                    self.past_scene_indices(current_index),
                    future_indices,
                )
                if sample["objects"]:
                    samples.append(sample)
        return samples

    def _build_sample(self, scenario, current_index, past_indices, future_indices):
        """Build one canonical sample around a selected current frame.

        Args:
            scenario (dict): Parsed scenario containing frames and metadata.
            current_index (int): Current scene index in the scenario timeline.
            past_indices (list[int]): Selected past scene indices.
            future_indices (list[int]): Selected future scene indices.

        Returns:
            dict: Canonical scene-window sample.
        """
        frame_ids = scenario["frame_ids"]
        frames = scenario["frames"]
        current_frame = frame_ids[current_index]
        past_frames = [frame_ids[index] for index in past_indices]
        future_frames = [frame_ids[index] for index in future_indices]
        sampling_metadata = self._sampling_metadata()

        objects = []
        for track_id in sorted(frames[current_frame]):
            obj = self._build_object(
                track_id,
                frames,
                past_frames,
                current_frame,
                future_frames,
            )
            if obj is not None:
                objects.append(obj)

        return {
            "sample_id": f"{scenario['scenario_id']}_{current_frame}",
            "scenario_id": scenario["scenario_id"],
            "scene_id": str(current_frame),
            "ego_state": None,
            "sensors_data": None,
            "map_data": None,
            "metadata": {
                "dataset": "eth_ucy",
                "fold": self.fold,
                "split": self.split,
                "source_sequence": scenario["source_sequence"],
                "frame_id": current_frame,
                "source_frame_interval": scenario["source_frame_interval"],
                "timestamp_seconds": current_index / sampling_metadata["sample_fps"],
                "coordinate_frame": "world",
                "distance_unit": "meters",
                **sampling_metadata,
            },
            "objects": objects,
        }

    def _build_object(self, track_id, frames, past_frames, current_frame, future_frames):
        """Build one pedestrian when it satisfies the requested window.

        Observation coverage is mandatory. Future coverage follows the base
        standard/online rules and is truncated at the first missing frame.

        Args:
            track_id (int): Pedestrian identifier.
            frames (dict[int, dict]): Scenario positions keyed by frame and
                pedestrian identifiers.
            past_frames (list[int]): Requested observation frames before the
                current frame.
            current_frame (int): Current raw frame identifier.
            future_frames (list[int]): Requested future frame identifiers.

        Returns:
            dict or None: Canonical pedestrian object, or `None` when the
                required observation or future coverage is unavailable.
        """
        if track_id not in frames[current_frame]:
            return None

        kept_past = self.consecutive_agent_past_indices(
            past_frames,
            lambda frame_id: track_id in frames[frame_id],
        )
        if kept_past is None:
            return None

        kept_future = self.consecutive_agent_future_indices(
            future_frames,
            lambda frame_id: track_id in frames[frame_id],
        )

        if len(kept_future) < self.required_pred_len:
            return None

        track_id_string = str(track_id)
        return {
            "track_id": track_id_string,
            "agent_class": self.agent_class,
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [frames[frame_id][track_id] for frame_id in kept_past],
            "past_heading": [None for _ in kept_past],
            "past_velocity": [None for _ in kept_past],
            "current_state": {
                "center": frames[current_frame][track_id],
                "heading": None,
                "velocity": None,
                "bbox": None,
            },
            "future_traj": [frames[frame_id][track_id] for frame_id in kept_future],
            "future_heading": [None for _ in kept_future],
            "future_velocity": [None for _ in kept_future],
            "metadata": {
                "raw_class": "pedestrian",
            },
        }

    def __getitem__(self, index):
        """Return one prebuilt canonical ETH/UCY sample.

        Args:
            index (int): Dataset sample index.

        Returns:
            dict: Canonical scene-window sample.
        """
        return self.samples[index]
