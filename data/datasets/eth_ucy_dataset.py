#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from .categories import to_canonical


class ETHUCYDataset(BaseTrajectoryDataset):
    """
    Native reader for the five-fold ETH/UCY pedestrian benchmark.

    Expected layout
    ---------------
    The root contains one directory per leave-one-scene-out fold. Each fold has
    train, validation, and test directories containing whitespace-delimited
    trajectory files::

        root/<fold>/<split>/*.txt

    Every row is ``frame_id pedestrian_id x y``. Frame ids retain the original
    video numbering and normally advance by ten, corresponding to one 2.5 Hz
    trajectory observation every 0.4 seconds. A discontinuity in that interval
    starts a new scenario segment; trajectories are never joined across gaps.

    Agent flags
    -----------
    ETH/UCY has no designated focal agent. Every pedestrian that covers the
    requested observation/future window is both a prediction target and scene
    context::

        target_agent=True, use_as_context=True, use_as_past=True

    The current observation remains separate under ``current_state``. Thus
    ``past_traj`` contains ``sample_obs_len - 1`` points and ``future_traj``
    contains the available future accepted by the base dataset protocol.

    Unlike observation-only test sets such as Argoverse test_obs, ETH/UCY's
    test directory is the fully annotated held-out benchmark scene. Therefore
    every supported split has future ground truth.
    """

    FOLDS = ("eth", "hotel", "univ", "zara1", "zara2")
    SPLITS = ("train", "val", "test")
    FRAME_STEP = 10
    TIME_STEP_SECONDS = 0.4

    def __init__(
        self,
        root,
        fold,
        split,
        obs_len,
        pred_len,
        load_map=False,
        **kwargs,
    ):
        """
        Load and window one ETH/UCY fold split.

        Args:
            root (str or Path): Root containing the five fold directories.
            fold (str): Held-out scene name: eth, hotel, univ, zara1, or zara2.
            split (str): Partition inside the fold: train, val, or test.
            obs_len (int): Full model observation length, including current.
            pred_len (int): Prediction horizon in sampled trajectory frames.
            load_map (bool): Must remain False because ETH/UCY has no map data.
            **kwargs: Forwarded to ``BaseTrajectoryDataset``.

        Raises:
            ValueError: If fold/split is unsupported or map data is requested.
            FileNotFoundError: If the split directory or trajectory files are
                missing.
        """
        super().__init__(obs_len=obs_len, pred_len=pred_len, **kwargs)

        self.root = Path(root)
        self.fold = str(fold).strip().lower()
        self.split = str(split).strip().lower()
        # ETH/UCY test is a fully annotated held-out scene, not an
        # observation-only challenge split.
        self.has_future = True

        if self.fold not in self.FOLDS:
            raise ValueError(
                f"Unknown ETH/UCY fold {fold!r}. Expected one of: {list(self.FOLDS)}."
            )
        if self.split not in self.SPLITS:
            raise ValueError(
                f"Unknown ETH/UCY split {split!r}. Expected one of: {list(self.SPLITS)}."
            )
        if load_map:
            raise ValueError("ETH/UCY does not provide map data.")

        self.split_path = self.root / self.fold / self.split
        if not self.split_path.is_dir():
            raise FileNotFoundError(f"ETH/UCY split directory not found: {self.split_path}")

        paths = sorted(self.split_path.glob("*.txt"))
        if not paths:
            raise FileNotFoundError(f"No ETH/UCY trajectory files found in: {self.split_path}")

        scenarios = []
        for path in paths:
            scenarios.extend(self._load_scenarios(path))
        scenarios = self.select_fraction(scenarios)
        self.samples = self._build_samples(scenarios)

    @staticmethod
    def _integer_identifier(raw_value, field_name, path, line_number):
        """Parse a finite integer-valued frame or pedestrian identifier."""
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
        """Parse one finite trajectory coordinate with a contextual error."""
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

    def _load_scenarios(self, path):
        """
        Parse one trajectory file and split it at discontinuous frame ids.

        Args:
            path (Path): Four-column ETH/UCY trajectory file.

        Returns:
            list[dict]: Chronological scenario segments from this source video.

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
        frame_ids = sorted(frames)
        segments = []
        start = 0
        for index in range(1, len(frame_ids)):
            if frame_ids[index] - frame_ids[index - 1] != self.FRAME_STEP:
                segments.append(frame_ids[start:index])
                start = index
        segments.append(frame_ids[start:])

        scenarios = []
        for segment_index, segment_frames in enumerate(segments):
            scenarios.append({
                "scenario_id": (
                    f"eth_ucy_{self.fold}_{self.split}_{source_sequence}_"
                    f"segment_{segment_index}"
                ),
                "source_sequence": source_sequence,
                "segment_index": segment_index,
                "frame_ids": segment_frames,
                "frames": {frame_id: frames[frame_id] for frame_id in segment_frames},
            })
        return scenarios

    @staticmethod
    def _source_sequence(stem):
        """Remove a partition suffix while preserving the source video name."""
        for suffix in ("_train", "_val", "_test"):
            if stem.endswith(suffix):
                return stem[:-len(suffix)]
        return stem

    def _build_samples(self, scenarios):
        """
        Build every non-empty window accepted by the base sequence protocol.

        Windows with no pedestrian covering the requested observation/future
        interval are normal in multi-agent videos and do not become samples.
        """
        samples = []
        for scenario in scenarios:
            frame_ids = scenario["frame_ids"]
            for current_index in self.window_current_indices(len(frame_ids)):
                future_indices = self.future_indices(len(frame_ids), current_index)
                if future_indices is None:
                    continue
                sample = self._build_sample(
                    scenario,
                    current_index,
                    self.past_indices(current_index),
                    future_indices,
                )
                if sample["objects"]:
                    samples.append(sample)
        return samples

    def _build_sample(self, scenario, current_index, past_indices, future_indices):
        """Build one unified scene sample around a selected current frame."""
        frame_ids = scenario["frame_ids"]
        frames = scenario["frames"]
        current_frame = frame_ids[current_index]
        past_frames = [frame_ids[index] for index in past_indices]
        future_frames = [frame_ids[index] for index in future_indices]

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
                "segment_index": scenario["segment_index"],
                "frame_id": current_frame,
                "frame_step": self.FRAME_STEP,
                "time_step_seconds": self.TIME_STEP_SECONDS,
            },
            "objects": objects,
        }

    def _build_object(self, track_id, frames, past_frames, current_frame, future_frames):
        """
        Build one pedestrian track when it satisfies the requested window.

        Observation coverage is mandatory. Future coverage follows the base
        standard/online rules and is truncated at the first missing frame.
        """
        observation_frames = [*past_frames, current_frame]
        if any(track_id not in frames[frame_id] for frame_id in observation_frames):
            return None

        kept_future = []
        for frame_id in future_frames:
            if track_id not in frames[frame_id]:
                break
            kept_future.append(frame_id)

        required_future = self.min_future_len if self.allow_partial_future else self.pred_len
        if len(kept_future) < required_future:
            return None

        track_id_string = str(track_id)
        raw_class = "pedestrian"
        return {
            "track_id": track_id_string,
            "agent_class": to_canonical(raw_class, "eth_ucy"),
            "target_agent": True,
            "use_as_context": True,
            "use_as_past": True,
            "past_traj": [frames[frame_id][track_id] for frame_id in past_frames],
            "past_heading": [None for _ in past_frames],
            "past_velocity": [None for _ in past_frames],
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
                "raw_class": raw_class,
            },
        }

    def __getitem__(self, index):
        """Return one tagged unified ETH/UCY scene sample."""
        return self._apply_trajectory_tags(self.samples[index])
