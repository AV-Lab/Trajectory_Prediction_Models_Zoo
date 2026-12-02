#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import random
from pathlib import Path

import numpy as np

from torch.utils.data import Dataset
from core.utils.sequence_lengths import resolve_sequence_length


class BaseDataset(Dataset):
    """
    Base class that defines shared sampling parameters and scene-index logic.
    Concrete datasets store lazy sample references and build samples on demand.

    Functions:
        __init__: Store and resolve the shared dataset parameters.
        _validate_parameters: Validate the shared parameter values.
        select_fraction: Select a deterministic fraction of indexed data.
        _resolve_fps: Resolve fixed or recording-specific sampling rates.
        _resampled_timestamps: Build a uniform output timeline.
        _resample_positions: Interpolate required position vectors.
        resample_vector_features: Interpolate optional vector features.
        _resample_headings: Interpolate optional angular fields.
        _sampling_metadata: Return resolved sampling-rate metadata.
        current_scene_indices: Return valid current-scene sample anchors.
        past_scene_indices: Return past-scene indices for one anchor.
        future_scene_indices: Return future-scene indices for one anchor.
        __len__: Return the number of indexed sample references.
        __getitem__: Require subclasses to construct one canonical sample.
    """

    # Describe the returned raw XY, before any model pre/postprocessing.
    # Readers with unknown source conventions must not invent a frame or unit.
    coordinate_frame = None
    coordinate_units = None

    def __init__(
        self,
        obs_len,
        pred_len,
        sliding_window,
        sample_fraction,
        sample_seed,
        native_fps,
        sample_fps,
        recording_ids=None,
        discover_only=False,
        *,
        allow_partial_future=False,
    ):
        """
        Initialize the shared dataset configuration.

        Args:
            obs_len (int or str): Full observation length as a point count, or
                a duration such as `"3.2s"` resolved using `sample_fps`.
            pred_len (int or str): Prediction horizon as a point count, or a
                duration such as `"4.8s"` resolved using `sample_fps`.
            sliding_window (int): Stride between consecutive window centers
                within a scenario. Must be positive.
            sample_fraction (float or None): Fraction of the data to keep, in
                (0, 1]. None or 1.0 keeps everything.
            sample_seed (int): Seed for the deterministic subsampling RNG.
            native_fps (float or None): Frequency of native trajectory states.
                None means the child dataset must resolve it per recording.
            sample_fps (float or None): Frequency of returned trajectory
                states. None preserves the resolved native frequency.
            recording_ids (list[str] or None): Physical recordings to keep
                before constructing windows. None keeps the full native split.
            discover_only (bool): Expose recording IDs without constructing windows.
            allow_partial_future (bool): Accept annotated targets with at least
                one future state and keep up to `pred_len` consecutive states.

        Returns:
            None
        """
        self.recording_ids = None if recording_ids is None else frozenset(recording_ids)
        self.discover_only = discover_only
        self.available_recording_ids = ()
        self.source_group_ids = {}
        self.native_fps = (
            None if native_fps is None else float(native_fps)
        )
        self.sample_fps = (
            None if sample_fps is None else float(sample_fps)
        )
        sequence_fps = (
            self.sample_fps if self.sample_fps is not None else self.native_fps
        )
        self.obs_len = resolve_sequence_length(
            obs_len,
            sequence_fps,
            "obs_len",
        )
        self.pred_len = resolve_sequence_length(
            pred_len,
            sequence_fps,
            "pred_len",
        )
        self.required_pred_len = 1 if allow_partial_future else self.pred_len
        self.sliding_window = int(sliding_window)
        self.sample_fraction = (
            1.0 if sample_fraction is None else float(sample_fraction)
        )
        self.sample_seed = int(sample_seed)
        # Most dataset splits include future ground truth. Readers for
        # observation-only test splits override this after resolving the split.
        self.has_future = True
        BaseDataset._validate_parameters(self)

    @staticmethod
    def read_manifest(path, dataset_name):
        """Read the native split and training recording IDs from a manifest."""
        path = Path(path).expanduser()
        with path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict) or manifest.get("dataset") != dataset_name:
            raise ValueError(f"Split manifest {path} does not match dataset {dataset_name!r}.")
        split = manifest.get("split")
        if not isinstance(split, str) or not split.strip():
            raise ValueError(f"Split manifest {path} requires a native split name.")
        ids = manifest.get("train")
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(value, str) or not value.strip() for value in ids)):
            raise ValueError(f"Split manifest {path} requires a train list of recording IDs.")
        return split, ids

    def select_sources(self, items, source_ids, group_ids=None):
        """Discover and select whole physical recordings before windowing."""
        source_ids = list(source_ids)
        group_ids = source_ids if group_ids is None else list(group_ids)
        self.available_recording_ids = tuple(dict.fromkeys(group_ids))
        if self.discover_only:
            return []

        allowed = self.recording_ids
        if allowed is not None:
            missing = allowed.difference(self.available_recording_ids)
            if missing:
                raise ValueError(f"Selected recording IDs are absent from the dataset: {sorted(missing)}.")
        selected = []
        for item, source_id, group_id in zip(items, source_ids, group_ids, strict=True):
            if allowed is None or group_id in allowed:
                selected.append(item)
                self.source_group_ids[source_id] = group_id
        return selected

    # ------------------------------------------------------------------ #
    # Argument validation                                                #
    # ------------------------------------------------------------------ #

    def _validate_parameters(self):
        """Validate configured shared dataset parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.obs_len < 2:
            raise ValueError("obs_len must be at least 2.")
        if self.pred_len < 1:
            raise ValueError("pred_len must be at least 1.")
        if self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive.")
        if self.sample_fraction <= 0.0 or self.sample_fraction > 1.0:
            raise ValueError("sample_fraction must be in the interval (0, 1].")
        if self.native_fps is not None and self.native_fps <= 0.0:
            raise ValueError("native_fps must be positive when specified.")
        if self.sample_fps is not None and self.sample_fps <= 0.0:
            raise ValueError("sample_fps must be positive when specified.")
        if (
            self.native_fps is not None
            and self.sample_fps is not None
            and self.sample_fps > self.native_fps
        ):
            raise ValueError("sample_fps must not exceed native_fps.")

    # ------------------------------------------------------------------ #
    # Temporal sampling                                                  #
    # ------------------------------------------------------------------ #

    def _resolve_fps(self, native_fps=None):
        """Resolve the native and returned trajectory frequencies.

        Args:
            native_fps (float or None): Recording-specific native frequency.
                Required when the dataset-level `native_fps` is None. When
                both are present, their values must agree.

        Returns:
            tuple[float, float]: Resolved `(native_fps, sample_fps)`. A null
                `sample_fps` resolves to the native frequency.

        Raises:
            ValueError: If a frequency is unavailable, non-positive,
                inconsistent, or requests upsampling.
        """
        recording_fps = None if native_fps is None else float(native_fps)
        if recording_fps is not None and recording_fps <= 0.0:
            raise ValueError("Recording native_fps must be positive.")
        if (
            recording_fps is not None
            and self.native_fps is not None
            and not math.isclose(recording_fps, self.native_fps)
        ):
            raise ValueError(
                "Recording native_fps does not match the configured native_fps."
            )

        resolved_native = (
            self.native_fps if recording_fps is None else recording_fps
        )
        if resolved_native is None:
            raise ValueError(
                "native_fps must be configured or supplied by the recording."
            )

        resolved_sample = (
            resolved_native if self.sample_fps is None else self.sample_fps
        )
        if resolved_sample > resolved_native and not math.isclose(
            resolved_sample,
            resolved_native,
        ):
            raise ValueError("sample_fps must not exceed native_fps.")
        return float(resolved_native), float(resolved_sample)

    def _resampled_timestamps(self, timestamps, native_fps=None):
        """Generate the exact uniform timeline requested by `sample_fps`.

        Args:
            timestamps (Sequence[float]): Strictly increasing native times in
                seconds.
            native_fps (float or None): Optional recording-specific frequency.

        Returns:
            np.ndarray: Uniform sample timestamps spanning the available
                interval. Native timestamps are preserved when no rate change
                is requested.
        """
        source_times = self._validated_timestamps(timestamps, "timestamps")
        resolved_native, resolved_sample = self._resolve_fps(native_fps)
        if source_times.size <= 1 or math.isclose(
            resolved_native,
            resolved_sample,
        ):
            return source_times.copy()

        duration = source_times[-1] - source_times[0]
        num_intervals = int(math.floor(duration * resolved_sample + 1e-9))
        return source_times[0] + (
            np.arange(num_intervals + 1, dtype=float) / resolved_sample
        )

    @staticmethod
    def _resample_positions(source_times, positions, sample_times):
        """Linearly interpolate required positions onto a sampled timeline.

        Args:
            source_times (Sequence[float]): Strictly increasing source times.
            positions (array-like): Finite coordinates with shape `[N, D]`.
            sample_times (Sequence[float]): Requested times inside the source
                interval.

        Returns:
            np.ndarray: Interpolated coordinates with shape `[M, D]`.

        Raises:
            ValueError: If timestamps, shapes, values, or bounds are invalid.
        """
        source_times = BaseDataset._validated_timestamps(
            source_times,
            "source_times",
        )
        sample_times = BaseDataset._validated_timestamps(
            sample_times,
            "sample_times",
            allow_empty=True,
        )
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or positions.shape[0] != source_times.size:
            raise ValueError("positions must have shape [N, D].")
        if not np.all(np.isfinite(positions)):
            raise ValueError("positions must contain only finite values.")
        BaseDataset._validate_sample_bounds(
            source_times,
            sample_times,
        )
        if sample_times.size == 0:
            return np.empty((0, positions.shape[1]), dtype=float)
        return np.column_stack([
            np.interp(sample_times, source_times, positions[:, dimension])
            for dimension in range(positions.shape[1])
        ])

    @staticmethod
    def resample_vector_features(source_times, values, sample_times):
        """Interpolate optional vector features without bridging missing data.

        This method is intended for optional trajectory attributes such as
        velocity `[vx, vy]`, acceleration `[ax, ay]`, or another vector-valued
        feature. Unlike positions, these attributes may legitimately be
        unavailable at some source timestamps.

        Args:
            source_times (Sequence[float]): Strictly increasing source times.
            values (Sequence[Sequence[float] or None]): Optional source feature
                vectors aligned with `source_times`, such as velocities or
                accelerations.
            sample_times (Sequence[float]): Requested times inside the source
                interval.

        Returns:
            list[list[float] or None]: Interpolated vectors. A value is None
                unless an exact source value exists or both interpolation
                endpoints are finite vectors of the same shape.

        Raises:
            ValueError: If timestamps, lengths, dimensions, or bounds differ.
        """
        source_times = BaseDataset._validated_timestamps(
            source_times,
            "source_times",
        )
        sample_times = BaseDataset._validated_timestamps(
            sample_times,
            "sample_times",
            allow_empty=True,
        )
        values = list(values)
        if len(values) != source_times.size:
            raise ValueError("values must align one-to-one with source_times.")
        BaseDataset._validate_sample_bounds(
            source_times,
            sample_times,
        )

        output = []
        for sample_time in sample_times:
            right = int(np.searchsorted(source_times, sample_time, side="left"))
            if right == source_times.size:
                right -= 1
            if right < source_times.size and math.isclose(
                source_times[right],
                sample_time,
                abs_tol=1e-9,
            ):
                value = values[right]
                output.append(None if value is None else list(map(float, value)))
                continue

            left = right - 1
            left_value = values[left]
            right_value = values[right]
            if left_value is None or right_value is None:
                output.append(None)
                continue
            left_array = np.asarray(left_value, dtype=float)
            right_array = np.asarray(right_value, dtype=float)
            if (
                left_array.ndim != 1
                or right_array.shape != left_array.shape
                or not np.all(np.isfinite(left_array))
                or not np.all(np.isfinite(right_array))
            ):
                raise ValueError("Optional vectors must be finite and equally shaped.")
            weight = (
                (sample_time - source_times[left])
                / (source_times[right] - source_times[left])
            )
            output.append(
                (left_array + weight * (right_array - left_array)).tolist()
            )
        return output

    @staticmethod
    def _resample_headings(source_times, headings, sample_times):
        """Interpolate optional headings along the shortest angular path.

        Args:
            source_times (Sequence[float]): Strictly increasing source times.
            headings (Sequence[float or None]): Source headings in radians.
            sample_times (Sequence[float]): Requested times inside the source
                interval.

        Returns:
            list[float or None]: Interpolated headings wrapped to `[-pi, pi]`.
                Missing endpoints produce None.

        Raises:
            ValueError: If timestamps, lengths, values, or bounds are invalid.
        """
        source_times = BaseDataset._validated_timestamps(
            source_times,
            "source_times",
        )
        sample_times = BaseDataset._validated_timestamps(
            sample_times,
            "sample_times",
            allow_empty=True,
        )
        headings = list(headings)
        if len(headings) != source_times.size:
            raise ValueError("headings must align one-to-one with source_times.")
        BaseDataset._validate_sample_bounds(
            source_times,
            sample_times,
        )

        output = []
        for sample_time in sample_times:
            right = int(np.searchsorted(source_times, sample_time, side="left"))
            if right == source_times.size:
                right -= 1
            if right < source_times.size and math.isclose(
                source_times[right],
                sample_time,
                abs_tol=1e-9,
            ):
                heading = headings[right]
                output.append(None if heading is None else float(heading))
                continue

            left = right - 1
            left_heading = headings[left]
            right_heading = headings[right]
            if left_heading is None or right_heading is None:
                output.append(None)
                continue
            left_heading = float(left_heading)
            right_heading = float(right_heading)
            if not math.isfinite(left_heading) or not math.isfinite(right_heading):
                raise ValueError("Headings must be finite when provided.")
            weight = (
                (sample_time - source_times[left])
                / (source_times[right] - source_times[left])
            )
            difference = math.atan2(
                math.sin(right_heading - left_heading),
                math.cos(right_heading - left_heading),
            )
            heading = left_heading + weight * difference
            output.append(math.atan2(math.sin(heading), math.cos(heading)))
        return output

    def _sampling_metadata(self, native_fps=None):
        """Return resolved sampling frequencies for canonical sample metadata.

        Args:
            native_fps (float or None): Optional recording-specific frequency.

        Returns:
            dict[str, float]: Numeric `native_fps` and `sample_fps` values.
        """
        resolved_native, resolved_sample = self._resolve_fps(native_fps)
        return {
            "native_fps": resolved_native,
            "sample_fps": resolved_sample,
        }

    @staticmethod
    def _validated_timestamps(timestamps, name, allow_empty=False):
        """Validate and return a one-dimensional timestamp array.

        Args:
            timestamps (Sequence[float]): Timestamp values to validate.
            name (str): Field name used in validation errors.
            allow_empty (bool): Whether an empty sequence is accepted.

        Returns:
            np.ndarray: Finite, strictly increasing float timestamps.

        Raises:
            ValueError: If the timestamp sequence violates the contract.
        """
        timestamps = np.asarray(timestamps, dtype=float)
        if timestamps.ndim != 1:
            raise ValueError(f"{name} must have shape [N].")
        if timestamps.size == 0 and not allow_empty:
            raise ValueError(f"{name} must not be empty.")
        if not np.all(np.isfinite(timestamps)):
            raise ValueError(f"{name} must contain only finite values.")
        if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise ValueError(f"{name} must be strictly increasing.")
        return timestamps

    @staticmethod
    def _validate_sample_bounds(source_times, sample_times):
        """Validate that requested samples do not require extrapolation.

        Args:
            source_times (np.ndarray): Non-empty source timestamp array.
            sample_times (np.ndarray): Requested sample timestamp array.

        Returns:
            None.

        Raises:
            ValueError: If a requested timestamp lies outside the source span.
        """
        if sample_times.size == 0:
            return
        if (
            sample_times[0] < source_times[0] - 1e-9
            or sample_times[-1] > source_times[-1] + 1e-9
        ):
            raise ValueError("sample_times must lie inside the source interval.")

    # ------------------------------------------------------------------ #
    # Dataset subsampling                                                #
    # ------------------------------------------------------------------ #

    def select_fraction(self, items):
        """
        Return a deterministic random subset of `items` sized by
        `sample_fraction`. Used to train/evaluate on a fraction of the data
        without biasing toward any particular ordering. The full list is
        returned when the fraction is 1.0 (or the list is empty).

        Args:
            items (Iterable): The items (e.g. scenarios) to subsample.

        Returns:
            list: A subset of `items` whose original relative order is
                preserved. Its size is `max(1, floor(len * sample_fraction))`,
                or the full list when `sample_fraction >= 1.0`.
        """
        items = list(items)
        if self.sample_fraction >= 1.0 or len(items) == 0:
            return items

        subset_size = max(1, int(len(items) * self.sample_fraction))
        rng = random.Random(self.sample_seed)
        indices = list(range(len(items)))
        rng.shuffle(indices)
        # Sort the chosen indices so the original ordering is preserved.
        chosen = sorted(indices[:subset_size])
        return [items[index] for index in chosen]

    # ------------------------------------------------------------------ #
    # Windowing                                                          #
    # ------------------------------------------------------------------ #

    def current_scene_indices(self, num_scenes):
        """
        Return the list of current-scene indices for a scenario of
        `num_scenes` scenes.

        Each returned index includes `obs_len` observation scenes ending with
        the current scene. Splits with future ground truth also require
        `required_pred_len` scenes after it; observation-only splits do not.

        Args:
            num_scenes (int): Number of scenes in the scenario.

        Returns:
            list[int]: Current-scene indices (one per window), strided by
                `sliding_window`. Empty if the scenario is too short to yield
                any valid window.

        Example:
            With `num_scenes=20`, `obs_len=5`, `pred_len=3`, and stride 1,
            this returns `[4, 5, ..., 16]`. With partial futures it returns
            `[4, 5, ..., 18]`. When `has_future=False`, every anchor from
            the first valid observation through the final scene is returned.
        """
        required_past = self.obs_len - 1
        required_future = self.required_pred_len if self.has_future else 0
        if num_scenes < required_past + 1 + required_future:
            return []

        first_current = required_past
        last_current = num_scenes - required_future - 1
        return list(range(first_current, last_current + 1, self.sliding_window))

    def future_scene_indices(self, num_scenes, current_index):
        """
        Return the future-scene indices for a window centered on
        `current_index`, or None if the window cannot satisfy the future-length
        requirement.

        The returned future contains as many scenes as available, capped at
        `pred_len`, and must contain at least `required_pred_len` scenes.

        Args:
            num_scenes (int): Number of scenes in the scenario.
            current_index (int): Index of the current (observation) scene.

        Returns:
            list[int] or None: Future-scene indices (length in
                [required_pred_len, pred_len]), or None if the requirement is
                not met.

        Example:
            With `num_scenes=20`, `current_index=10`, and `pred_len=3`, this
            returns `[11, 12, 13]`. With `current_index=18` and
            partial futures enabled, it returns `[19]`. A full three-scene
            future requirement makes that anchor unavailable.
        """
        stop = min(num_scenes, current_index + 1 + self.pred_len)
        indices = list(range(current_index + 1, stop))

        return indices if len(indices) >= self.required_pred_len else None

    def past_scene_indices(self, current_index):
        """
        Return the past-scene indices (current scene excluded).

        Args:
            current_index (int): Index of the current (observation) scene.

        Returns:
            list[int] or None: Exactly `obs_len - 1` scene indices immediately
                before `current_index`, in chronological order, or None when
                the full observation is unavailable.

        Example:
            With `obs_len=5`, `current_index=10`, this returns `[6, 7, 8, 9]`.
            With `obs_len=5` and `current_index=1`, it returns None.
        """
        first_index = max(0, current_index - (self.obs_len - 1))
        indices = list(range(first_index, current_index))
        if len(indices) + 1 < self.obs_len:
            return None
        return indices

    def consecutive_agent_past_indices(self, candidate_indices, is_available):
        """Return one agent's consecutive past suffix.

        The current state is not included in ``candidate_indices`` and must be
        checked by the dataset before calling this method. Because
        ``obs_len`` includes the current state, the returned suffix must
        contain ``obs_len - 1`` indices.

        Args:
            candidate_indices (Iterable): Ordered past scene identifiers.
            is_available (Callable): Predicate returning whether the agent has a
                usable state at one candidate identifier.

        Returns:
            list or None: Consecutive suffix immediately preceding the current
                state, or None when it does not satisfy ``obs_len``.
        """
        kept_indices = []
        for index in reversed(list(candidate_indices)):
            if not is_available(index):
                break
            kept_indices.append(index)
        kept_indices.reverse()
        if len(kept_indices) + 1 < self.obs_len:
            return None
        return kept_indices

    @staticmethod
    def consecutive_agent_future_indices(candidate_indices, is_available):
        """Return one agent's consecutive future prefix.

        This method does not apply ``required_pred_len`` because future labels
        are required for prediction targets but not necessarily for native
        context-only agents. The dataset applies its own role policy to the
        returned prefix.

        Args:
            candidate_indices (Iterable): Ordered future scene identifiers.
            is_available (Callable): Predicate returning whether the agent has a
                usable state at one candidate identifier.

        Returns:
            list: Consecutive prefix immediately following the current state.
        """
        kept_indices = []
        for index in candidate_indices:
            if not is_available(index):
                break
            kept_indices.append(index)
        return kept_indices

    # ------------------------------------------------------------------ #
    # Dataset protocol                                                   #
    # ------------------------------------------------------------------ #

    def __len__(self):
        """
        Return the number of indexed sample references.

        Args:
            None

        Returns:
            int: Number of samples available through the dataset.
        """
        return len(self.samples)

    def __getitem__(self, index):
        """
        Return the sample at `index`. Implemented by subclasses.

        Args:
            index (int): Sample index in [0, len(self)).

        Returns:
            dict: The unified output sample dict.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError("Subclasses must implement __getitem__.")
