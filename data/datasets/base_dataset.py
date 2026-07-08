#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import random

from torch.utils.data import Dataset

from data.taggers import TrajectoryTagger


class BaseTrajectoryDataset(Dataset):
    """
    Shared base class for all TrajZoo trajectory-prediction datasets.

    Every dataset (the native readers for SOTA datasets and the generic
    `TrajZooDataset` that reads converted data) follows the same four-level
    structure:

        dataset  ->  scenarios  ->  scenes  ->  objects

    A scenario is an ordered collection of scenes (one scene = one timestep).
    A prediction "sample" is produced by sliding a window over the scenes of a
    single scenario. For a window centered on the current scene, the sample
    splits the agent trajectory into three parts:

        past     : the `sample_obs_len - 1` scenes strictly BEFORE the current
                   scene (stored as `past_traj`).
        current  : the current scene itself. It is kept SEPARATE from the past
                   and lives under `current_state` in the output sample, never
                   inside `past_traj`.
        future   : up to `pred_len` scenes strictly AFTER the current scene
                   (stored as `future_traj`).

    This class owns everything that is identical across datasets: the common
    constructor arguments and their validation, dataset subsampling, the
    windowing index math, and the partial-future selection rule. Subclasses
    only implement how to read their raw data and how to turn it into the
    unified sample dict.

    Observation modes
    -----------------
    * Offline / standard evaluation: a window is kept only if it has the full
      observation (`sample_obs_len == obs_len`) and the full future
      (`pred_len`). This is the setting used for training and benchmark eval.
    * Online evaluation (tracker mimicry): `sample_obs_len` can be smaller than
      `obs_len` (the minimum history a tracker needs before it can predict),
      and `allow_partial_future` keeps agents whose future is cut short by the
      end of the scenario, as long as at least `min_future_len` future scenes
      remain to score the prediction against.
    """

    def __init__(
        self,
        obs_len,
        pred_len,
        sample_obs_len=None,
        allow_partial_future=False,
        min_future_len=1,
        sliding_window=1,
        sample_fraction=1.0,
        sample_seed=42,
    ):
        """
        Initialize the shared dataset configuration.

        Args:
            obs_len (int): Full observation length in scenes used for offline
                training and evaluation.
            pred_len (int): Prediction horizon in scenes (number of future
                scenes a sample targets).
            sample_obs_len (int or None): Number of observed scenes a sample
                must have. Defaults to `obs_len` (offline mode). A smaller value
                (>= 2) enables online tracker-style evaluation. Must not exceed
                `obs_len`.
            allow_partial_future (bool): If True, keep windows whose future is
                shorter than `pred_len` (down to `min_future_len`). Used for
                online evaluation near the end of a scenario.
            min_future_len (int): Minimum number of future scenes a window must
                have when `allow_partial_future` is True. Must be in
                [1, pred_len].
            sliding_window (int): Stride between consecutive window centers
                within a scenario. Must be positive.
            sample_fraction (float or None): Fraction of the data to keep, in
                (0, 1]. None or 1.0 keeps everything.
            sample_seed (int): Seed for the deterministic subsampling RNG.

        Returns:
            None
        """
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)

        # Number of observed scenes a sample must have. Defaults to obs_len
        # (offline). A smaller value enables online tracker-style evaluation.
        self.sample_obs_len = self._resolve_sample_obs_len(sample_obs_len)

        # Number of PAST scenes (current scene excluded). The current scene is
        # the observation point, so past length is one less than the number of
        # observed scenes.
        self.num_past = self.sample_obs_len - 1

        self.allow_partial_future = bool(allow_partial_future)
        self.min_future_len = self._resolve_min_future_len(min_future_len)
        self.sliding_window = self._resolve_sliding_window(sliding_window)

        self.sample_fraction = self._resolve_sample_fraction(sample_fraction)
        self.sample_seed = int(sample_seed)
        self._trajectory_tagger = TrajectoryTagger()

    # ------------------------------------------------------------------ #
    # Argument validation                                                #
    # ------------------------------------------------------------------ #

    def _resolve_sample_obs_len(self, sample_obs_len):
        """
        Validate the observed length and default it to obs_len when unset.

        Args:
            sample_obs_len (int or None): Requested observed length, or None to
                default to `self.obs_len`.

        Returns:
            int: The validated observed length, in [2, obs_len].

        Raises:
            ValueError: If the value is below 2 or greater than `obs_len`.
        """
        if sample_obs_len is None:
            sample_obs_len = self.obs_len
        sample_obs_len = int(sample_obs_len)
        if sample_obs_len < 2:
            raise ValueError("sample_obs_len must be at least 2.")
        if sample_obs_len > self.obs_len:
            raise ValueError("sample_obs_len cannot be greater than obs_len.")
        return sample_obs_len

    def _resolve_min_future_len(self, min_future_len):
        """
        Validate the minimum future length kept under partial-future mode.

        Args:
            min_future_len (int): Requested minimum future length.

        Returns:
            int: The validated minimum future length, in [1, pred_len].

        Raises:
            ValueError: If the value is below 1 or greater than `pred_len`.
        """
        min_future_len = int(min_future_len)
        if min_future_len < 1:
            raise ValueError("min_future_len must be at least 1.")
        if min_future_len > self.pred_len:
            raise ValueError("min_future_len cannot be greater than pred_len.")
        return min_future_len

    @staticmethod
    def _resolve_sliding_window(sliding_window):
        """
        Validate the stride between consecutive window centers.

        Args:
            sliding_window (int): Requested stride.

        Returns:
            int: The validated, positive stride.

        Raises:
            ValueError: If the value is not positive.
        """
        sliding_window = int(sliding_window)
        if sliding_window <= 0:
            raise ValueError("sliding_window must be positive.")
        return sliding_window

    @staticmethod
    def _resolve_sample_fraction(sample_fraction):
        """
        Validate the dataset subsampling fraction.

        Args:
            sample_fraction (float or None): Requested fraction in (0, 1], or
                None to keep everything.

        Returns:
            float: The validated fraction in (0, 1] (1.0 when None).

        Raises:
            ValueError: If the value is outside (0, 1].
        """
        if sample_fraction is None:
            return 1.0
        sample_fraction = float(sample_fraction)
        if sample_fraction <= 0.0 or sample_fraction > 1.0:
            raise ValueError("sample_fraction must be in the interval (0, 1].")
        return sample_fraction

    # ------------------------------------------------------------------ #
    # Dataset subsampling                                                #
    # ------------------------------------------------------------------ #

    def _apply_trajectory_tags(self, sample):
        """
        Tag every object's future trajectory with a motion pattern, in place.

        Writes obj["tags"]["motion_pattern"] for each object in the sample using
        TrajectoryTagger on obj["future_traj"]. Objects with an empty or
        too-short future are tagged "stationary" by the tagger. The sample is
        returned for convenience.

        Args:
            sample (dict): A built sample with an "objects" list, each object
                having a "future_traj".

        Returns:
            dict: The same sample, with obj["tags"] populated on each object.
        """
        for obj in sample.get("objects", []):
            future_traj = obj.get("future_traj")
            if future_traj is None:
                future_traj = []
            label = self._trajectory_tagger.tag_trajectory(future_traj)
            tags = obj.get("tags")
            if not isinstance(tags, dict):
                tags = {}
                obj["tags"] = tags
            tags["motion_pattern"] = label
        return sample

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

    def window_current_indices(self, num_scenes):
        """
        Return the list of current-scene indices for a scenario of
        `num_scenes` scenes.

        Each returned index `c` is a valid observation point: it has enough
        scenes before it for the past (`num_past`) and enough scenes after it
        for the future. The minimum required future length is `pred_len` in
        offline mode, or `min_future_len` when partial futures are allowed.

        Args:
            num_scenes (int): Number of scenes in the scenario.

        Returns:
            list[int]: Current-scene indices (one per window), strided by
                `sliding_window`. Empty if the scenario is too short to yield
                any valid window.
        """
        required_future = self.min_future_len if self.allow_partial_future else self.pred_len

        # Need num_past scenes before the current one and required_future after.
        if num_scenes < self.num_past + 1 + required_future:
            return []

        first_current = self.num_past
        last_current = num_scenes - required_future - 1
        return list(range(first_current, last_current + 1, self.sliding_window))

    def future_indices(self, num_scenes, current_index):
        """
        Return the future-scene indices for a window centered on
        `current_index`, or None if the window cannot satisfy the future-length
        requirement.

        Offline mode requires exactly `pred_len` future scenes. Partial-future
        mode accepts as few as `min_future_len` (capped at `pred_len`),
        allowing windows near the end of a scenario to be kept.

        Args:
            num_scenes (int): Number of scenes in the scenario.
            current_index (int): Index of the current (observation) scene.

        Returns:
            list[int] or None: Future-scene indices (length in
                [min_future_len, pred_len] for partial mode, exactly `pred_len`
                for offline mode), or None if the requirement is not met.
        """
        stop = min(num_scenes, current_index + 1 + self.pred_len)
        indices = list(range(current_index + 1, stop))

        if not self.allow_partial_future:
            return indices if len(indices) == self.pred_len else None

        return indices if len(indices) >= self.min_future_len else None

    def past_indices(self, current_index):
        """
        Return the past-scene indices (current scene excluded).

        Args:
            current_index (int): Index of the current (observation) scene.

        Returns:
            list[int]: The `num_past` scene indices immediately before
                `current_index`, in chronological order.
        """
        return list(range(current_index - self.num_past, current_index))

    # ------------------------------------------------------------------ #
    # Dataset protocol                                                   #
    # ------------------------------------------------------------------ #

    def __len__(self):
        """
        Return the number of built samples.

        Args:
            None

        Returns:
            int: Number of samples produced by windowing.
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
