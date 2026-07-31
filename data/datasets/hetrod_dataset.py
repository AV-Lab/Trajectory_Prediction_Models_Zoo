#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Native recording-based reader for the hetroD dataset."""

from collections import OrderedDict
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from .levelx_dataset import LevelXDataset


class HetroDDataset(LevelXDataset):
    """Lazy reader for the complete native hetroD recording collection.

    The dataset is read from the 48 automatically processed recording CSVs,
    not from the challenge package of pre-cut ScenarioNet prediction samples.
    Recording-level splits prevent overlapping temporal windows from leaking
    across train, validation, and test partitions. Native Lanelet2 maps are
    converted through the same unified map contract as other LevelX releases.
    """

    DATASET_NAME = "hetrod"
    MAPPING_FILENAME = "hetrod.xml"

    def __init__(
        self,
        root,
        split,
        obs_len,
        pred_len,
        frame_step,
        split_seed,
        train_ratio,
        val_ratio,
        recording_cache_size,
        map_connection_tolerance,
        load_map,
        **kwargs,
    ):
        """Discover native recordings and construct lazy temporal windows.

        Args:
            root: Directory containing the native hetroD release, directly or
                inside the downloaded top-level hetroD directory.
            split: Recording-level ``train``, ``val``, or ``test`` partition.
            obs_len: Full observation length including the current state.
            pred_len: Number of sampled future states.
            frame_step: Raw-frame interval between trajectory states.
            split_seed: Seed for deterministic recording-level partitioning.
            train_ratio: Fraction of recordings assigned to training.
            val_ratio: Fraction of recordings assigned to validation.
            recording_cache_size: Number of parsed recording CSVs retained.
            map_connection_tolerance: Maximum endpoint distance in metres when
                inferring Lanelet2 predecessor/successor connectivity.
            load_map: Whether samples include converted Lanelet2 geometry.
            **kwargs: Shared windowing and sampling parameters.

        Returns:
            None.
        """
        supplied_root = Path(root)
        self.root = self._find_native_release(supplied_root)
        self.variant = "hetrod"
        BaseTrajectoryDataset.__init__(
            self,
            obs_len=obs_len,
            pred_len=pred_len,
            **kwargs,
        )
        self.split = str(split)
        self.frame_step = int(frame_step)
        self.split_seed = int(split_seed)
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.recording_cache_size = int(recording_cache_size)
        self.map_connection_tolerance = float(map_connection_tolerance)
        self.load_map = bool(load_map)
        self.has_future = True
        self.class_mapping = self._load_class_mapping()
        self._recording_cache = OrderedDict()
        self._map_cache = {}
        self._validate_parameters()

        self.data_path = self.root / "data" / "01_automated_processing"
        if not self.data_path.is_dir():
            raise FileNotFoundError(
                f"hetroD recording directory not found: {self.data_path}"
            )
        recordings = self._discover_recordings()
        recordings = self._partition_recordings(recordings)
        recordings = self.select_fraction(recordings)
        self.recordings = {item["recording_id"]: item for item in recordings}
        self.samples = self._build_sample_references(recordings)

    @staticmethod
    def _find_native_release(root):
        """Resolve the directory containing native hetroD data and maps.

        Args:
            root: User-supplied dataset root.

        Returns:
            Native release directory containing ``data`` and ``maps``.
        """
        candidates = [root]
        candidates.extend(root.glob("**/hetroD-dataset-v1.0-without-Loc2"))
        matches = [
            candidate
            for candidate in candidates
            if (candidate / "data" / "01_automated_processing").is_dir()
            and (candidate / "maps").is_dir()
        ]
        unique_matches = list(dict.fromkeys(matches))
        if len(unique_matches) != 1:
            raise FileNotFoundError(
                "Expected one native hetroD release containing "
                f"data/01_automated_processing and maps under {root}, found "
                f"{unique_matches}."
            )
        return unique_matches[0]
