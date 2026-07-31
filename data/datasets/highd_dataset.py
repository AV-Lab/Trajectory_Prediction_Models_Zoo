#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Trajectory-only reader for the highD highway dataset."""

import math
from collections import OrderedDict
from pathlib import Path

from .base_dataset import BaseTrajectoryDataset
from .levelx_dataset import LevelXDataset


class HighDDataset(LevelXDataset):
    """Lazy native reader for highD vehicle trajectories.

    highD shares the recording/window layout used by the LevelX releases but
    has a distinct CSV schema, category vocabulary, and no vector map. This
    class exposes that contract independently and rejects map loading.
    """

    DATASET_NAME = "highd"
    MAPPING_FILENAME = "highd.xml"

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
        load_map,
        **kwargs,
    ):
        """Index highD recordings and construct lazy trajectory windows.

        Args:
            root: highD directory containing the native ``data`` folder.
            split: Recording-level ``train``, ``val``, or ``test`` partition.
            obs_len: Full observation length including the current state.
            pred_len: Number of sampled future states.
            frame_step: Raw-frame interval between trajectory states.
            split_seed: Seed for deterministic recording-level partitioning.
            train_ratio: Fraction of recordings assigned to training.
            val_ratio: Fraction of recordings assigned to validation.
            recording_cache_size: Number of parsed recording CSVs retained.
            load_map: Must be false because highD provides no vector map.
            **kwargs: Shared windowing and sampling parameters.

        Returns:
            None.
        """
        self.root = Path(root)
        self.variant = "highd"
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
        self.load_map = bool(load_map)
        self.has_future = True
        self.class_mapping = self._load_class_mapping()
        self._recording_cache = OrderedDict()
        self._validate_parameters()

        self.data_path = self.root / "data"
        if not self.data_path.is_dir():
            raise FileNotFoundError(f"highD data directory not found: {self.data_path}")
        recordings = self._discover_recordings()
        recordings = self._partition_recordings(recordings)
        recordings = self.select_fraction(recordings)
        self.recordings = {item["recording_id"]: item for item in recordings}
        self.samples = self._build_sample_references(recordings)

    def _validate_parameters(self):
        """Validate highD temporal, split, cache, and map parameters.

        Args:
            None.

        Returns:
            None.
        """
        BaseTrajectoryDataset._validate_parameters(self)
        if self.frame_step <= 0:
            raise ValueError("frame_step must be positive.")
        if self.train_ratio <= 0.0 or self.val_ratio <= 0.0:
            raise ValueError("train_ratio and val_ratio must be positive.")
        if self.train_ratio + self.val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio must be less than one.")
        if self.recording_cache_size <= 0:
            raise ValueError("recording_cache_size must be positive.")
        if self.load_map:
            raise ValueError("highD does not provide a vector map.")

    def _parse_track_metadata(self, path):
        """Normalize one native highD track-metadata file.

        Args:
            path: Native ``tracksMeta.csv`` path.

        Returns:
            Track metadata dictionaries with the shared internal field names.
        """
        records = []
        for row in self._read_rows(path):
            records.append({
                "track_id": int(row["id"]),
                "initial_frame": int(row["initialFrame"]),
                "final_frame": int(row["finalFrame"]),
                "raw_class": row["class"].strip(),
                "length": float(row["width"]),
                "width": float(row["height"]),
            })
        return records

    def _parse_track_state(self, row):
        """Normalize one native highD trajectory row.

        Args:
            row: Raw highD CSV dictionary.

        Returns:
            State dictionary with centre position, inferred heading, and
            velocity in the common trajectory contract.
        """
        velocity = [float(row["xVelocity"]), float(row["yVelocity"])]
        center = [
            float(row["x"]) + 0.5 * float(row["width"]),
            float(row["y"]) + 0.5 * float(row["height"]),
        ]
        speed = math.hypot(*velocity)
        heading = math.atan2(velocity[1], velocity[0]) if speed > 0.0 else 0.0
        return {
            "track_id": int(row["id"]),
            "frame": int(row["frame"]),
            "center": center,
            "heading": heading,
            "velocity": velocity,
        }
