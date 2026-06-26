#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .trajectory_postprocessor import TrajectoryPostprocessor


def build_postprocessor(cfg):
    if cfg is None:
        return None

    name = cfg["name"].lower()
    params = cfg.get("params", {})

    if name == "trajectory":
        return TrajectoryPostprocessor(**params)

    raise ValueError(f"Unknown postprocessor: {name}")
