#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .displacement_preprocessor import DisplacementPreprocessor


def build_preprocessor(cfg):
    name = cfg["name"].lower()
    params = cfg.get("params", {})

    if name == "displacement":
        return DisplacementPreprocessor(**params)

    raise ValueError(f"Unknown preprocessor: {name}")