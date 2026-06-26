#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch.optim as optim


def build_optimizer(parameters, cfg):
    name = cfg["name"].lower()
    params = cfg.get("params", {})

    if name == "adam":
        return optim.Adam(parameters, **params)

    if name == "sgd":
        return optim.SGD(parameters, **params)

    if name == "adamw":
        return optim.AdamW(parameters, **params)

    raise ValueError(f"Unknown optimizer: {name}")