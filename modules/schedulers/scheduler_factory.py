#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from torch.optim.lr_scheduler import StepLR, MultiStepLR, CosineAnnealingLR


def build_scheduler(optimizer, cfg):
    if cfg is None:
        return None

    name = cfg["name"].lower()
    params = cfg.get("params", {})

    if name == "step_lr":
        return StepLR(optimizer, **params)

    if name == "multistep_lr":
        return MultiStepLR(optimizer, **params)

    if name == "cosine_annealing":
        return CosineAnnealingLR(optimizer, **params)

    raise ValueError(f"Unknown scheduler: {name}")