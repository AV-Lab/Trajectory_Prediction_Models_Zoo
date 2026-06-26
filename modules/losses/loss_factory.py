#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .mse_loss import MSELoss
from .nll_loss import NLLLoss
from .bivariate_nll_loss import BivariateNLLLoss


def build_loss(cfg):
    name = cfg["name"].lower()
    params = cfg.get("params", {})

    if name == "mse":
        return MSELoss(**params)

    if name == "nll":
        return NLLLoss(**params)

    if name == "bivariate_nll":
        return BivariateNLLLoss(**params)

    raise ValueError(f"Unknown loss: {name}")