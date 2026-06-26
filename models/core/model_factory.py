#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .lstm.lstm import LSTMModel


LSTM_MODEL_TYPES = {
    "lstm": "point",
    "lstm_gaussian": "gaussian", #[mu_x, mu_y, log_var_x, log_var_y]
    "lstm_bivariate": "bivariate_gaussian", #[mu_x, mu_y, log_sx, log_sy, rho_raw]
    "lstm_bivariate_gaussian": "bivariate_gaussian",  #[mu_x, mu_y, log_sx, log_sy, rho_raw]
}


def build_model(cfg):
    name = cfg["name"].lower()
    params = dict(cfg.get("params", {}))

    if name in LSTM_MODEL_TYPES:
        if name == "lstm":
            params.setdefault("output_type", LSTM_MODEL_TYPES[name])
        else:
            params["output_type"] = LSTM_MODEL_TYPES[name]
        return LSTMModel(**params)

    raise ValueError(f"Unknown model: {name}")
