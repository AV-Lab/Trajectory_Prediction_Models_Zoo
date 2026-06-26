#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from models.core.model_factory import LSTM_MODEL_TYPES
from predictors.lstm_predictor import LSTMPredictor


def load_predictor(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_name = checkpoint["model_name"].lower()

    if model_name in LSTM_MODEL_TYPES:
        return LSTMPredictor.from_checkpoint(checkpoint_path, device=device)

    raise ValueError(f"Unknown predictor model: {model_name}")
