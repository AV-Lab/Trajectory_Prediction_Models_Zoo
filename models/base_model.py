#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for TrajZoo prediction models.

    A model owns its full input/output path and must implement four methods:

        preprocess(batch)  -> arrange a raw loader batch into model-ready tensors
                              (input/output/metadata), preserving object order.
        forward(...)       -> run the network and return RAW output (used by
                              training and losses).
        postprocess(...)   -> convert raw output into final absolute trajectories
                              (model-specific, since it must route its own output
                              shape and inputs to the postprocessor).
        predict(batch)     -> the inference/API path: preprocess -> forward ->
                              postprocess, returning both raw and final output.

    The base provides a default `predict` that chains the other three in order;
    a model may override it when it needs a different orchestration. Predictions
    are returned in the SAME ORDER as the objects in the batch, so callers can
    re-associate results with the batch by position.
    """

    def __init__(self, preprocessor=None, postprocessor=None):
        """
        Initialize the base model.

        Args:
            preprocessor (object or None): Trajectory preprocessor used to build
                model-ready tensors from raw objects.
            postprocessor (object or None): Postprocessor used to convert raw
                output into absolute trajectories.
        """
        super().__init__()
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor

    @abstractmethod
    def preprocess(self, batch):
        """
        Arrange a raw loader batch into model-ready tensors.

        Implementations must preserve object order and count (no silent drops),
        so that predictions align with the batch by position.

        Args:
            batch (dict): A raw loader batch.

        Returns:
            dict: A model batch containing at least "input" (and typically
                "output" and "metadata").
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, *args, **kwargs):
        """
        Run the network and return raw model output (used by training/losses).

        Returns:
            torch.Tensor or dict: The raw model output.
        """
        raise NotImplementedError

    @abstractmethod
    def postprocess(self, *args, **kwargs):
        """
        Convert raw model output into final absolute trajectories.

        Returns:
            torch.Tensor or dict: The postprocessed output.
        """
        raise NotImplementedError

    def predict(self, batch):
        """
        Inference/API path: preprocess -> forward -> postprocess.

        Predictions are returned in the same order as the objects in the batch.

        Args:
            batch (dict): A raw loader batch.

        Returns:
            tuple: (raw_output, final_output). `raw_output` is the network's raw
                output (for losses / uncertainty); `final_output` is the absolute
                trajectory prediction. Both are ordered to match the batch.
        """
        model_batch = self.preprocess(batch)
        raw_output = self.forward(model_batch["input"])
        final_output = self.postprocess(raw_output, model_batch["input"])
        return raw_output, final_output