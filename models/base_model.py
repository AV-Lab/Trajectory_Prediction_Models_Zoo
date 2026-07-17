#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for TrajZoo prediction models.

    A model owns its training tensor path and its public inference path:

        preprocess(batch)  -> convert a training/evaluation loader batch into
                              model-ready tensors (input/output/metadata).
        forward(...)       -> run the network and return RAW output (used by
                              training and losses).
        postprocess(...)   -> convert raw output into final absolute trajectories
                              (model-specific, since it must route its own output
                              shape and inputs to the postprocessor).
        predict(samples)   -> accept the model's public inference input directly
                              and own inference preprocessing, device placement,
                              forward execution, and postprocessing.

    Training loader formats are not part of the public predict API. Each model
    defines the samples it accepts (for example, a track-centered model accepts
    observed trajectories, while a scene-centered model accepts the observed
    trajectories belonging to one scene).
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

    @abstractmethod
    def predict(self, samples):
        """
        Run the model-specific public inference path.

        Implementations interpret samples, prepare tensors on the model device,
        run forward, and postprocess the raw output. They must not require a
        training dataloader batch.

        Args:
            samples: Model-specific public inference input.

        Returns:
            tuple: (raw_output, final_output). `raw_output` is the network's raw
                output; `final_output` is the postprocessed prediction.
        """
        raise NotImplementedError
