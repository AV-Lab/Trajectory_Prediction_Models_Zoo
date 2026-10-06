#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

import torch.nn as nn

from core.modules.preprocessors.trajectory.caching import (
    copy_trajectory_features,
    trajectory_cache_signature,
)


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

    Every concrete ``predict()`` implementation is responsible for returning
    at least this public contract::

        {
            "trajectories": Tensor[..., K, pred_len, D],
            "probabilities": Tensor[..., K] or None,
            "covariances": Tensor[..., K, pred_len, D, D] or None,
        }

    ``K`` is the number of trajectory modes. Probabilities may be ``None`` when
    the model does not estimate mode probabilities. When present, they must be
    finite, nonnegative, share the trajectories' device and dtype, and sum to
    one over ``K``. Covariances, when present, describe the corresponding
    absolute trajectory positions and must share the trajectories' batch,
    mode, time, coordinate, device, and dtype dimensions. A deterministic or
    fused model uses ``K=1`` and may leave probabilities as ``None``. Models
    may include alignment metadata such as ``track_ids`` alongside these
    fields. Construction of this dictionary belongs to the concrete model
    because only that model knows the meaning of its outputs; it is not
    delegated to a postprocessor or global conversion utility.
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

    def _preprocess_object(self, obj, *, obs_len=None, pred_len=None):
        """Resolve cached per-object tensors or preprocess a raw object.

        Cached records precede model-specific filtering and batch padding. A
        cached ``None`` retains the preprocessor's unusable-history semantics;
        copied tensors prevent consumers from mutating another visit's record.
        Ordinary inference objects require neither a cache nor filesystem I/O.
        """
        obs_len = self.obs_len if obs_len is None else obs_len
        pred_len = self.pred_len if pred_len is None else pred_len
        if "_trajectory_cache" in obj:
            cached = obj["_trajectory_cache"]
            if not isinstance(cached, dict) or "features" not in cached:
                raise ValueError("Invalid per-object trajectory cache record.")
            expected = trajectory_cache_signature(self.preprocessor, obs_len, pred_len)
            if cached.get("signature") != expected:
                raise ValueError("Trajectory cache signature does not match preprocessing.")
            features = cached["features"]
            if features is not None and not isinstance(features, dict):
                raise ValueError("Trajectory cache features must be a dictionary or None.")
            return copy_trajectory_features(features)
        return self.preprocessor.process(
            past_traj=obj.get("past_traj", []),
            current_state=obj.get("current_state"),
            future_traj=obj.get("future_traj"),
            obs_len=obs_len,
            pred_len=pred_len,
        )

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
            dict: ``trajectories``, ``probabilities``, and ``covariances``
                following the class-level public contract, optionally with
                model-specific alignment metadata.
        """
        raise NotImplementedError
