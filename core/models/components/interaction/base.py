#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod

import torch.nn as nn


class InteractionEncoder(nn.Module, ABC):
    """
    Base interface for agent-agent interaction encoders.

    Interaction encoders consume feature dictionaries produced by
    `modules.preprocessors.interaction`. They should not build grids,
    neighbor lists, or pairwise assignments themselves.

    Returns:
        interaction_embedding: [B, N, D]
            One interaction feature vector per agent.
    """

    @abstractmethod
    def forward(self, features):
        pass
