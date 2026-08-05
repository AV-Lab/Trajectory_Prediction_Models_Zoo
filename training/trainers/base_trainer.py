#!/usr/bin/env python3

from abc import ABC, abstractmethod


class BaseTrainer(ABC):
    """Common runtime contract for all training strategies."""

    @abstractmethod
    def fit(self, train_loader, val_loader=None):
        """Train a model using this strategy."""
        raise NotImplementedError
