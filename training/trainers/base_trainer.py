#!/usr/bin/env python3

from abc import ABC, abstractmethod


class BaseTrainer(ABC):
    """Common runtime contract for all training strategies."""

    @staticmethod
    def _set_loader_epoch(loader, epoch):
        """Notify epoch-aware loaders before progress sizing or iteration."""
        set_epoch = getattr(loader, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)

    @abstractmethod
    def fit(self, train_loader, val_loader=None):
        """Train a model using this strategy."""
        raise NotImplementedError
