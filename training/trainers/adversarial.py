#!/usr/bin/env python3

from training.trainers.base import BaseTrainer


class AdversarialTrainer(BaseTrainer):
    """Reserved trainer contract for alternating generator/discriminator updates."""

    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device

    def fit(self, train_loader, val_loader=None):
        del train_loader, val_loader
        raise NotImplementedError(
            "AdversarialTrainer is registered, but its generator/discriminator "
            "contract will be implemented with the first adversarial model."
        )
