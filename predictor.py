#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from training.registry import build_model


class Predictor:
    """
    Public runtime API for reconstructing a model and producing predictions.

    Predictor reconstructs the trained model from its resolved checkpoint
    configuration. The model owns the inference contract and all preprocessing,
    forward, and postprocessing behavior; Predictor passes user samples directly
    to ``model.predict``. It does not know about datasets or dataloaders and does
    not compute losses or metrics.
    """

    def __init__(
        self,
        checkpoint_path,
        checkpoint,
        config,
        device,
        model,
    ):
        self.checkpoint_path = str(checkpoint_path)
        self.checkpoint = checkpoint
        self.config = config
        self.device = torch.device(device)
        self.model = model

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, device="cpu"):
        device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config = checkpoint.get("config")
        if not isinstance(config, dict):
            raise ValueError(
                "Checkpoint does not contain a resolved config. "
                "Retrain the model with the current checkpoint format."
            )

        model = build_model(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        return cls(
            checkpoint_path=checkpoint_path,
            checkpoint=checkpoint,
            config=config,
            device=device,
            model=model,
        )

    @torch.no_grad()
    def predict(self, samples):
        """Pass public inference samples directly to the reconstructed model."""
        self.model.eval()
        return self.model.predict(samples)
