#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from training.registry import build_model, fetch_component


class Predictor:
    """
    Public runtime API for reconstructing a model and producing predictions.

    Predictor reconstructs a model either from a resolved analytical-model
    configuration or from a resolved configuration plus checkpoint weights.
    The model owns preprocessing, forward, postprocessing, and its public
    prediction contract. Predictor does not know about datasets, dataloaders,
    losses, or metrics.
    """

    def __init__(
        self,
        checkpoint_path,
        checkpoint,
        config,
        device,
        model,
        model_source=None,
        output_representation=None,
    ):
        self.checkpoint_path = (
            None if checkpoint_path is None else str(checkpoint_path)
        )
        self.checkpoint = checkpoint
        self.config = config
        self.device = torch.device(device)
        self.model = model
        self.model_source = model_source or (
            "checkpoint" if checkpoint_path is not None else "config"
        )
        self.output_representation = output_representation
        self._validate_parameters()

    def _validate_parameters(self):
        """Validate configured predictor parameters.

        Args:
            None.

        Returns:
            None.
        """
        if self.model is None:
            raise ValueError("Predictor requires a model.")
        if not isinstance(self.config, dict):
            raise TypeError("Predictor config must be a dictionary.")

    @classmethod
    def from_config(cls, config, device="cpu"):
        """Construct an analytical model directly from resolved configuration."""
        model_spec = cls._model_spec(config)
        if model_spec.metadata["requires_checkpoint"]:
            raise ValueError(
                f"model/{model_spec.name} requires a checkpoint for inference."
            )

        output_representation = config.get(
            "output_representation",
            model_spec.metadata.get("output_representation"),
        )
        if not output_representation:
            raise ValueError(
                f"model/{model_spec.name} does not declare an output representation."
            )

        device = torch.device(device)
        model = build_model(config)
        model.to(device)
        model.eval()
        return cls(
            checkpoint_path=None,
            checkpoint=None,
            config=config,
            device=device,
            model=model,
            model_source="config",
            output_representation=str(output_representation),
        )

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

        model_spec = cls._model_spec(config)
        if not model_spec.metadata["requires_checkpoint"]:
            raise ValueError(
                f"model/{model_spec.name} is constructed from configuration and "
                "does not accept a checkpoint."
            )

        head_config = config.get("head")
        output_representation = (
            head_config.get("name") if isinstance(head_config, dict) else None
        )
        if not output_representation:
            output_representation = model_spec.metadata.get("output_representation")
        if not output_representation:
            raise ValueError(
                "Checkpoint config does not declare the model output representation."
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
            model_source="checkpoint",
            output_representation=str(output_representation),
        )

    @staticmethod
    def _model_spec(config):
        if not isinstance(config, dict):
            raise TypeError("Predictor configuration must be a dictionary.")
        model_cfg = config.get("model")
        if not isinstance(model_cfg, dict) or not model_cfg.get("name"):
            raise ValueError("Predictor configuration does not contain a model name.")
        return fetch_component("model", model_cfg["name"])

    @torch.no_grad()
    def predict(self, samples):
        """Pass public inference samples directly to the reconstructed model."""
        self.model.eval()
        return self.model.predict(samples)
