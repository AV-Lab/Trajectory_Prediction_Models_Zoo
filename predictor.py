#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from training.registry import build_model, fetch_component, resolve_component_config
from tuning.tuning_parameters import apply_tuned_params
from utils.sequence_lengths import resolve_sequence_length


class Predictor:
    """
    Public runtime API for reconstructing a model and producing predictions.

    Predictor reconstructs a model either from a resolved analytical-model
    configuration or from a resolved configuration plus checkpoint weights.
    The model owns preprocessing, forward, postprocessing, and its public
    prediction contract. Predictor does not know about datasets, dataloaders,
    losses, or metrics.
    """

    def __init__(self):
        """Create an empty instance populated by a public factory method."""
        pass

    @classmethod
    def from_config(
        cls,
        model_name,
        obs_len,
        pred_len,
        params=None,
        device="cpu",
        fps=None,
    ):
        """Construct an analytical model from its registry configuration.

        Args:
            model_name (str): Registered model name or alias.
            obs_len (int or str): Maximum observation length in points or
                seconds.
            pred_len (int or str): Prediction horizon in points or seconds.
            params (dict or str or Path or None): Optional model overrides or
                tuned-parameter YAML file.
            device (str or torch.device): Runtime prediction device.
            fps (float or None): Trajectory frequency required when either
                sequence length is provided as a string.

        Returns:
            Predictor: Reconstructed predictor ready for ``predict()``.
        """
        try:
            model_spec = fetch_component("model", model_name)
        except ValueError as error:
            raise ValueError(
                f"Model configuration not found for {model_name!r}."
            ) from error
        if model_spec.metadata["trainable"]:
            raise ValueError(
                f"model/{model_spec.name} requires a checkpoint for inference."
            )

        length_uses_string = isinstance(obs_len, str) or isinstance(pred_len, str)
        if length_uses_string and fps is None:
            raise ValueError(
                "fps is required when obs_len or pred_len is provided as a string."
            )
        obs_len = resolve_sequence_length(obs_len, fps, "obs_len")
        pred_len = resolve_sequence_length(pred_len, fps, "pred_len")
        model_params = {"obs_len": obs_len, "pred_len": pred_len}
        if isinstance(params, dict):
            model_params.update(params)
            model_params["obs_len"] = obs_len
            model_params["pred_len"] = pred_len

        config = {
            "model": resolve_component_config(
                "model",
                {"name": model_spec.name, "params": model_params},
            ),
            "obs_len": obs_len,
            "pred_len": pred_len,
        }
        if params is not None and not isinstance(params, dict):
            config = apply_tuned_params(config, params)
            config["obs_len"] = config["model"]["params"]["obs_len"]
            config["pred_len"] = config["model"]["params"]["pred_len"]

        device = torch.device(device)
        model = build_model(config)
        model.to(device)
        model.eval()
        predictor = cls()
        predictor.model = model
        predictor.config = config
        predictor.device = device
        return predictor

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device="cpu"):
        """Reconstruct a trained model from a TrajZoo checkpoint.

        Args:
            checkpoint_path (str or Path): Checkpoint containing the resolved
                configuration and model state.
            device (str or torch.device): Runtime prediction device.

        Returns:
            Predictor: Reconstructed predictor ready for ``predict()``.
        """
        device = torch.device(device)
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        except Exception as error:
            raise ValueError(
                f"Could not load checkpoint {checkpoint_path!s}."
            ) from error

        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain a dictionary.")

        config = checkpoint.get("config")
        if not isinstance(config, dict):
            raise ValueError("Checkpoint does not contain a resolved config.")
        if "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain model_state_dict.")

        model = build_model(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        predictor = cls()
        predictor.model = model
        predictor.config = config
        predictor.device = device
        return predictor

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
        """Return the model's public prediction contract on the CPU."""
        self.model.eval()
        prediction = self.model.predict(samples)

        if not isinstance(prediction, dict):
            raise TypeError("Model predict() must return a dictionary.")
        if "trajectories" not in prediction:
            raise KeyError("Model prediction is missing trajectories.")
        if "track_ids" not in prediction:
            raise KeyError("Model prediction is missing track_ids.")

        prediction = dict(prediction)
        for key in ("trajectories", "probabilities", "covariances"):
            value = prediction.get(key)
            if torch.is_tensor(value):
                prediction[key] = value.detach().cpu()
        return prediction
