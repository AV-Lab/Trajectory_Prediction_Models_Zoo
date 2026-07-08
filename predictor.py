#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from training.registry import build_component


class Predictor:
    """
    Runtime API for loading a trained checkpoint and producing predictions.

    The predictor owns only inference-time components: model, trajectory
    preprocessor, postprocessor, and optional map/interaction preprocessors.
    It does not build datasets, compute losses, or accumulate metrics.
    """

    def __init__(
        self,
        checkpoint_path,
        checkpoint,
        config,
        device,
        trained_obs_len,
        trained_pred_len,
        model,
        preprocessor,
        postprocessor,
        map_preprocessor,
        interaction_preprocessor,
    ):
        self.checkpoint_path = str(checkpoint_path)
        self.checkpoint = checkpoint
        self.config = config
        self.device = torch.device(device)

        self.model = model
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.map_preprocessor = map_preprocessor
        self.interaction_preprocessor = interaction_preprocessor

        self.trained_obs_len = int(trained_obs_len)
        self.trained_pred_len = int(trained_pred_len)
        self.obs_len = self.trained_obs_len
        self.pred_len = self.trained_pred_len

        self.model_config = config["model"]
        self.head_config = config["head"]
        self.preprocessor_config = config["preprocessor"]
        self.postprocessor_config = config["postprocessor"]
        self.dataloader_config = config["dataloader"]
        self.map_preprocessor_config = config["map_preprocessor"]
        self.map_encoder_config = config["map_encoder"]
        self.interaction_preprocessor_config = config["interaction_preprocessor"]
        self.interaction_encoder_config = config["interaction_encoder"]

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

        data_cfg = config["data"]
        trained_obs_len = int(data_cfg["obs_len"])
        trained_pred_len = int(data_cfg["pred_len"])

        model = build_component("model", config["model"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        preprocessor = build_component("preprocessor", config["preprocessor"])
        postprocessor = build_component("postprocessor", config["postprocessor"])
        map_preprocessor = build_component("map_preprocessor", config["map_preprocessor"])
        interaction_preprocessor = build_component(
            "interaction_preprocessor",
            config["interaction_preprocessor"],
        )

        return cls(
            checkpoint_path=checkpoint_path,
            checkpoint=checkpoint,
            config=config,
            device=device,
            trained_obs_len=trained_obs_len,
            trained_pred_len=trained_pred_len,
            model=model,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            map_preprocessor=map_preprocessor,
            interaction_preprocessor=interaction_preprocessor,
        )

    @torch.no_grad()
    def predict(self, samples):
        batch = self._preprocess_samples(samples)
        batch = self._move_to_device(batch)
        raw_output = self.model(batch["input"])
        prediction = self._postprocess(raw_output, batch)
        return {
            "raw_output": raw_output,
            "prediction": prediction,
            "batch": batch,
        }

    def _preprocess_samples(self, samples):
        if isinstance(samples, dict):
            samples = [samples]
        elif isinstance(samples, (list, tuple)):
            samples = list(samples)
        else:
            raise TypeError("Predictor.predict expects a raw sample dict or a list of samples.")

        if not samples:
            raise ValueError("Predictor.predict received no samples.")

        for sample in samples:
            if not isinstance(sample, dict) or "objects" not in sample:
                raise TypeError("Each prediction sample must be a raw dataset sample with objects.")

        if not hasattr(self.model, "preprocess"):
            raise TypeError(
                "Loaded model does not implement preprocess(...). "
                "Models must own preprocessing now that PreprocessingPipeline is removed."
            )

        return self.model.preprocess(samples)

    def _postprocess(self, raw_output, batch):
        if self.postprocessor is None:
            return raw_output

        output = batch.get("output", {})
        model_input = batch.get("input", {})
        last_position = output.get(
            "last_position",
            batch.get("last_position", model_input.get("last_position")),
        )
        return self.postprocessor.process(raw_output, last_position=last_position)

    def _move_to_device(self, value):
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {
                key: self._move_to_device(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self._move_to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._move_to_device(item) for item in value)
        return value
