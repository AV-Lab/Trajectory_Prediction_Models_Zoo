#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch

from predictors.base_predictor import BasePredictor
from models.core.model_factory import build_model
from modules.preprocessors.preprocessor_factory import build_preprocessor
from modules.postprocessors.postprocessor_factory import build_postprocessor


class LSTMPredictor(BasePredictor):
    def __init__(
        self,
        model,
        preprocessor=None,
        postprocessor=None,
        device="cpu",
        checkpoint_path=None,
        checkpoint=None,
    ):
        super().__init__(device=device)

        self.model = model.to(self.device)
        self.model.eval()
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.checkpoint_path = checkpoint_path
        self.checkpoint = checkpoint

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device="cpu"):
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model_name = checkpoint.get("model_name", "lstm")
        model_params = checkpoint["model_params"]
        model = build_model({
            "name": model_name,
            "params": model_params,
        })
        model.load_state_dict(checkpoint["model_state_dict"])

        preprocessor = None
        preprocessor_name = checkpoint.get("preprocessor_name")
        preprocessor_params = checkpoint.get("preprocessor_params", {})

        if preprocessor_name is not None:
            preprocessor = build_preprocessor({
                "name": preprocessor_name,
                "params": preprocessor_params,
            })

        postprocessor = None
        postprocessor_name = checkpoint.get("postprocessor_name")
        postprocessor_params = checkpoint.get("postprocessor_params", {})

        if postprocessor_name is None and preprocessor_name == "displacement":
            postprocessor_name = "trajectory"
            postprocessor_params = {"prediction_type": "displacement"}

        if postprocessor_name is not None:
            postprocessor = build_postprocessor({
                "name": postprocessor_name,
                "params": postprocessor_params,
            })

        return cls(
            model=model,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            device=device,
            checkpoint_path=checkpoint_path,
            checkpoint=checkpoint,
        )

    def _to_tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device, dtype=torch.float32)
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    def _prepare_inputs(self, past_trajectory):
        obs = self._to_tensor(past_trajectory)

        if obs.dim() == 2:
            obs = obs.unsqueeze(0)

        if obs.dim() != 3 or obs.size(-1) != 2:
            raise ValueError("past_trajectory must have shape [T, 2] or [N, T, 2].")

        last_position = obs[:, -1, :]

        if self.preprocessor is None:
            return obs, last_position

        processed_items = []
        for traj in obs.detach().cpu():
            processed = self.preprocessor.process_observation(traj)
            if processed is None:
                raise ValueError("Each observation must contain at least two points.")
            processed_items.append(processed)

        if processed_items and "obs_disp" in processed_items[0]:
            model_input = torch.stack([item["obs_disp"] for item in processed_items])
        else:
            model_input = torch.stack([item["obs_traj"] for item in processed_items])

        last_position = torch.stack([item["last_position"] for item in processed_items])
        return model_input.to(self.device), last_position.to(self.device)

    def _postprocess_outputs(self, pred, last_position=None):
        raw_predictions = pred.detach()

        if self.postprocessor is None:
            predictions = raw_predictions[..., :2]
        else:
            predictions = self.postprocessor.process(raw_predictions, last_position)

        return {
            "predictions": predictions.detach().cpu(),
            "raw_predictions": raw_predictions.cpu(),
        }

    @torch.no_grad()
    def predict(self, past_trajectory):
        obs, last_position = self._prepare_inputs(past_trajectory)

        if self.checkpoint is None:
            raise ValueError("Checkpoint metadata is required to infer pred_len.")
        pred_len = self.checkpoint["preprocessor_params"]["pred_len"]

        pred = self.model(obs, pred_len)
        return self._postprocess_outputs(pred, last_position=last_position)
