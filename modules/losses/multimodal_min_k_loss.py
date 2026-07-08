#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.losses.loss_utils import mask_from_output, target_from_output


class MultimodalMinKLoss(nn.Module):
    """
    Winner-takes-all K-mode trajectory loss with confidence supervision.

    Expected prediction dict:
        pred_trajs: [..., K, T, 2]
        conf_logits: [..., K]

    Expected output dict:
        target: [..., T, 2]
        mask: optional [..., T]
    """

    VALID_METRICS = {"mse", "ade", "fde"}

    def __init__(
        self,
        lambda_conf=1.0,
        selection_metric="ade",
        regression_metric=None,
        reduction="mean",
    ):
        super().__init__()

        selection_metric = str(selection_metric).lower()
        if regression_metric is None:
            regression_metric = selection_metric
        regression_metric = str(regression_metric).lower()

        if selection_metric not in self.VALID_METRICS:
            valid = ", ".join(sorted(self.VALID_METRICS))
            raise ValueError(f"selection_metric must be one of: {valid}.")
        if regression_metric not in self.VALID_METRICS:
            valid = ", ".join(sorted(self.VALID_METRICS))
            raise ValueError(f"regression_metric must be one of: {valid}.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be one of: mean, sum, none.")

        self.lambda_conf = float(lambda_conf)
        self.selection_metric = selection_metric
        self.regression_metric = regression_metric
        self.reduction = reduction

    def _validate_prediction(self, pred):
        if not isinstance(pred, dict):
            raise ValueError("MultimodalMinKLoss expects a prediction dict.")
        if "pred_trajs" not in pred:
            raise ValueError("prediction dict is missing pred_trajs.")
        if self.lambda_conf > 0.0 and "conf_logits" not in pred:
            raise ValueError("prediction dict is missing conf_logits.")

    def _default_mask(self, target):
        return torch.ones(target.shape[:-1], dtype=torch.bool, device=target.device)

    def _final_indices(self, mask):
        time_ids = torch.arange(mask.size(-1), device=mask.device)
        while time_ids.dim() < mask.dim():
            time_ids = time_ids.unsqueeze(0)
        return torch.where(mask, time_ids, torch.zeros_like(time_ids)).max(dim=-1).values

    def _per_mode_error(self, pred_trajs, target, mask, metric):
        target = target.unsqueeze(-3)
        mask = mask.to(device=pred_trajs.device, dtype=torch.bool)
        mode_mask = mask.unsqueeze(-2)
        lengths = mask.sum(dim=-1).clamp_min(1).to(dtype=pred_trajs.dtype)

        diff = pred_trajs[..., :2] - target[..., :2]
        distances = torch.linalg.norm(diff, dim=-1)

        if metric == "mse":
            sq_error = torch.square(diff).sum(dim=-1)
            return (sq_error * mode_mask).sum(dim=-1) / (lengths.unsqueeze(-1) * 2.0)

        if metric == "ade":
            return (distances * mode_mask).sum(dim=-1) / lengths.unsqueeze(-1)

        final_indices = self._final_indices(mask).long()
        gather_index = final_indices.unsqueeze(-1).unsqueeze(-1)
        gather_index = gather_index.expand(*final_indices.shape, pred_trajs.size(-3), 1)
        return distances.gather(dim=-1, index=gather_index).squeeze(-1)

    def _best_mode_prediction(self, pred_trajs, best_mode):
        gather_index = best_mode.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        gather_index = gather_index.expand(
            *best_mode.shape,
            1,
            pred_trajs.size(-2),
            pred_trajs.size(-1),
        )
        return pred_trajs.gather(dim=-3, index=gather_index).squeeze(-3)

    def _confidence_loss(self, conf_logits, best_mode, valid_entity):
        if self.lambda_conf <= 0.0:
            return torch.zeros_like(best_mode, dtype=conf_logits.dtype)

        flat_logits = conf_logits.reshape(-1, conf_logits.size(-1))
        flat_best = best_mode.reshape(-1)
        flat_valid = valid_entity.reshape(-1)

        conf_loss = conf_logits.new_zeros(flat_best.shape)
        if flat_valid.any():
            conf_loss[flat_valid] = F.cross_entropy(
                flat_logits[flat_valid],
                flat_best[flat_valid],
                reduction="none",
            )
        return conf_loss.view_as(best_mode)

    def _reduce(self, loss, valid_entity):
        loss = torch.where(valid_entity, loss, torch.zeros_like(loss))

        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return loss.sum()

        count = valid_entity.sum()
        if count.item() == 0:
            return loss.sum() * 0.0
        return loss.sum() / count.clamp_min(1)

    def forward(self, pred, output):
        self._validate_prediction(pred)

        target = target_from_output(output)
        mask = mask_from_output(output)
        if mask is None:
            mask = self._default_mask(target)

        pred_trajs = pred["pred_trajs"]
        if pred_trajs.shape[:-3] != target.shape[:-2]:
            raise ValueError("pred_trajs leading dimensions must match target leading dimensions.")
        if pred_trajs.shape[-2:] != target.shape[-2:]:
            raise ValueError("pred_trajs and target must have matching [T, 2] dimensions.")

        mask = mask.to(device=pred_trajs.device, dtype=torch.bool)
        target = target.to(device=pred_trajs.device, dtype=pred_trajs.dtype)
        valid_entity = mask.any(dim=-1)

        selection_error = self._per_mode_error(
            pred_trajs=pred_trajs,
            target=target,
            mask=mask,
            metric=self.selection_metric,
        )
        selection_error = torch.where(
            valid_entity.unsqueeze(-1),
            selection_error,
            torch.full_like(selection_error, float("inf")),
        )
        best_mode = selection_error.argmin(dim=-1)

        best_pred = self._best_mode_prediction(pred_trajs, best_mode)
        regression_error = self._per_mode_error(
            pred_trajs=best_pred.unsqueeze(-3),
            target=target,
            mask=mask,
            metric=self.regression_metric,
        ).squeeze(-1)

        conf_loss = pred_trajs.new_zeros(best_mode.shape)
        if self.lambda_conf > 0.0:
            conf_logits = pred["conf_logits"].to(device=pred_trajs.device)
            if conf_logits.shape != best_mode.shape + (pred_trajs.size(-3),):
                raise ValueError("conf_logits must have shape [..., K].")
            conf_loss = self._confidence_loss(conf_logits, best_mode, valid_entity)

        total = regression_error + self.lambda_conf * conf_loss
        return self._reduce(total, valid_entity)
