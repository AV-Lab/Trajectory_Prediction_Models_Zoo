#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class TrajectoryMetricsAccumulator:
    """Accumulate distance metrics for deterministic and multimodal predictions."""

    def __init__(self):
        self.ade_sum = 0.0
        self.fde_sum = 0.0
        self.min_ade_sum = 0.0
        self.min_fde_sum = 0.0
        self.num_tracks = 0
        self.num_multimodal_tracks = 0

    def update(self, prediction, target, mask=None):
        trajectories, scores, is_multimodal = self._prediction_parts(prediction)
        if trajectories.numel() == 0:
            return

        if target.size(-1) != 2:
            raise ValueError(
                "Trajectory distance metrics currently support 2D positions only."
            )
        target = target.to(
            device=trajectories.device,
            dtype=trajectories.dtype,
        )
        if mask is None:
            mask = torch.ones(
                target.shape[:-1],
                dtype=torch.bool,
                device=target.device,
            )
        else:
            mask = mask.to(device=target.device, dtype=torch.bool)

        distances = torch.linalg.norm(
            trajectories[..., :2] - target.unsqueeze(1),
            dim=-1,
        )
        lengths = mask.sum(dim=-1)
        valid = lengths > 0
        if not valid.any():
            return

        distances = distances[valid]
        valid_mask = mask[valid]
        valid_lengths = lengths[valid]
        ade_by_mode = (
            distances * valid_mask.unsqueeze(1)
        ).sum(dim=-1) / valid_lengths.unsqueeze(-1).clamp_min(1)

        time_ids = torch.arange(valid_mask.size(-1), device=valid_mask.device)
        time_ids = time_ids.unsqueeze(0).expand_as(valid_mask)
        final_indices = torch.where(
            valid_mask,
            time_ids,
            torch.zeros_like(time_ids),
        ).max(dim=-1).values
        gather_index = final_indices.view(-1, 1, 1).expand(
            -1,
            distances.size(1),
            1,
        )
        fde_by_mode = distances.gather(dim=-1, index=gather_index).squeeze(-1)

        selected_modes = self._selected_modes(scores, valid, distances.size(1))
        rows = torch.arange(distances.size(0), device=distances.device)
        self.ade_sum += ade_by_mode[rows, selected_modes].sum().item()
        self.fde_sum += fde_by_mode[rows, selected_modes].sum().item()
        self.num_tracks += int(distances.size(0))

        if is_multimodal:
            self.min_ade_sum += ade_by_mode.min(dim=-1).values.sum().item()
            self.min_fde_sum += fde_by_mode.min(dim=-1).values.sum().item()
            self.num_multimodal_tracks += int(distances.size(0))

    def compute(self):
        values = {
            "ade": None,
            "fde": None,
            "min_ade": None,
            "min_fde": None,
            "num_tracks": self.num_tracks,
            "num_multimodal_tracks": self.num_multimodal_tracks,
        }
        if self.num_tracks:
            values["ade"] = self.ade_sum / self.num_tracks
            values["fde"] = self.fde_sum / self.num_tracks
        if self.num_multimodal_tracks:
            values["min_ade"] = self.min_ade_sum / self.num_multimodal_tracks
            values["min_fde"] = self.min_fde_sum / self.num_multimodal_tracks
        return values

    @staticmethod
    def _prediction_parts(prediction):
        if isinstance(prediction, dict):
            trajectories = prediction["pred_trajs"]
            scores = prediction.get("conf_logits", prediction.get("confidences"))
            return trajectories, scores, True
        return prediction.unsqueeze(1), None, False

    @staticmethod
    def _selected_modes(scores, valid, num_modes):
        if scores is None:
            return torch.zeros(
                int(valid.sum()),
                dtype=torch.long,
                device=valid.device,
            )
        scores = scores[valid]
        if scores.size(-1) != num_modes:
            raise ValueError("Prediction scores must match the trajectory mode count.")
        return scores.argmax(dim=-1)
