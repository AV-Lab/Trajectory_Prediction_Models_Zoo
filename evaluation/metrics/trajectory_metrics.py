#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class TrajectoryMetricsAccumulator:
    """Accumulate deterministic and multimodal trajectory distances.

    Multimodal minima are normally selected independently per track. When
    ``scene_joint`` is enabled, every call to ``update`` represents one scene:
    candidate errors are summed across its agents and one candidate is selected
    jointly across every track in that scene.
    """

    def __init__(self, scene_joint=False):
        """Initialize running metric sums.

        Args:
            scene_joint: Whether best-of-K selection is joint per scene.

        Returns:
            None.
        """
        self.scene_joint = bool(scene_joint)
        self.ade_sum = 0.0
        self.fde_sum = 0.0
        self.min_ade_sum = 0.0
        self.min_fde_sum = 0.0
        self.num_tracks = 0
        self.num_multimodal_tracks = 0
        self.num_multimodal_points = 0

    def update(self, prediction, target, mask=None):
        trajectories, probabilities, is_multimodal = self._prediction_parts(
            prediction
        )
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

        deterministic = prediction.get("pred_traj")
        if deterministic is None:
            selected_modes = self._selected_modes(
                probabilities,
                valid,
                distances.size(1),
            )
            rows = torch.arange(distances.size(0), device=distances.device)
            deterministic_ade = ade_by_mode[rows, selected_modes]
            deterministic_fde = fde_by_mode[rows, selected_modes]
        else:
            deterministic = deterministic.to(
                device=target.device,
                dtype=target.dtype,
            )
            if deterministic.shape != target.shape:
                raise ValueError(
                    "pred_traj must have the same shape as the target."
                )
            deterministic_distances = torch.linalg.norm(
                deterministic[..., :2] - target[..., :2],
                dim=-1,
            )[valid]
            deterministic_ade = (
                deterministic_distances * valid_mask
            ).sum(dim=-1) / valid_lengths.clamp_min(1)
            deterministic_fde = deterministic_distances.gather(
                dim=-1,
                index=final_indices.unsqueeze(-1),
            ).squeeze(-1)
        self.ade_sum += deterministic_ade.sum().item()
        self.fde_sum += deterministic_fde.sum().item()
        self.num_tracks += int(distances.size(0))

        if is_multimodal:
            if self.scene_joint:
                raw_ade_by_mode = (
                    distances * valid_mask.unsqueeze(1)
                ).sum(dim=-1)
                self.min_ade_sum += raw_ade_by_mode.sum(
                    dim=0
                ).min().item()
                self.min_fde_sum += fde_by_mode.sum(dim=0).min().item()
                self.num_multimodal_points += int(valid_lengths.sum())
            else:
                self.min_ade_sum += ade_by_mode.min(
                    dim=-1
                ).values.sum().item()
                self.min_fde_sum += fde_by_mode.min(
                    dim=-1
                ).values.sum().item()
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
            min_ade_denominator = (
                self.num_multimodal_points
                if self.scene_joint
                else self.num_multimodal_tracks
            )
            values["min_ade"] = self.min_ade_sum / min_ade_denominator
            values["min_fde"] = self.min_fde_sum / self.num_multimodal_tracks
        return values

    @staticmethod
    def _prediction_parts(prediction):
        trajectories = prediction["trajectories"]
        probabilities = prediction["probabilities"]
        return trajectories, probabilities, trajectories.size(-3) > 1

    @staticmethod
    def _selected_modes(probabilities, valid, num_modes):
        if probabilities is None:
            return torch.zeros(
                int(valid.sum()),
                dtype=torch.long,
                device=valid.device,
            )
        probabilities = probabilities[valid]
        if probabilities.size(-1) != num_modes:
            raise ValueError(
                "Prediction probabilities must match the trajectory mode count."
            )
        return probabilities.argmax(dim=-1)
