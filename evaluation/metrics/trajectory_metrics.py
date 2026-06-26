#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch


class MeanMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.total += float(value) * int(n)
        self.count += int(n)

    @property
    def avg(self):
        if self.count == 0:
            return None
        return self.total / self.count


class TensorStats:
    def __init__(self):
        self.stats = {}

    def update(self, name, values):
        values = values.detach()
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            return

        item = self.stats.setdefault(
            name,
            {
                "sum": 0.0,
                "count": 0,
                "min": float("inf"),
                "max": float("-inf"),
            },
        )

        item["sum"] += values.sum().item()
        item["count"] += values.numel()
        item["min"] = min(item["min"], values.min().item())
        item["max"] = max(item["max"], values.max().item())

    def compute(self):
        out = {}
        for name, item in self.stats.items():
            if item["count"] == 0:
                continue
            out[name] = {
                "mean": item["sum"] / item["count"],
                "min": item["min"],
                "max": item["max"],
            }
        return out


class TrajectoryMetricAccumulator:
    def __init__(self):
        self.ade_sum = 0.0
        self.fde_sum = 0.0
        self.num_tracks = 0

    def update(self, pred, target, mask=None):
        """
        pred, target: [N, T, 2]
        mask: [N, T] bool, optional
        """
        if pred.numel() == 0:
            return

        pred = pred[..., :2]
        target = target[..., :2]

        if mask is None:
            mask = torch.ones(pred.shape[:2], dtype=torch.bool, device=pred.device)
        else:
            mask = mask.to(device=pred.device, dtype=torch.bool)

        distances = torch.linalg.norm(pred - target, dim=-1)
        lengths = mask.sum(dim=1)
        valid = lengths > 0

        if not valid.any():
            return

        valid_distances = distances[valid]
        valid_mask = mask[valid]
        valid_lengths = lengths[valid]

        ade = (valid_distances * valid_mask).sum(dim=1) / valid_lengths.clamp_min(1)

        final_indices = valid_lengths.long() - 1
        rows = torch.arange(valid_distances.size(0), device=pred.device)
        fde = valid_distances[rows, final_indices]

        self.ade_sum += ade.sum().item()
        self.fde_sum += fde.sum().item()
        self.num_tracks += int(valid_distances.size(0))

    def compute(self):
        if self.num_tracks == 0:
            return {
                "ade": None,
                "fde": None,
                "num_tracks": 0,
            }

        return {
            "ade": self.ade_sum / self.num_tracks,
            "fde": self.fde_sum / self.num_tracks,
            "num_tracks": self.num_tracks,
        }
