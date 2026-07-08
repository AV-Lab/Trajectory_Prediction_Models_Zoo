#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn


def _make_mlp(input_dim, output_dim, hidden_dim=None, num_layers=2, dropout=0.0):
    if hidden_dim is None:
        hidden_dim = input_dim

    num_layers = int(num_layers)
    if num_layers <= 1:
        return nn.Linear(input_dim, output_dim)

    layers = []
    current_dim = input_dim
    for _ in range(num_layers - 1):
        layers.extend([
            nn.Linear(current_dim, hidden_dim),
            nn.ReLU(),
        ])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class MultimodalMLPHead(nn.Module):
    """
    Direct MLP decoder for K deterministic future trajectory hypotheses.

    Input:
        z: [M, D]

    Returns:
        pred_trajs: [M, K, pred_len, 2]
        conf_logits: [M, K]
        confidences: [M, K]
    """

    def __init__(
        self,
        input_dim,
        pred_len,
        num_modes=6,
        hidden_dim=None,
        num_layers=2,
        dropout=0.0,
        output_dim=2,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.pred_len = int(pred_len)
        self.num_modes = int(num_modes)
        self.output_dim = int(output_dim)

        if self.pred_len <= 0:
            raise ValueError("pred_len must be positive for MultimodalMLPHead.")
        if self.num_modes <= 0:
            raise ValueError("num_modes must be positive.")
        if self.output_dim != 2:
            raise ValueError("MultimodalMLPHead currently supports displacement output_dim=2.")

        traj_dim = self.num_modes * self.pred_len * self.output_dim
        self.traj_head = _make_mlp(
            input_dim=self.input_dim,
            output_dim=traj_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.confidence_head = _make_mlp(
            input_dim=self.input_dim,
            output_dim=self.num_modes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(self, z):
        pred_trajs = self.traj_head(z).view(
            z.size(0),
            self.num_modes,
            self.pred_len,
            self.output_dim,
        )
        conf_logits = self.confidence_head(z)
        return {
            "pred_trajs": pred_trajs,
            "conf_logits": conf_logits,
            "confidences": torch.softmax(conf_logits, dim=-1),
        }
