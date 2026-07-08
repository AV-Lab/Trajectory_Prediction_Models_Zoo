#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn


class _AutoregressiveLSTMHeadBase(nn.Module):
    """
    LSTM decoder head that predicts one future step at a time.

    The first two channels of each predicted step are fed back as the next
    displacement input.
    """

    default_output_dim = None

    def __init__(
        self,
        input_dim=2,
        decoder_input_dim=32,
        hidden_dim=64,
        num_layers=2,
        output_dim=None,
        dropout=0.0,
    ):
        super().__init__()

        if self.default_output_dim is None:
            raise ValueError("Concrete autoregressive heads must define default_output_dim.")
        if output_dim is None:
            output_dim = self.default_output_dim
        if int(output_dim) != int(self.default_output_dim):
            raise ValueError(
                f"{type(self).__name__} expects output_dim={self.default_output_dim}, "
                f"got {output_dim}."
            )

        self.input_dim = int(input_dim)
        self.decoder_input_dim = int(decoder_input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.output_dim = int(output_dim)

        self.input_embedding = nn.Sequential(
            nn.Linear(self.input_dim, self.decoder_input_dim),
            nn.ReLU(),
        )
        self.decoder = nn.LSTM(
            input_size=self.decoder_input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        self.output_head = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(self, decoder_input, hidden, cell, pred_len):
        predictions = []

        for _ in range(int(pred_len)):
            embedded = self.input_embedding(decoder_input).unsqueeze(1)
            output, (hidden, cell) = self.decoder(embedded, (hidden, cell))
            pred_step = self.output_head(output.squeeze(1))
            predictions.append(pred_step)
            decoder_input = pred_step[..., : self.input_dim]

        return torch.stack(predictions, dim=-2)


class PointAutoregressiveHead(_AutoregressiveLSTMHeadBase):
    """Autoregressive decoder head that predicts point displacements [dx, dy]."""

    default_output_dim = 2


class GaussianAutoregressiveHead(_AutoregressiveLSTMHeadBase):
    """Autoregressive decoder head that predicts diagonal Gaussian parameters."""

    default_output_dim = 4


class BivariateGaussianAutoregressiveHead(_AutoregressiveLSTMHeadBase):
    """Autoregressive decoder head that predicts bivariate Gaussian parameters."""

    default_output_dim = 5
