#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Autoregressive conditional variational trajectory predictor."""

import torch
import torch.nn as nn

from models.components.trajectory import AutoregressiveLSTMDecoder
from .base import BaseCVAE


class AutoregressiveCVAE(BaseCVAE):
    """Conditional VAE that recurrently decodes future displacements."""

    def __init__(self, *args, **kwargs):
        """Initialize the recurrent trajectory decoder.

        Args:
            *args: Positional arguments forwarded to ``BaseCVAE``.
            **kwargs: Keyword arguments forwarded to ``BaseCVAE``.

        Returns:
            None.
        """
        super().__init__(*args, **kwargs)
        decoder_state_dim = self.num_layers * self.hidden_dim
        self.hidden_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.cell_projection = nn.Linear(
            self.hidden_dim + self.latent_dim, decoder_state_dim
        )
        self.decoder = AutoregressiveLSTMDecoder(
            input_dim=self.input_dim,
            input_embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            embed_input=True,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        """Decode future steps autoregressively.

        Args:
            condition: Encoded motion features shaped ``[B, hidden_dim]``.
            latent: Latent values shaped ``[B, latent_dim]``.
            pred_len: Number of future steps to decode.
            last_displacement: Initial decoder input shaped
                ``[B, input_dim]``.

        Returns:
            Head outputs shaped ``[B, pred_len, output_dim]``.
        """
        combined = torch.cat([condition, latent], dim=-1)
        batch_size = combined.size(0)
        hidden = (
            self.hidden_projection(combined)
            .view(batch_size, self.num_layers, self.hidden_dim)
            .transpose(0, 1)
            .contiguous()
        )
        cell = (
            self.cell_projection(combined)
            .view(batch_size, self.num_layers, self.hidden_dim)
            .transpose(0, 1)
            .contiguous()
        )
        return self.decoder(
            initial_input=last_displacement,
            initial_hidden=hidden,
            initial_cell=cell,
            pred_len=pred_len,
            prediction_head=self.prediction_head,
        )
