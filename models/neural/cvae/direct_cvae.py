#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Direct conditional variational trajectory predictor."""

import torch

from models.components.trajectory import DirectMLPDecoder
from .base import BaseCVAE


class DirectCVAE(BaseCVAE):
    """Conditional VAE that decodes the complete future in one MLP pass."""

    def __init__(
        self,
        *args,
        decoder_hidden_dim,
        decoder_num_layers,
        **kwargs,
    ):
        """Initialize the direct trajectory decoder.

        Args:
            *args: Positional arguments forwarded to ``BaseCVAE``.
            decoder_hidden_dim: Hidden dimension of the decoder MLP.
            decoder_num_layers: Number of decoder MLP linear layers.
            **kwargs: Keyword arguments forwarded to ``BaseCVAE``.

        Returns:
            None.
        """
        super().__init__(*args, **kwargs)
        self.decoder = DirectMLPDecoder(
            input_dim=self.hidden_dim + self.latent_dim,
            feature_dim=self.hidden_dim,
            pred_len=self.pred_len,
            num_modes=1,
            hidden_dim=decoder_hidden_dim or self.hidden_dim,
            num_layers=decoder_num_layers,
            dropout=self.dropout,
        )

    def _decode(self, condition, latent, pred_len, last_displacement):
        """Decode all future steps simultaneously.

        Args:
            condition: Encoded motion features shaped ``[B, hidden_dim]``.
            latent: Latent values shaped ``[B, latent_dim]``.
            pred_len: Number of future steps to decode.
            last_displacement: Unused last observed displacement.

        Returns:
            Head outputs shaped ``[B, pred_len, output_dim]``.
        """
        del last_displacement
        features = self.decoder(torch.cat([condition, latent], dim=-1)).squeeze(-3)
        return self.prediction_head(features)
