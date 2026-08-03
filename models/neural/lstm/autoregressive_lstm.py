#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Autoregressive LSTM trajectory predictor."""

import torch.nn as nn

from models.components.trajectory import AutoregressiveLSTMDecoder
from .base import BaseTrajectoryLSTM


class AutoregressiveLSTMModel(BaseTrajectoryLSTM):
    """LSTM encoder with a recurrent displacement decoder.

    At every future step, the decoder predicts a displacement and feeds that
    displacement into the next step. Decoding uses no teacher forcing.
    """

    def __init__(
        self,
        prediction_head,
        trajectory_encoder,
        obs_len,
        pred_len,
        input_dim,
        embedding_dim,
        hidden_dim,
        num_layers,
        dropout,
        preprocessor,
        postprocessor,
    ):
        """Initialize the composed encoder and autoregressive decoder.

        Args:
            prediction_head: Converts each decoder state into one displacement
                distribution or point.
            trajectory_encoder: Registered history encoder component.
            obs_len: Number of observed trajectory positions.
            pred_len: Number of future positions to predict.
            input_dim: Number of displacement features per timestep.
            embedding_dim: Decoder input-projection dimension.
            hidden_dim: Recurrent decoder hidden-state dimension.
            num_layers: Number of stacked decoder LSTM layers.
            dropout: Decoder recurrent dropout probability.
            preprocessor: Track trajectory preprocessor.
            postprocessor: Displacement-to-trajectory postprocessor.

        Returns:
            None.
        """
        super().__init__(
            prediction_head=prediction_head,
            trajectory_encoder=trajectory_encoder,
            obs_len=obs_len,
            pred_len=pred_len,
            input_dim=input_dim,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self._validate_parameters()

        self.decoder = AutoregressiveLSTMDecoder(
            input_dim=self.input_dim,
            input_embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            embed_input=True,
        )
        self.state_initializer = nn.Linear(
            int(self.trajectory_encoder.embedding_dim),
            2 * self.num_layers * self.hidden_dim,
        )

    def _validate_parameters(self):
        """Validate autoregressive decoder parameters.

        Args:
            None.

        Returns:
            None.
        """
        super()._validate_parameters()
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def _initialize_decoder_state(self, trajectory_embedding):
        """Project trajectory embeddings into decoder hidden and cell states.

        Args:
            trajectory_embedding: Encoded histories with shape
                ``[N, trajectory_encoder.embedding_dim]``.

        Returns:
            A ``(hidden, cell)`` pair, each shaped
            ``[num_layers, N, hidden_dim]``.
        """
        state = self.state_initializer(trajectory_embedding).view(
            trajectory_embedding.size(0),
            2,
            self.num_layers,
            self.hidden_dim,
        )
        hidden = state[:, 0].permute(1, 0, 2).contiguous()
        cell = state[:, 1].permute(1, 0, 2).contiguous()
        return hidden, cell

    def forward(self, inputs):
        """Recurrently decode all future displacements.

        Args:
            inputs: Model-input dictionary containing observations and horizon.

        Returns:
            Prediction tensor shaped ``[N, pred_len, output_dim]``.
        """
        if not isinstance(inputs, dict):
            raise TypeError(
                "AutoregressiveLSTMModel.forward expects an input dictionary."
            )
        obs_input, obs_input_mask = self._collect_trajectory_inputs(inputs)
        pred_len = inputs.get("pred_len")
        if pred_len is None:
            raise ValueError("Model input is missing pred_len.")
        pred_len = int(pred_len)

        trajectory_embedding = self._encode_trajectory(
            obs_input,
            obs_input_mask,
        )
        hidden, cell = self._initialize_decoder_state(trajectory_embedding)
        return self.decoder(
            initial_input=obs_input[:, -1, :],
            initial_hidden=hidden,
            initial_cell=cell,
            pred_len=pred_len,
            prediction_head=self.prediction_head,
        )
